r"""Token-level distillation objectives, memory-efficient over a 151k-token vocabulary.

All losses take student logits ``s`` and teacher logits ``t`` of shape ``[T, V]`` (positions
predicting the completion tokens, padded vocabulary columns already removed) and return a
**sum over positions**; the caller divides by the number of completion tokens in the whole
optimizer batch, so long and short answers weigh each token equally.

Computing ``log_softmax`` in FP32 on ``[4096, 151669]`` would need ~2.5 GB per tensor. Each loss
therefore runs on chunks of 256 positions under :func:`torch.utils.checkpoint.checkpoint`: the
FP32 intermediates of one chunk exist at a time and are recomputed in the backward pass.

Objectives
----------
* Reverse KL (on/off-policy KD, mode seeking):
  :math:`\sum_t \mathrm{KL}(p_S \,\|\, p_T) = \sum_t \sum_v p_S(v)\,(\log p_S(v) - \log p_T(v))`.
* Clipped forward KL (OPSD, Zhao et al. 2026):
  :math:`\sum_t \sum_v \min(\tau,\; p_T(v)\,(\log p_T(v) - \log p_S(v)))`.
  Per-entry terms can be negative, so with a tiny ``tau`` almost every positive entry is clipped
  (zero gradient) and only negative entries, where the student is *more* confident than the
  teacher, still push - the gradient reversal analysed in the report.
* Cross-entropy (continued SFT on teacher answers).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID

DEFAULT_CHUNK = 256


def _reverse_kl_chunk(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    ls, lt = s.float().log_softmax(-1), t.float().log_softmax(-1)
    return (ls.exp() * (ls - lt)).sum()


def reverse_kl_sum(s: torch.Tensor, t: torch.Tensor, chunk: int = DEFAULT_CHUNK) -> torch.Tensor:
    """Sum over positions of ``KL(student || teacher)``."""
    return sum(
        (
            checkpoint(_reverse_kl_chunk, s[i : i + chunk], t[i : i + chunk], use_reentrant=False)
            for i in range(0, len(s), chunk)
        ),
        start=s.new_zeros((), dtype=torch.float32),
    )


def _clipped_forward_kl_chunk(
    s: torch.Tensor, t: torch.Tensor, tau: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ls, lt = s.float().log_softmax(-1), t.float().log_softmax(-1)
    c = lt.exp() * (lt - ls)
    return c.clamp(max=tau).sum(), c.detach().sum(), (c.detach() > tau).sum().float()


def clipped_forward_kl_sum(
    s: torch.Tensor, t: torch.Tensor, tau: float | None = None, chunk: int = DEFAULT_CHUNK
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-entry clipped ``KL(teacher || student)``.

    Returns ``(clipped_sum, unclipped_sum, n_clipped_entries)``; only the first carries gradient.
    ``tau=None`` means no clipping (ordinary forward KL).
    """
    tau = math.inf if tau is None else float(tau)
    parts = [
        checkpoint(_clipped_forward_kl_chunk, s[i : i + chunk], t[i : i + chunk], tau, use_reentrant=False)
        for i in range(0, len(s), chunk)
    ]
    zero = s.new_zeros((), dtype=torch.float32)
    return tuple(sum((p[k] for p in parts), start=zero) for k in range(3))  # type: ignore[return-value]


def _ce_chunk(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(s.float(), y, reduction="sum")


def cross_entropy_sum(s: torch.Tensor, targets: torch.Tensor | list[int], chunk: int = DEFAULT_CHUNK) -> torch.Tensor:
    """Sum over positions of ``-log p_S(target)``."""
    y = torch.as_tensor(targets, device=s.device)
    return sum(
        (
            checkpoint(_ce_chunk, s[i : i + chunk], y[i : i + chunk], use_reentrant=False)
            for i in range(0, len(s), chunk)
        ),
        start=s.new_zeros((), dtype=torch.float32),
    )


def eos_swap_index(
    vocab_size: int,
    device: torch.device | str | None = None,
    student_eos: int = ENDOFTEXT_ID,
    teacher_eos: int = IM_END_ID,
) -> torch.Tensor:
    """Column permutation that swaps ``<|endoftext|>`` and ``<|im_end|>``.

    The student (S1) learned to stop with ``<|endoftext|>`` whereas the teacher stops with
    ``<|im_end|>``. Indexing teacher logits with this permutation makes "the answer ends here"
    land on the student's native EOS.
    """
    col = torch.arange(vocab_size, device=device)
    col[student_eos], col[teacher_eos] = teacher_eos, student_eos
    return col
