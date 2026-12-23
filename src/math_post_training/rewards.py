r"""Outcome rewards for RL (DAPO, notebooks 04 and 04c).

.. math::

    R = R_\text{correct} + R_\text{length},\qquad
    R_\text{correct} = \pm 1,\qquad
    R_\text{length}(L) = -\min\!\Big(1, \max\!\big(0, \tfrac{L - (L_\max - B)}{B}\big)\Big)

with :math:`L_\max = 4096` and buffer :math:`B = 768`. Correct means verified by the frozen grader
*and* not truncated. Completions are decoded with special tokens kept and the final stop token
removed, exactly as in evaluation.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from math_post_training.constants import STOP_IDS
from math_post_training.grading import check_answer


def completion_text(ids: Sequence[int], tokenizer: Any) -> str:
    """Decode like the evaluation: special tokens kept, the final stop token dropped."""
    ids = list(ids)
    if ids and ids[-1] in STOP_IDS:
        ids = ids[:-1]
    return tokenizer.decode(ids, skip_special_tokens=False)


def is_truncated(ids: Sequence[int], max_len: int) -> bool:
    """True if the completion used all ``max_len`` tokens without ending on a stop token."""
    return len(ids) >= max_len and ids[-1] not in STOP_IDS


def soft_overlong_penalty(n_tokens: int, max_len: int, buffer: int) -> float:
    """Linear length penalty: 0 up to ``max_len - buffer`` tokens, -1 at ``max_len`` (as in DAPO / TRL)."""
    return -min(1.0, max(0.0, (n_tokens - (max_len - buffer)) / buffer))


def make_overlong_reward(max_len: int, buffer: int) -> Callable[..., list[float]]:
    """TRL-style reward function wrapping :func:`soft_overlong_penalty`."""

    def overlong(completion_ids: Sequence[Sequence[int]], **_: Any) -> list[float]:
        return [soft_overlong_penalty(len(ids), max_len, buffer) for ids in completion_ids]

    overlong.__name__ = "soft_overlong_punishment"
    return overlong


class TimeoutCounter(logging.Handler):
    """Counts Math-Verify timeout warnings (a timed-out comparison is graded incorrect)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Timeout"):
            self.n += 1


def _zero_variance_share(x: np.ndarray, group: int) -> float:
    return float(np.mean(np.isclose(x.reshape(-1, group).std(axis=1), 0)))


def make_correctness_reward(
    max_len: int,
    buffer: int,
    group: int,
    tokenizer: Any,
    log_path: str | None = None,
) -> tuple[Callable[..., list[float]], Callable[..., list[float]]]:
    """Return ``(correctness, overlong)`` reward functions with TRL's reward signature.

    Every correctness call appends one JSON line to ``log_path`` with per-completion correctness,
    truncation and length, plus the share of groups whose rewards have zero variance (no GRPO
    signal) - the diagnostic behind the zero-gradient analysis in the report.
    """
    overlong = make_overlong_reward(max_len, buffer)
    counter = TimeoutCounter()
    logging.getLogger("math_verify").addHandler(counter)

    def correctness(
        prompts: Sequence[str],
        completions: Sequence[Any],
        completion_ids: Sequence[Sequence[int]],
        gold: Sequence[str],
        trainer_state: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        if n % group or any(len(set(prompts[i : i + group])) != 1 for i in range(0, n, group)):
            raise ValueError("the completions of a prompt are not consecutive groups")
        cut = [is_truncated(ids, max_len) for ids in completion_ids]
        texts = [completion_text(ids, tokenizer) for ids in completion_ids]  # TRL's `completions` drop special tokens
        ok = [check_answer(g, t)[0] and not c for g, t, c in zip(gold, texts, cut, strict=True)]
        r = np.where(ok, 1.0, -1.0)
        total = r + np.array(overlong(completion_ids=completion_ids))
        if log_path:
            row = {
                "step": trainer_state.global_step if trainer_state else None,
                "correct": [bool(x) for x in ok],
                "cut_off": cut,
                "n_tokens": [len(i) for i in completion_ids],
                "last_id": [i[-1] if i else -1 for i in completion_ids],
                "mid_stop": sum(any(t in STOP_IDS for t in i[:-1]) for i in completion_ids),
                "problem_id": list(kwargs.get("problem_id", [])),
                "level": list(kwargs.get("level", [])),
                "zero_var_correct": _zero_variance_share(r, group),
                "zero_var_total": _zero_variance_share(total, group),
                "mean_total": float(total.mean()),
                "timeouts": counter.n,
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        return r.tolist()

    correctness.counter = counter  # type: ignore[attr-defined]
    return correctness, overlong
