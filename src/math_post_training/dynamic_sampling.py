"""Bounded dynamic sampling for GRPO/DAPO (DAPO Eq. 11; notebook 04c).

A group of ``G`` completions of one prompt carries a learning signal only if its correctness is
mixed. :func:`dynamic_collect` keeps mixed groups and draws extra prompts (without a policy
update) until the batch is full or ``max_extra`` rounds are spent. Missing groups are filled with
constant groups whose advantages are zeroed *and* whose tokens are excluded from the loss
denominator, so they cannot contribute through the length penalty.

The functions operate on the dict of per-completion tensors produced by TRL's
``GRPOTrainer._generate_and_score_completions`` and are tested with synthetic stubs.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

KNOWN_KEYS = frozenset(
    {
        "prompt_ids",
        "prompt_mask",
        "completion_ids",
        "completion_mask",
        "advantages",
        "num_items_in_batch",
        "old_per_token_logps",
        "importance_sampling_ratio",
        "sampling_per_token_logps",
        "sampling_mask",
        "ref_per_token_logps",
    }
)
PAD_LEFT = ("prompt_ids", "prompt_mask")

Batch = dict[str, torch.Tensor]


def track(correctness: Callable[..., list[float]]) -> Callable[..., list[float]]:
    """Wrap a reward so that ``wrapped.last`` holds the rewards of its most recent call."""

    @functools.wraps(correctness)
    def wrapped(*args: Any, **kwargs: Any) -> list[float]:
        r = correctness(*args, **kwargs)
        wrapped.last = list(r)  # type: ignore[attr-defined]
        return r

    wrapped.last = None  # type: ignore[attr-defined]
    return wrapped


def flat_groups(rewards: Sequence[float], group: int) -> np.ndarray:
    """Per group: True if all its completions have the same reward (no learning signal)."""
    return np.isclose(np.asarray(rewards, dtype=float).reshape(-1, group).std(axis=1), 0)


def take_groups(out: Batch, idx: Sequence[int], group: int) -> Batch:
    """Rows of groups ``idx`` from a dict of per-completion tensors."""
    unknown = set(out) - KNOWN_KEYS
    if unknown:
        raise KeyError(f"unknown keys in the trainer output: {sorted(unknown)}")
    n = out["completion_ids"].shape[0]
    rows = torch.tensor([g * group + k for g in idx for k in range(group)], dtype=torch.long)
    return {k: v[rows.to(v.device)] if v.dim() >= 1 and v.shape[0] == n else v for k, v in out.items()}


def cat_outputs(outs: Sequence[Batch], pad_id: int) -> Batch:
    """Concatenate along the batch; pad prompts on the left and completions on the right."""
    cat: Batch = {}
    for k in outs[0]:
        if k == "num_items_in_batch":
            continue
        vs = [o[k] for o in outs]
        if vs[0].dim() == 2 and len({v.shape[1] for v in vs}) > 1:
            width = max(v.shape[1] for v in vs)
            fill = pad_id if k in ("prompt_ids", "completion_ids") else -1 if k == "sampling_mask" else 0
            padded = []
            for v in vs:
                p = v.new_full((v.shape[0], width), fill)
                if k in PAD_LEFT:
                    p[:, width - v.shape[1] :] = v
                else:
                    p[:, : v.shape[1]] = v
                padded.append(p)
            vs = padded
        cat[k] = torch.cat(vs, dim=0)
    cat["num_items_in_batch"] = cat["completion_mask"].sum()
    return cat


def dynamic_collect(
    generate: Callable[[list[dict[str, Any]]], Batch],
    last_rewards: Callable[[], Sequence[float]],
    inputs: list[dict[str, Any]],
    draw: Callable[[int], list[dict[str, Any]]] | None,
    group: int,
    max_extra: int,
    pad_id: int,
    min_rounds: int = 1,
) -> tuple[Batch, dict[str, int]]:
    """Collect ``len(inputs) // group`` groups, preferring those with mixed correctness.

    Args:
        generate: trainer generation + scoring for a list of inputs (``group`` consecutive copies per prompt).
        last_rewards: correctness rewards of the latest ``generate`` call.
        inputs: the trainer's original inputs.
        draw: ``draw(i)`` returns the inputs of extra round ``i``.
        max_extra: maximum number of extra rounds.
        min_rounds: force at least this many rounds (smoke tests).

    Returns:
        The batch and statistics (rounds, mixed, filled, surplus, flat_right, flat_wrong, tokens).
    """
    need = len(inputs) // group
    kept: list[Batch] = []
    flat: list[Batch] = []
    st = {"rounds": 0, "groups": 0, "flat_right": 0, "flat_wrong": 0, "tokens_generated": 0}
    for rnd in range(max_extra + 1):
        out = generate(inputs)
        r = np.asarray(last_rewards(), dtype=float)
        if not len(r) == len(inputs) == out["completion_ids"].shape[0]:
            raise ValueError(
                f"rewards ({len(r)}), inputs ({len(inputs)}) and completions ({out['completion_ids'].shape[0]}) differ"
            )
        fm = flat_groups(r, group)
        for g in range(len(fm)):
            (flat if fm[g] else kept).append(take_groups(out, [g], group))
        means = r.reshape(-1, group).mean(1)
        st["rounds"] += 1
        st["tokens_generated"] += int(out["completion_mask"].sum())
        st["groups"] += len(fm)
        st["flat_right"] += int((fm & (means > 0)).sum())
        st["flat_wrong"] += int((fm & (means < 0)).sum())
        if (len(kept) >= need and rnd + 1 >= min_rounds) or rnd == max_extra:
            break
        if draw is None:
            raise ValueError("extra round needed but no draw function given")
        inputs = draw(rnd + 1)
    used_mixed = min(len(kept), need)
    out = cat_outputs(kept[:need] + flat[: need - used_mixed], pad_id)
    rows_mixed = used_mixed * group
    out["advantages"][rows_mixed:] = 0
    out["num_items_in_batch"] = out["completion_mask"][:rows_mixed].sum().clamp(min=1)
    adv = out["advantages"].reshape(-1, group)
    if not bool((adv[:used_mixed].abs().sum(1) > 0).all()):
        raise RuntimeError("a kept (mixed) group has zero advantage")
    st["tokens_kept"] = int(out["completion_mask"][:rows_mixed].sum())
    st.update(mixed=used_mixed, surplus=max(0, len(kept) - need), filled=need - used_mixed)
    return out, st
