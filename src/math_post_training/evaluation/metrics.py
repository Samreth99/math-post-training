"""Grading and metrics of the shared MATH-500 protocol (notebooks 03 and 10).

Per problem: one greedy answer and ``n`` sampled answers. A truncated answer (``finish_reason ==
"length"``) is always incorrect. Reported metrics:

* **Greedy** - accuracy of the greedy answer;
* **Avg@n** - mean accuracy over the sampled answers;
* **Pass@n** - share of problems with at least one correct sampled answer;
* truncation, missing ``\\boxed{}``, accuracy among finished answers and the share of wrong
  answers that were truncated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from math_post_training.grading import check_answer

STATUSES = ("correct", "incorrect", "no_answer", "cut_off", "unclosed_think")


def grade_model(
    name: str,
    problems: pd.DataFrame,
    greedy: Mapping[str, Mapping[str, Any]],
    samples: Mapping[str, Mapping[str, Any]],
    n_samples: int = 4,
) -> pd.DataFrame:
    """One row per problem with greedy and sampled correctness.

    Args:
        problems: columns ``uid, problem_id, subject, level, answer``.
        greedy: ``uid -> {"completion", "n_tokens", "finish_reason"}``.
        samples: ``uid -> {"samples": [same keys] * n_samples}``.
    """
    missing = set(problems.uid) - set(greedy) | set(problems.uid) - set(samples)
    if missing:
        raise KeyError(f"{name}: {len(missing)} problems without an answer")
    rows = []
    for p in problems.itertuples():
        g = greedy[p.uid]
        ok, status = check_answer(p.answer, g["completion"])
        cut = g["finish_reason"] == "length"
        s = samples[p.uid]["samples"]
        if len(s) != n_samples:
            raise ValueError(f"{name}/{p.uid}: {len(s)} samples, expected {n_samples}")
        s_ok = [check_answer(p.answer, x["completion"])[0] and x["finish_reason"] != "length" for x in s]
        rows.append(
            {
                "model": name,
                "uid": p.uid,
                "problem_id": p.problem_id,
                "subject": p.subject,
                "level": p.level,
                "gold": p.answer,
                "correct": ok and not cut,
                "status": "cut_off" if cut else status,
                "truncated": cut,
                "n_tokens": g["n_tokens"],
                "n_correct_samples": sum(s_ok),
                "avg_n": sum(s_ok) / len(s),
                "pass_n": any(s_ok),
                "cut_off_n": float(np.mean([x["finish_reason"] == "length" for x in s])),
            }
        )
    return pd.DataFrame(rows)


def accuracy_table(res: pd.DataFrame, order: Sequence[str] | None = None) -> pd.DataFrame:
    """Headline metrics per model, in percent."""
    g = res.groupby("model", sort=False)
    table = pd.DataFrame(
        {
            "n": g.size(),
            "greedy": g.correct.mean() * 100,
            "avg@n": g.avg_n.mean() * 100,
            "pass@n": g.pass_n.mean() * 100,
            "truncated_%": g.truncated.mean() * 100,
            "no_boxed_%": g.status.apply(lambda s: (s == "no_answer").mean()) * 100,
            "mean_tokens": g.n_tokens.mean(),
            "finished_acc": res[~res.truncated].groupby("model", sort=False).correct.mean() * 100,
            "wrong_by_cutoff_%": res[~res.correct].groupby("model", sort=False).truncated.mean() * 100,
        }
    ).round(1)
    return table.loc[list(order)] if order is not None else table


def outcome_table(res: pd.DataFrame) -> pd.DataFrame:
    """Share of greedy outcomes (correct / incorrect / no answer / cut off) per model, in percent."""
    unknown = set(res.status) - set(STATUSES)
    if unknown:
        raise ValueError(f"unknown statuses {unknown}")
    return (
        res.groupby("model", sort=False)
        .status.value_counts(normalize=True)
        .mul(100)
        .round(1)
        .unstack(fill_value=0)
        .reindex(columns=list(STATUSES), fill_value=0)
    )


def breakdown(res: pd.DataFrame, by: str) -> pd.DataFrame:
    """Greedy accuracy by ``level`` or ``subject`` (rows) and model (columns)."""
    return res.groupby([by, "model"], sort=False).correct.mean().mul(100).round(1).unstack()


def differences(res: pd.DataFrame, pairs: Iterable[tuple[str, str]]) -> pd.DataFrame:
    """Accuracy of ``b`` minus ``a`` in points, for greedy, Avg@n and Pass@n, on the same problems."""
    acc = res.groupby("model")[["correct", "avg_n", "pass_n"]].mean() * 100
    return pd.DataFrame(
        [
            {
                "a": a,
                "b": b,
                **{f"{k}_diff": round(float(acc.loc[b, k] - acc.loc[a, k]), 1) for k in ("correct", "avg_n", "pass_n")},
            }
            for a, b in pairs
        ]
    ).rename(columns={"correct_diff": "greedy_diff", "avg_n_diff": "avg_diff", "pass_n_diff": "pass_diff"})


def subset_eval_hours(meta: Mapping[str, Any], greedy_tokens: int, sampled_tokens: int) -> float:
    """GPU hours of an evaluation restricted to a subset, scaling decode time by its token share.

    ``meta`` holds ``load_seconds``, ``greedy_seconds``, ``sampled_seconds``, ``greedy_tokens``,
    ``sampled_tokens`` of the full run. Loading time is kept in full.
    """
    return (
        meta["load_seconds"]
        + meta["greedy_seconds"] * greedy_tokens / meta["greedy_tokens"]
        + meta["sampled_seconds"] * sampled_tokens / meta["sampled_tokens"]
    ) / 3600
