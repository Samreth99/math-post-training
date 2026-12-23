"""Training-dynamics analysis of the SDPO runs (notebook 10, section 10).

Inputs are the diagnostic archives shipped in ``results/sdpo_diagnostics/`` (reward log, teacher
log and the final ``trainer_state.json`` of each run). The analysis shows the collapse mechanism:
once no sampled answer in a group is correct, SDPO has no demonstration to distil from, the
loss and gradient of that group vanish, and truncated (4,096-token) rollouts take over.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLLAPSE_WINDOW = 10  # rollout batches in the moving average
COLLAPSE_THRESHOLD = 0.5  # share of truncated rollouts


def _read_lines(text: str) -> pd.DataFrame:
    return pd.DataFrame([json.loads(line) for line in text.splitlines() if line.strip()])


def load_run(archive: str | Path, group: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one run's rollout log (per rollout batch) and optimizer log (per step).

    Rollouts logged after the last saved optimizer step are dropped so both logs cover the
    same steps. Returns ``(rollouts, optimizer_log)``.
    """
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()

        def find(suffix: str) -> list[str]:
            return [n for n in names if n.endswith(suffix)]

        roll = _read_lines(zf.read(find("reward_log.jsonl")[0]).decode())
        teach = _read_lines(zf.read(find("teacher_log.jsonl")[0]).decode())
        states = find("trainer_state.json")
        if len(states) != 1:
            raise ValueError(f"{archive}: expected one trainer_state.json, found {len(states)}")
        log = pd.DataFrame(json.loads(zf.read(states[0]))["log_history"])

    if "grad_norm" in log:  # drop the end-of-training summary row, if any
        log = log[log.grad_norm.notna()].copy()
    roll = roll[roll.step < log.step.max()].copy()
    roll["acc"] = roll.correct.apply(np.mean)
    roll["cut"] = roll.cut_off.apply(np.mean)
    roll["tokens"] = roll.n_tokens.apply(np.mean)
    roll["wrong"] = 1 - roll.acc - roll.cut
    if (roll.wrong < -1e-9).any():
        raise ValueError("a rollout is both correct and truncated")
    roll["success_groups"] = roll.correct.map(lambda c: np.reshape(c, (-1, group)).any(1).mean())
    roll = roll.merge(teach, on="step", validate="one_to_one")
    roll["reprompt"] = roll.reprompted / roll.samples
    log = log.rename(columns={"self_distillation/success_group_fraction": "success"})
    if "success" in log:
        log["success"] = log.success.ffill()
    return roll.reset_index(drop=True), log.reset_index(drop=True)


def collapse_step(
    roll: pd.DataFrame, window: int = COLLAPSE_WINDOW, threshold: float = COLLAPSE_THRESHOLD
) -> int | None:
    """First step at which the moving-average truncation rate reaches ``threshold`` (``None`` if never)."""
    hit = roll.step[roll.cut.rolling(window).mean() >= threshold]
    return int(hit.iloc[0]) if len(hit) else None


def phase_table(
    runs: dict[str, tuple[pd.DataFrame, pd.DataFrame]], window: tuple[int, int] = (400, 460)
) -> pd.DataFrame:
    """Rollout accuracy, truncation, length, reprompting and gradient norm in a shared step window."""
    lo, hi = window
    rows = []
    for name, (roll, log) in runs.items():
        r = roll[(roll.step >= lo) & (roll.step < hi)]
        g = log[(log.step >= lo) & (log.step < hi)]
        rows.append(
            {
                "run": name,
                "rollout_acc_%": 100 * r.acc.mean(),
                "truncated_%": 100 * r.cut.mean(),
                "mean_tokens": r.tokens.mean(),
                "reprompted_%": 100 * r.reprompt.mean(),
                "success_groups_%": 100 * g.success.mean(),  # as logged by TRL for the optimizer step
                "grad_norm": g.grad_norm.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("run")


def zero_signal_steps(log: pd.DataFrame) -> tuple[int, int]:
    """``(steps with no successful group, total steps)``: those steps carry no SDPO gradient."""
    none = log.success == 0
    return int(none.sum()), len(log)
