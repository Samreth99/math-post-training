"""Rebuild the README figures and tables from the files shipped in ``results/`` (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from math_post_training.evaluation import plots
from math_post_training.evaluation.sdpo_diagnostics import collapse_step, load_run, phase_table, zero_signal_steps

SDPO_RUNS = {
    "S5: EMA teacher, rate 0.05": "sdpo_diagnostics.zip",
    "S5b: EMA teacher, rate 0.01": "sdpo_ema001_diagnostics.zip",
    "S5c: frozen teacher": "sdpo_frozen_diagnostics.zip",
}


def build_report(results_dir: str | Path = "results", assets_dir: str | Path = "assets") -> dict[str, object]:
    results_dir, assets_dir = Path(results_dir), Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(results_dir / "math500_results.csv")
    plots.accuracy_vs_compute(table, assets_dir / "accuracy_vs_compute.png")

    runs = {name: load_run(results_dir / "sdpo_diagnostics" / z) for name, z in SDPO_RUNS.items()}
    collapse = {name: collapse_step(roll) for name, (roll, _) in runs.items()}
    plots.sdpo_dynamics(runs, assets_dir / "sdpo_training_dynamics.png", collapse)
    phases = phase_table(runs).round(2)
    phases["collapse_step"] = pd.Series(collapse, dtype="Int64")
    zero = {name: zero_signal_steps(log) for name, (_, log) in runs.items()}
    phases["zero_signal_steps"] = pd.Series({k: f"{a}/{b}" for k, (a, b) in zero.items()})
    phases.to_csv(results_dir / "sdpo_steps_400_459.csv")
    return {"collapse_step": collapse, "zero_signal_steps": zero}
