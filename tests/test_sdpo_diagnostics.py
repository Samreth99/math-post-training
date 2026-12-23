"""SDPO collapse analysis reproduces Table 3 of the report from the shipped diagnostic archives."""

from pathlib import Path

import pandas as pd
import pytest

from math_post_training.evaluation.sdpo_diagnostics import collapse_step, load_run, phase_table, zero_signal_steps

DIAG = Path(__file__).resolve().parents[1] / "results" / "sdpo_diagnostics"
RUNS = {"S5": "sdpo_diagnostics.zip", "S5b": "sdpo_ema001_diagnostics.zip", "S5c": "sdpo_frozen_diagnostics.zip"}

pytestmark = pytest.mark.skipif(
    not all((DIAG / z).exists() for z in RUNS.values()), reason="diagnostic archives not present"
)


@pytest.fixture(scope="module")
def runs():
    return {name: load_run(DIAG / z) for name, z in RUNS.items()}


def test_table3_steps_400_459(runs):
    t = phase_table(runs).round(2)
    assert t.loc["S5", ["rollout_acc_%", "truncated_%", "reprompted_%", "success_groups_%"]].tolist() == [
        0.0,
        99.58,
        0.0,
        0.0,
    ]
    assert t.loc["S5b", ["rollout_acc_%", "truncated_%", "reprompted_%", "success_groups_%"]].tolist() == [
        6.25,
        92.5,
        15.42,
        19.17,
    ]
    assert t.loc["S5c", ["rollout_acc_%", "truncated_%", "reprompted_%", "success_groups_%"]].tolist() == [
        72.71,
        4.38,
        87.08,
        88.75,
    ]
    assert round(t.loc["S5c", "mean_tokens"]) == 879 and round(t.loc["S5", "mean_tokens"]) == 4087


def test_collapse_steps_and_zero_signal(runs):
    assert {n: collapse_step(r) for n, (r, _) in runs.items()} == {"S5": 114, "S5b": 348, "S5c": None}
    assert {n: zero_signal_steps(lg) for n, (_, lg) in runs.items()} == {
        "S5": (898, 1060),
        "S5b": (38, 460),
        "S5c": (2, 1660),
    }


def test_zero_signal_steps_have_zero_gradient(runs):
    for _, log in runs.values():
        assert (log.grad_norm[log.success == 0] == 0).all()


def test_collapse_step_synthetic():
    roll = pd.DataFrame({"step": range(30), "cut": [0.0] * 15 + [1.0] * 15})
    assert collapse_step(roll, window=10, threshold=0.5) == 19
    assert collapse_step(roll.assign(cut=0.1)) is None
