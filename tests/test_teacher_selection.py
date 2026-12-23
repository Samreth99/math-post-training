"""Quota-controlled SFT selection from teacher attempts (notebook 02)."""

import pandas as pd

from math_post_training.teacher.generation import exhausted_open_strata, fill_report, open_strata, select_sft

QUOTA = {"algebra|1": 2, "geometry|5": 2}


def row(pid, stratum, stage, accepted, order):
    subject, level = stratum.split("|")
    return {
        "problem_id": pid,
        "stratum": stratum,
        "subject": subject,
        "level": int(level),
        "stage": stage,
        "mode": "non-thinking",
        "accepted": accepted,
        "order": order,
    }


def attempts():
    return [
        row("a1", "algebra|1", "sft", True, 0),
        row("a2", "algebra|1", "sft", False, 1),
        row("a3", "algebra|1", "sft", True, 2),
        row("a4", "algebra|1", "sft", True, 3),  # beyond the quota: not selected
        row("g1", "geometry|5", "sft", False, 0),
        row("g2", "geometry|5", "sft", True, 1),
        row("r1", "geometry|5", "sft_reserve", True, 0),
        row("k1", "algebra|1", "kd", True, 0),  # KD rows never count toward SFT quotas
    ]


def test_open_strata():
    rows = attempts()
    assert open_strata(rows, QUOTA) == {}
    assert open_strata(rows[:2], QUOTA) == {"algebra|1": 1, "geometry|5": 2}


def test_reserve_only_after_candidates_are_exhausted():
    rows = [r for r in attempts() if r["stage"] != "sft_reserve"]
    sft_pool = pd.DataFrame(
        {"problem_id": ["a1", "a2", "a3", "a4", "g1", "g2", "g3"], "stratum": ["algebra|1"] * 4 + ["geometry|5"] * 3}
    )
    assert exhausted_open_strata(rows, QUOTA, sft_pool) == set()  # g3 untried
    assert exhausted_open_strata(rows, QUOTA, sft_pool[sft_pool.problem_id != "g3"]) == {"geometry|5"}


def test_select_sft_prefers_candidates_in_order_then_reserve():
    sel = select_sft(pd.DataFrame(attempts()), QUOTA)
    assert sorted(sel.problem_id) == ["a1", "a3", "g2", "r1"]
    assert sel.set_index("problem_id").from_reserve.to_dict() == {"a1": False, "a3": False, "g2": False, "r1": True}


def test_fill_report():
    rep = fill_report(pd.DataFrame(attempts()), QUOTA, {"algebra|1": 10, "geometry|5": 2}, {"geometry|5": 5}).set_index(
        "stratum"
    )
    assert rep.loc["algebra|1", "shortfall"] == 0 and rep.loc["algebra|1", "cand_left"] == 6
    assert rep.loc["geometry|5", "from_reserve"] == 1 and rep.loc["geometry|5", "reserve_left"] == 4
