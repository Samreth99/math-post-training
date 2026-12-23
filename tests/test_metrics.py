"""MATH-500 grading and metric tables."""

import pandas as pd
import pytest

from math_post_training.evaluation import metrics


def answer(text, n_tokens=100, finish="stop"):
    return {"completion": text, "n_tokens": n_tokens, "finish_reason": finish}


@pytest.fixture
def problems():
    return pd.DataFrame(
        {
            "uid": ["u1", "u2", "u3"],
            "problem_id": ["p1", "p2", "p3"],
            "subject": ["algebra", "algebra", "geometry"],
            "level": [1, 2, 3],
            "answer": ["3", "5", "7"],
        }
    )


@pytest.fixture
def graded(problems):
    greedy_a = {"u1": answer(r"\boxed{3}"), "u2": answer(r"\boxed{4}"), "u3": answer(r"\boxed{7}", 4096, "length")}
    samples_a = {
        "u1": {"samples": [answer(r"\boxed{3}")] * 4},
        "u2": {"samples": [answer(r"\boxed{5}"), answer("none"), answer(r"\boxed{4}"), answer(r"\boxed{4}")]},
        "u3": {"samples": [answer(r"\boxed{7}", 4096, "length")] * 4},
    }
    greedy_b = {u: answer(r"\boxed{" + a + "}") for u, a in zip(problems.uid, problems.answer, strict=True)}
    samples_b = {
        u: {"samples": [answer(r"\boxed{" + a + "}")] * 4} for u, a in zip(problems.uid, problems.answer, strict=True)
    }
    return pd.concat(
        [
            metrics.grade_model("a", problems, greedy_a, samples_a),
            metrics.grade_model("b", problems, greedy_b, samples_b),
        ],
        ignore_index=True,
    )


def test_grade_model_counts_truncation_as_wrong(graded):
    a = graded[graded.model == "a"].set_index("uid")
    assert a.correct.tolist() == [True, False, False]
    assert a.loc["u3", "status"] == "cut_off" and a.loc["u3", "truncated"]
    assert a.loc["u2", "avg_n"] == pytest.approx(0.25) and a.loc["u2", "pass_n"]
    assert a.loc["u3", "n_correct_samples"] == 0 and a.loc["u3", "cut_off_n"] == 1.0


def test_accuracy_table(graded):
    t = metrics.accuracy_table(graded, order=["b", "a"])
    assert t.index.tolist() == ["b", "a"]
    assert t.loc["a", "greedy"] == pytest.approx(33.3)
    assert t.loc["a", "avg@n"] == pytest.approx(round(100 * (1 + 0.25 + 0) / 3, 1))
    assert t.loc["a", "pass@n"] == pytest.approx(66.7)
    assert t.loc["a", "truncated_%"] == pytest.approx(33.3)
    assert t.loc["a", "finished_acc"] == pytest.approx(50.0)
    assert t.loc["a", "wrong_by_cutoff_%"] == pytest.approx(50.0)
    assert t.loc["b", "greedy"] == 100.0


def test_outcome_breakdown_and_differences(graded):
    out = metrics.outcome_table(graded)
    assert out.loc["a"].sum() == pytest.approx(100.0, abs=0.2)
    assert out.loc["a", "cut_off"] == pytest.approx(33.3)
    by_level = metrics.breakdown(graded, "level")
    assert by_level.loc[1, "a"] == 100.0 and by_level.loc[2, "a"] == 0.0
    diff = metrics.differences(graded, [("a", "b")]).iloc[0]
    assert diff.greedy_diff == pytest.approx(66.7)


def test_missing_answers_and_sample_count(problems):
    with pytest.raises(KeyError):
        metrics.grade_model("x", problems, {}, {})
    greedy = {u: answer("x") for u in problems.uid}
    with pytest.raises(ValueError, match="samples"):
        metrics.grade_model("x", problems, greedy, {u: {"samples": [answer("x")]} for u in problems.uid})


def test_subset_eval_hours():
    meta = {
        "load_seconds": 360,
        "greedy_seconds": 720,
        "sampled_seconds": 1440,
        "greedy_tokens": 1000,
        "sampled_tokens": 4000,
    }
    assert metrics.subset_eval_hours(meta, 500, 2000) == pytest.approx((360 + 360 + 720) / 3600)
