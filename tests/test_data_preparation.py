"""Pure partitioning logic of notebook 00."""

import numpy as np
import pandas as pd
import pytest

from math_post_training.data import preparation as prep


def make_pool(n_per_stratum=20, levels=(1, 2, 3, 4, 5), subjects=("algebra", "geometry", "prealgebra"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in subjects:
        for lvl in levels:
            for k in range(n_per_stratum + int(rng.integers(0, 10))):
                text = f"{s} level {lvl} problem {k}"
                rows.append({"problem": text, "subject": s, "level": lvl, "problem_id": prep.make_problem_id(text)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- labels and ids
@pytest.mark.parametrize(("raw", "level"), [("Level 3", 3), ("Level ?", -1), (5, 5)])
def test_to_level(raw, level):
    assert prep.to_level(raw) == level


def test_to_subject():
    assert prep.to_subject("Counting & Probability") == "counting_probability"
    assert prep.to_subject("Intermediate Algebra") == "intermediate_algebra"


def test_problem_id_ignores_whitespace_and_unicode_form():
    a = "Find  x if\n x+1=2."
    b = "Find x if x+1=2."
    assert prep.make_problem_id(a) == prep.make_problem_id(b)
    assert prep.make_problem_id("caf\u00e9") == prep.make_problem_id("cafe\u0301")  # NFC
    assert len(prep.make_problem_id(a)) == 13 and prep.make_problem_id(a).startswith("p")


# --------------------------------------------------------------------------- dedup and gold answers
def test_near_duplicate_pairs_finds_paraphrase_only():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    # max_df=0.05 drops n-grams in >5% of documents, so the corpus must exceed 40 documents
    # for an n-gram shared by exactly two of them to survive.
    filler = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz +=0123456789"), 60)) for _ in range(60)]
    a = ["Below is the graph of y = a sin(bx + c) + d for some positive constants a, b, c, d. Find a."]
    b = ["Below is the graph of y = a sin(bx + c) + d for some positive constants a, b, c, d. Find d.", *filler]
    pairs = prep.near_duplicate_pairs(a, b, 0.85)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0)]


def test_near_duplicate_pairs_same_reports_each_pair_once():
    pytest.importorskip("sklearn")
    texts = ["the same problem text about triangles", "the same problem text about triangles!"] + [
        f"distinct item {i} {i * 7}" for i in range(40)
    ]
    pairs = prep.near_duplicate_pairs(texts, texts, 0.9, same=True)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


@pytest.mark.parametrize(("answer", "kind"), [("3", "symbolic"), (r"\frac{1}{2}", "symbolic"), ("", "unparseable")])
def test_gold_kind(answer, kind):
    assert prep.gold_kind(answer) == kind


# --------------------------------------------------------------------------- allocation
def test_allocate_examples_from_notebook():
    assert prep.allocate(10, {"a": 1, "b": 1}, {"a": 100, "b": 3}) == {"a": 7, "b": 3}
    assert prep.allocate(10, {"a": 3, "b": 1}, {"a": 100, "b": 100}) == {"a": 8, "b": 2}


def test_allocate_respects_capacity_and_total():
    shares = {1: 0.1, 2: 0.15, 3: 0.25, 4: 0.3, 5: 0.2}
    cap = {1: 50, 2: 1000, 3: 1000, 4: 1000, 5: 1000}
    alloc = prep.allocate(1000, shares, cap)
    assert sum(alloc.values()) == 1000
    assert alloc[1] == 50
    assert all(alloc[k] <= cap[k] for k in alloc)


def test_allocate_raises_when_impossible():
    with pytest.raises(ValueError, match="cannot allocate"):
        prep.allocate(10, {"a": 1}, {"a": 3})


def test_allocate_zero_share_keys_get_nothing():
    assert prep.allocate(5, {"a": 0, "b": 1}, {"a": 10, "b": 10}) == {"a": 0, "b": 5}


# --------------------------------------------------------------------------- stratified sampling
def test_take_by_stratum_takes_first_rows_in_order():
    pool = make_pool()
    taken, rest = prep.take_by_stratum(pool, {"algebra|1": 3, "geometry|5": 2})
    assert len(taken) == 5 and len(rest) == len(pool) - 5
    first_alg = pool[(pool.subject == "algebra") & (pool.level == 1)].head(3)
    assert set(first_alg.problem_id) <= set(taken.problem_id)


def test_sample_weighted_hits_level_weights_and_shared_reference():
    pool = make_pool(n_per_stratum=60)
    ref_counts = pool.groupby(["level", "subject"]).size()
    reference = {int(lvl): ref_counts[lvl].to_dict() for lvl in ref_counts.index.get_level_values(0).unique()}
    weights = prep.DEFAULT_DIFFICULTY_WEIGHTS
    taken, rest = prep.sample_weighted(pool, 200, weights, reference)
    assert len(taken) == 200 and len(rest) == len(pool) - 200
    assert taken.level.value_counts().sort_index().to_dict() == {1: 20, 2: 30, 3: 50, 4: 60, 5: 40}


def test_generation_order_is_deterministic_and_prefix_representative():
    pool = make_pool(n_per_stratum=40)
    a = prep.add_generation_order(pool, seed=42)
    b = prep.add_generation_order(pool.sample(frac=1, random_state=1).sort_values("problem_id"), seed=42)
    assert list(a.order) == list(range(len(a)))
    assert a.problem_id.tolist() == prep.add_generation_order(pool, seed=42).problem_id.tolist()
    assert len(b) == len(a)
    for k in (100, 200, 300):
        assert prep.prefix_gap(a, k, "level") < 5.0
        assert prep.prefix_gap(a, k, "subject") < 5.0
    assert prep.prefix_gap(a, len(a), "level") == 0.0


def test_build_sft_quotas_sum_and_level_split():
    pool = make_pool(n_per_stratum=80)
    level_quota, quota = prep.build_sft_quotas(pool, 300, prep.DEFAULT_DIFFICULTY_WEIGHTS)
    assert sum(quota.values()) == 300
    assert level_quota == {1: 30, 2: 45, 3: 75, 4: 90, 5: 60}
    for lvl, n in level_quota.items():
        assert sum(k for s, k in quota.items() if s.endswith(f"|{lvl}")) == n


def test_assert_disjoint():
    a = pd.DataFrame({"problem_id": ["p1", "p2"], "key": ["x", "y"]})
    b = pd.DataFrame({"problem_id": ["p3"], "key": ["z"]})
    prep.assert_disjoint({"a": a, "b": b})
    with pytest.raises(ValueError, match="overlapping"):
        prep.assert_disjoint({"a": a, "b": a.head(1)})
    with pytest.raises(ValueError, match="duplicate"):
        prep.assert_disjoint({"a": pd.concat([a, a])})
