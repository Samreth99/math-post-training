"""Pure building blocks of the leakage-free MATH partitioning (notebook 00).

Every function here is deterministic given its inputs and seed, and is unit-tested.
The orchestration (downloads, filtering order, file output) lives in
:mod:`math_post_training.data.pipeline`.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from math_post_training.grading import parse_boxed, same_answer

if TYPE_CHECKING:
    from collections.abc import Hashable

DEFAULT_DIFFICULTY_WEIGHTS: dict[int, float] = {1: 0.10, 2: 0.15, 3: 0.25, 4: 0.30, 5: 0.20}


# --------------------------------------------------------------------------- labels and ids
def to_level(x: object) -> int:
    """Extract the numeric difficulty level from labels such as ``"Level 3"`` (``-1`` if absent)."""
    m = re.search(r"\d", str(x))
    return int(m.group()) if m else -1


def to_subject(s: object) -> str:
    """Normalise a subject label to lowercase snake case (``"Counting & Probability"`` -> ``counting_probability``)."""
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def normalize_problem(text: str) -> str:
    """NFC-normalise and strip all whitespace: the key used for exact-duplicate matching."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def make_problem_id(text: str) -> str:
    """Stable 13-character id derived from the normalised problem text."""
    return "p" + hashlib.sha1(normalize_problem(text).encode("utf-8")).hexdigest()[:12]


def stratum_labels(df: pd.DataFrame) -> pd.Series:
    """``subject|level`` label of every row."""
    return df["subject"] + "|" + df["level"].astype(str)


# --------------------------------------------------------------------------- deduplication
def near_duplicate_pairs(
    a: Sequence[str],
    b: Sequence[str],
    threshold: float,
    same: bool = False,
    chunk: int = 500,
) -> list[tuple[int, int, float]]:
    """Return ``(i, j, cosine)`` for pairs whose character 3-5-gram TF-IDF cosine is >= ``threshold``.

    N-grams present in more than 5% of documents are dropped so that boilerplate phrasing
    ("Find the value of") does not dominate the similarity. With ``same=True`` ``b`` is
    ignored and each unordered pair ``i < j`` of ``a`` is reported once.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_df=0.05, sublinear_tf=True, dtype=np.float32)
    vec.fit(list(a) if same else list(a) + list(b))
    mat_a = vec.transform(a)
    mat_b_t = (mat_a if same else vec.transform(b)).T.tocsc()
    out: list[tuple[int, int, float]] = []
    for start in range(0, mat_a.shape[0], chunk):
        sims = (mat_a[start : start + chunk] @ mat_b_t).tocoo()
        for i, j, v in zip(sims.row, sims.col, sims.data, strict=True):
            if v >= threshold and (not same or start + i < j):
                out.append((start + int(i), int(j), float(v)))
    return out


def gold_kind(answer: str) -> str:
    """Classify a reference answer by how Math-Verify parses it.

    ``symbolic`` answers parse to a mathematical object and verify against themselves;
    ``string_fallback`` answers parse only as text; anything else is ``unparseable``.
    Only symbolic answers are kept in the training pool, so rewards are reliable.
    """
    try:
        parsed = parse_boxed(answer)
    except Exception:
        return "unparseable"
    if not parsed or not same_answer(answer, answer):
        return "unparseable"
    return "symbolic" if any(not isinstance(x, str) for x in parsed) else "string_fallback"


# --------------------------------------------------------------------------- stratified allocation
def allocate(total: int, shares: Mapping[Hashable, float], capacity: Mapping[Hashable, int]) -> dict[Hashable, int]:
    """Split ``total`` into integers proportional to ``shares`` without exceeding ``capacity``.

    Uses largest-remainder rounding and redistributes any overflow from saturated keys to
    the remaining ones until ``total`` is reached.

    Raises:
        ValueError: if the combined capacity of keys with a positive share is below ``total``.
    """
    alloc: dict[Hashable, int] = dict.fromkeys(shares, 0)
    keys = sorted(shares)
    while True:
        left = total - sum(alloc.values())
        active = [k for k in keys if shares[k] > 0 and capacity[k] > alloc[k]]
        if left <= 0 or not active:
            break
        denom = sum(shares[k] for k in active)
        raw = {k: left * shares[k] / denom for k in active}
        for k in active:
            alloc[k] += min(int(raw[k]), capacity[k] - alloc[k])
        extra = total - sum(alloc.values())
        for k in sorted(active, key=lambda k: -(raw[k] - int(raw[k]))):
            if extra <= 0:
                break
            if capacity[k] > alloc[k]:
                alloc[k] += 1
                extra -= 1
    if sum(alloc.values()) != total:
        raise ValueError(f"cannot allocate {total}: capacity of the requested keys is {sum(alloc.values())}")
    return alloc


def take_by_stratum(df: pd.DataFrame, counts: Mapping[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take the first ``counts[stratum]`` rows of each ``subject|level`` stratum (in current row order).

    Returns ``(taken, remaining)``.
    """
    strata = stratum_labels(df)
    mask = df.groupby(strata).cumcount() < strata.map(counts).fillna(0)
    return df[mask], df[~mask]


def sample_weighted(
    df: pd.DataFrame,
    n: int,
    weights: Mapping[int, float] | None,
    reference: Mapping[int, Mapping[str, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample ``n`` rows: difficulty levels by ``weights``, subjects by a shared ``reference`` per level.

    Using the same subject reference for the SFT and KD candidates keeps their subject mix
    identical within each difficulty level. ``weights=None`` samples levels proportionally.
    """
    by_level = df.groupby("level").size().to_dict()
    shares = {lvl: weights.get(lvl, 0) for lvl in by_level} if weights else dict(by_level)
    per_level = allocate(n, shares, by_level)
    counts: dict[str, int] = {}
    for lvl, n_level in per_level.items():
        if n_level == 0:
            continue
        have = df[df.level == lvl].groupby("subject").size().to_dict()
        cap = {sub: have.get(sub, 0) for sub in reference[lvl]}
        for sub, k in allocate(n_level, reference[lvl], cap).items():
            if k:
                counts[f"{sub}|{lvl}"] = k
    return take_by_stratum(df, counts)


def add_generation_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Interleave strata in a reproducible order and add an ``order`` column.

    Row ``i`` of a stratum of size ``n`` gets position ``(i + U[0,1)) / n``; sorting by position
    spreads every stratum uniformly, so any prefix of the result is approximately representative
    of the whole partition. Methods with different compute budgets can then train on prefixes
    of the same question order.
    """
    rng = np.random.default_rng(seed)
    strata = stratum_labels(df)
    i = df.groupby(strata).cumcount()
    n = df.groupby(strata)["problem_id"].transform("size")
    out = df.assign(_pos=(i + rng.random(len(df))) / n)
    out = out.sort_values(["_pos", "problem_id"]).reset_index(drop=True)
    out["order"] = np.arange(len(out))
    return out.drop(columns="_pos")


def prefix_gap(df: pd.DataFrame, k: int, column: str) -> float:
    """Largest absolute gap, in percentage points, between the ``column`` mix of the first ``k`` rows and all rows."""
    full = df[column].value_counts(normalize=True)
    prefix = df.head(k)[column].value_counts(normalize=True).reindex(full.index).fillna(0)
    return float((prefix - full).abs().max() * 100)


def build_sft_quotas(
    sft_candidates: pd.DataFrame,
    target: int,
    difficulty_weights: Mapping[int, float],
) -> tuple[dict[int, int], dict[str, int]]:
    """Per-level and per-stratum quotas for the final SFT set.

    Levels follow ``difficulty_weights``; within a level, subjects are proportional to the
    number of candidates. Returns ``(level_quota, stratum_quota)``.
    """
    cand_cap = stratum_labels(sft_candidates).value_counts().to_dict()
    level_quota = allocate(target, difficulty_weights, sft_candidates.level.value_counts().to_dict())
    quota: dict[str, int] = {}
    for lvl, n_level in sorted(level_quota.items()):
        cap = {s: n for s, n in cand_cap.items() if int(s.split("|")[1]) == lvl}
        for stratum, k in allocate(n_level, cap, cap).items():
            if k:
                quota[stratum] = k
    if sum(quota.values()) != target:
        raise ValueError("SFT quotas do not add up to the target")
    return {int(k): int(v) for k, v in level_quota.items()}, quota


def assert_disjoint(partitions: Mapping[str, pd.DataFrame], columns: Iterable[str] = ("problem_id", "key")) -> None:
    """Raise ``ValueError`` if any column has duplicates within a partition or overlaps between two."""
    for col in columns:
        for name, df in partitions.items():
            if not df[col].is_unique:
                raise ValueError(f"duplicate {col} inside {name}")
        for a, b in combinations(partitions, 2):
            overlap = set(partitions[a][col]) & set(partitions[b][col])
            if overlap:
                raise ValueError(f"{len(overlap)} overlapping {col} between {a} and {b}")
