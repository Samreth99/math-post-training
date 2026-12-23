"""End-to-end dataset preparation (notebook 00).

``mpt prepare-data --config configs/data.yaml`` reproduces the published partitions:

1. load MATH train + test and MATH-500 at pinned revisions;
2. drop exact duplicates, all MATH-500 problems and near-duplicates (TF-IDF cosine);
3. keep problems whose gold answer Math-Verify parses symbolically;
4. carve stratified validation / SFT-candidate / KD-candidate / reserve partitions;
5. fix a prefix-representative generation order and the SFT quotas;
6. check integrity and write JSONL files plus a manifest with SHA-256 hashes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from math_post_training.constants import DATASET_REVISIONS, MATH_SUBJECTS, SEED
from math_post_training.data import preparation as prep
from math_post_training.grading import last_boxed, same_answer
from math_post_training.utils.io import atomic_write_json, sha256_file

log = logging.getLogger(__name__)

PARTITION_COLUMNS = ["order", "problem_id", "problem", "solution", "answer", "subject", "level", "source", "gold_kind"]
MATH500_COLUMNS = ["problem_id", "problem", "solution", "answer", "subject", "level", "unique_id", "gold_kind"]


@dataclass
class DataConfig:
    output_dir: str = "data"
    seed: int = SEED
    n_validation: int = 200
    n_sft_candidates: int = 3000
    n_kd_candidates: int = 3600
    target_sft: int = 1000
    difficulty_weights: dict[int, float] = field(default_factory=lambda: dict(prep.DEFAULT_DIFFICULTY_WEIGHTS))
    near_dup_vs_math500: float = 0.85
    near_dup_inside_pool: float = 0.95
    max_prefix_gap_pp: float = 2.0
    math_dataset: str = "EleutherAI/hendrycks_math"
    math500_dataset: str = "HuggingFaceH4/MATH-500"
    revisions: dict[str, str] = field(default_factory=lambda: dict(DATASET_REVISIONS))


def load_sources(cfg: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download MATH (all subjects, train + test) and MATH-500 at the pinned revisions."""
    from datasets import load_dataset

    rev = cfg.revisions[cfg.math_dataset]
    parts = []
    for subject in MATH_SUBJECTS:
        ds = load_dataset(cfg.math_dataset, subject, revision=rev)
        for split in ("train", "test"):
            part = ds[split].to_pandas()
            part["type"], part["source"] = subject, split
            parts.append(part)
    # train before test, matching the original notebook's row order
    parts = parts[0::2] + parts[1::2]
    math_raw = pd.concat(parts, ignore_index=True)
    m500_raw = load_dataset(cfg.math500_dataset, split="test", revision=cfg.revisions[cfg.math500_dataset]).to_pandas()
    return math_raw, m500_raw


def clean_pool(
    math_raw: pd.DataFrame, m500_raw: pd.DataFrame, cfg: DataConfig
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Steps 2-3: answers, ids, deduplication, decontamination and gold-answer filtering."""
    audit: dict[str, Any] = {}
    math_df = pd.DataFrame(
        {
            "problem": math_raw.problem,
            "solution": math_raw.solution,
            "level": math_raw.level.map(prep.to_level),
            "subject": math_raw.type.map(prep.to_subject),
            "source": math_raw.source,
        }
    ).reset_index(drop=True)
    m500 = pd.DataFrame(
        {
            "problem": m500_raw.problem,
            "solution": m500_raw.solution,
            "answer": m500_raw.answer,
            "level": m500_raw.level.map(prep.to_level),
            "subject": m500_raw.subject.map(prep.to_subject),
            "unique_id": m500_raw.unique_id,
        }
    ).reset_index(drop=True)

    math_df["answer"] = math_df.solution.map(last_boxed)
    audit["solutions_without_box"] = int(math_df.answer.isna().sum())
    math_df = math_df.dropna(subset=["answer"]).reset_index(drop=True)
    for d in (math_df, m500):
        d["key"] = d.problem.map(prep.normalize_problem)
        d["problem_id"] = d.problem.map(prep.make_problem_id)

    n = len(math_df)
    math_df = math_df.drop_duplicates("key").reset_index(drop=True)
    audit["exact_duplicates_removed"] = n - len(math_df)
    in_math = m500.key.isin(set(math_df.key))
    audit["math500_found_exactly"] = int(in_math.sum())
    pool = math_df[~math_df.key.isin(set(m500.key))].reset_index(drop=True)

    missing = m500[~in_math]
    if len(missing):  # MATH-500 problems whose text changed slightly: remove their closest match
        pairs = prep.near_duplicate_pairs(missing.problem, pool.problem, 0.90)
        if len({i for i, _, _ in pairs}) != len(missing):
            raise ValueError("some MATH-500 problems are not in this MATH copy at all")
        pool = pool.drop(index=[j for _, j, _ in pairs]).reset_index(drop=True)

    pairs = prep.near_duplicate_pairs(pool.problem, m500.problem, cfg.near_dup_vs_math500)
    drop = {i for i, _, _ in pairs}
    audit["near_dup_vs_math500_removed"] = len(drop)
    pool = pool.drop(index=list(drop)).reset_index(drop=True)

    pairs = prep.near_duplicate_pairs(pool.problem, pool.problem, cfg.near_dup_inside_pool, same=True)
    drop = {j for _, j, _ in pairs}
    audit["near_dup_inside_pool_removed"] = len(drop)
    pool = pool.drop(index=list(drop)).reset_index(drop=True)

    kinds = {a: prep.gold_kind(a) for a in pool.answer.unique()}
    pool["gold_kind"] = pool.answer.map(kinds)
    audit["gold_kinds_pool"] = pool.gold_kind.value_counts().to_dict()
    pool = pool[pool.gold_kind == "symbolic"].reset_index(drop=True)
    m500["gold_kind"] = m500.answer.map(prep.gold_kind)
    audit["gold_kinds_math500"] = m500.gold_kind.value_counts().to_dict()
    audit["math500_answer_vs_solution_disagreements"] = sum(
        not same_answer(a, last_boxed(s) or "") for a, s in zip(m500.answer, m500.solution, strict=True)
    )
    audit["clean_pool"] = len(pool)
    return pool, m500, audit


def partition(pool: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Step 4-5: stratified partitions in generation order."""
    pool = pool.sort_values("problem_id").sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    strata = {f"{s}|{lvl}": int(n) for (s, lvl), n in pool.groupby(["subject", "level"]).size().items()}
    validation, rest = prep.take_by_stratum(pool, prep.allocate(cfg.n_validation, strata, strata))

    ref_counts = rest.groupby(["level", "subject"]).size()
    reference = {int(lvl): ref_counts[lvl].to_dict() for lvl in ref_counts.index.get_level_values(0).unique()}
    weights = {int(k): float(v) for k, v in cfg.difficulty_weights.items()}
    sft, rest = prep.sample_weighted(rest, cfg.n_sft_candidates, weights, reference)
    kd, reserve = prep.sample_weighted(rest, cfg.n_kd_candidates, weights, reference)
    parts = {"validation": validation, "sft_candidates": sft, "kd_candidates": kd, "reserve": reserve}
    return {name: prep.add_generation_order(df, cfg.seed + k) for k, (name, df) in enumerate(parts.items())}


def check_prefixes(parts: dict[str, pd.DataFrame], cfg: DataConfig) -> dict[str, dict[int, dict[str, float]]]:
    """Every listed prefix of the SFT/KD order keeps the level and subject mix within ``max_prefix_gap_pp``."""
    report: dict[str, dict[int, dict[str, float]]] = {}
    for name in ("sft_candidates", "kd_candidates"):
        df = parts[name].assign(stratum=prep.stratum_labels(parts[name]))
        report[name] = {}
        for k in (300, 500, 1000, 1500, 2500, len(df)):
            gaps = {col: prep.prefix_gap(df, k, col) for col in ("level", "subject", "stratum")}
            if gaps["level"] >= cfg.max_prefix_gap_pp or gaps["subject"] >= cfg.max_prefix_gap_pp:
                raise ValueError(f"first {k} rows of {name} do not keep the level/subject mix: {gaps}")
            report[name][k] = gaps
    return report


def prepare_dataset(cfg: DataConfig) -> dict[str, Any]:
    """Run the full pipeline and write the dataset to ``cfg.output_dir``; returns the manifest."""
    out = Path(cfg.output_dir)
    (out / "audit").mkdir(parents=True, exist_ok=True)

    math_raw, m500_raw = load_sources(cfg)
    pool, m500, audit = clean_pool(math_raw, m500_raw, cfg)
    parts = partition(pool, cfg)
    audit["prefix_gaps"] = check_prefixes(parts, cfg)

    level_quota, quota = prep.build_sft_quotas(parts["sft_candidates"], cfg.target_sft, cfg.difficulty_weights)
    cand_cap = prep.stratum_labels(parts["sft_candidates"]).value_counts().to_dict()
    res_cap = prep.stratum_labels(parts["reserve"]).value_counts().to_dict()
    sft_quotas = {
        "target_total": cfg.target_sft,
        "per_level": level_quota,
        "quota": quota,
        "candidates": {s: int(cand_cap[s]) for s in quota},
        "reserve_available": {s: int(res_cap.get(s, 0)) for s in quota},
        "rule": "fill each stratum in `order` from sft_candidates, then from reserve (same stratum); "
        "never use kd, validation or math500",
    }

    prep.assert_disjoint({**parts, "math500": m500})
    sizes = {k: len(v) for k, v in parts.items()}
    if sum(sizes.values()) != len(pool):
        raise ValueError("partitions do not cover the clean pool")
    audit["partition_sizes"] = sizes
    log.info("partition sizes: %s", sizes)

    for name, df in parts.items():
        df[PARTITION_COLUMNS].to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    m500[MATH500_COLUMNS].to_json(out / "math500.jsonl", orient="records", lines=True, force_ascii=False)
    atomic_write_json(out / "sft_quotas.json", sft_quotas)
    atomic_write_json(out / "audit" / "audit.json", json.loads(json.dumps(audit, default=int)))

    files = {
        p.relative_to(out).as_posix(): {"sha256": sha256_file(p)}
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "params": asdict(cfg),
        "sources": {
            cfg.math_dataset: cfg.revisions[cfg.math_dataset],
            cfg.math500_dataset: cfg.revisions[cfg.math500_dataset],
        },
        "packages": _versions(["math-verify", "datasets", "pandas", "numpy", "scikit-learn"]),
        "files": files,
    }
    atomic_write_json(out / "manifest.json", manifest)
    return manifest


def _versions(packages: list[str]) -> dict[str, str]:
    out = {}
    for p in packages:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "not installed"
    return out
