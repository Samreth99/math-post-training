"""Resumable teacher-trace generation with quota-controlled SFT selection (notebook 02).

Stages:

* ``sft``         - SFT candidates in fixed order; a ``subject|level`` stratum stops once its quota
                    of accepted (correct and complete) answers is full.
* ``sft_reserve`` - reserve problems of the same stratum, only when its candidates ran out.
* ``kd``          - all KD candidates, kept regardless of correctness (off-policy KD pool).

Each chunk is written to its own shard (and optionally pushed to the Hub) so a preempted session
loses at most one chunk. Re-running skips finished problems; a changed generation config is refused.
"""

from __future__ import annotations

import glob
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from math_post_training.constants import GRADER_SHA, SEED, STOP_IDS, TEACHER, format_prompt
from math_post_training.grading import grade_response
from math_post_training.utils.io import atomic_write_json, read_json, read_jsonl, write_jsonl
from math_post_training.utils.runtime import assert_same_config

log = logging.getLogger(__name__)

SFT_STAGES = ("sft", "sft_reserve")


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    max_tokens: int = 2048


@dataclass
class TeacherGenConfig:
    data_dir: str = "data"  # output of `mpt prepare-data` (or a local copy of the Hub dataset)
    output_dir: str = "runs/teacher_traces"
    teacher: str = TEACHER.repo
    teacher_revision: str = TEACHER.revision
    data_revision: str = "local"
    thinking: bool = False
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    chunk_size: int = 256
    session_hours: float = 3.5
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 8192
    seed: int = SEED
    hub_repo: str | None = None  # e.g. "<user>/math-reasoning-teacher-traces": push each shard as it is written


# --------------------------------------------------------------------------- pure selection logic
def load_partition(data_dir: str | Path, name: str) -> pd.DataFrame:
    """Read one partition of the dataset, sorted by its fixed ``order``, with a ``stratum`` column."""
    df = pd.DataFrame(read_jsonl(Path(data_dir) / f"{name}.jsonl"))
    df["level"], df["order"] = df.level.astype(int), df["order"].astype(int)
    df["stratum"] = df.subject + "|" + df.level.astype(str)
    return df.sort_values("order").reset_index(drop=True)


def accepted_by_stratum(rows: Sequence[Mapping[str, Any]]) -> Counter[str]:
    return Counter(r["stratum"] for r in rows if r["stage"] in SFT_STAGES and r["accepted"])


def open_strata(rows: Sequence[Mapping[str, Any]], quota: Mapping[str, int]) -> dict[str, int]:
    """Strata still below quota, mapped to the number of accepted answers missing."""
    got = accepted_by_stratum(rows)
    return {st: q - got[st] for st, q in quota.items() if got[st] < q}


def exhausted_open_strata(
    rows: Sequence[Mapping[str, Any]], quota: Mapping[str, int], sft_pool: pd.DataFrame
) -> set[str]:
    """Open strata whose SFT candidates have all been tried: only these may draw from the reserve."""
    tried = {r["problem_id"] for r in rows if r["stage"] == "sft"}
    left = set(sft_pool[~sft_pool.problem_id.isin(tried)].stratum)
    return set(open_strata(rows, quota)) - left


def select_sft(df: pd.DataFrame, quota: Mapping[str, int]) -> pd.DataFrame:
    """Per stratum, the first ``quota`` accepted rows in fixed order, candidates before reserve."""
    d = df[df.stage.isin(SFT_STAGES)]
    parts = []
    for st, q in quota.items():
        cand = d[(d.stratum == st) & (d.stage == "sft") & d.accepted].sort_values("order").head(q)
        res = d[(d.stratum == st) & (d.stage == "sft_reserve") & d.accepted].sort_values("order").head(q - len(cand))
        parts += [cand.assign(from_reserve=False), res.assign(from_reserve=True)]
    return pd.concat(parts).sort_values(["level", "subject", "from_reserve", "order"]).reset_index(drop=True)


def fill_report(
    df: pd.DataFrame,
    quota: Mapping[str, int],
    candidates: Mapping[str, int],
    reserve: Mapping[str, int],
) -> pd.DataFrame:
    """One row per stratum: quota, selected, attempts, acceptances, shortfall and untried problems."""
    d, sel = df[df.stage.isin(SFT_STAGES)], select_sft(df, quota)
    rows = []
    for st, q in quota.items():
        c, r, s = (
            d[(d.stratum == st) & (d.stage == "sft")],
            d[(d.stratum == st) & (d.stage == "sft_reserve")],
            sel[sel.stratum == st],
        )
        rows.append(
            {
                "stratum": st,
                "level": int(st.split("|")[1]),
                "quota": q,
                "selected": len(s),
                "shortfall": q - len(s),
                "from_candidates": int((~s.from_reserve).sum()),
                "from_reserve": int(s.from_reserve.sum()),
                "cand_tried": len(c),
                "cand_accepted": int(c.accepted.sum()),
                "cand_left": candidates.get(st, 0) - len(c),
                "reserve_tried": len(r),
                "reserve_accepted": int(r.accepted.sum()),
                "reserve_left": reserve.get(st, 0) - len(r),
            }
        )
    return pd.DataFrame(rows).sort_values(["level", "stratum"]).reset_index(drop=True)


# --------------------------------------------------------------------------- generation driver
class TeacherGenerator:
    """Drives the three generation stages over a shard store in ``cfg.output_dir``."""

    def __init__(self, cfg: TeacherGenConfig, llm: Any = None) -> None:
        self.cfg = cfg
        self.out = Path(cfg.output_dir)
        (self.out / "shards").mkdir(parents=True, exist_ok=True)
        self.run_id = time.strftime("%Y%m%d-%H%M%S")
        self.t_session = time.time()
        self.sft_pool = load_partition(cfg.data_dir, "sft_candidates")
        self.kd_pool = load_partition(cfg.data_dir, "kd_candidates")
        self.reserve_pool = load_partition(cfg.data_dir, "reserve")
        self.quota_file = read_json(Path(cfg.data_dir) / "sft_quotas.json")
        self.quota = {st: int(n) for st, n in self.quota_file["quota"].items()}
        self.rows: list[dict[str, Any]] = [
            r for f in sorted(glob.glob(str(self.out / "shards" / "*.jsonl"))) for r in read_jsonl(f)
        ]
        assert_same_config(
            self.out / "generation_config.json",
            {**asdict(cfg), "grader_sha": GRADER_SHA, "chunk_size": None, "session_hours": None, "hub_repo": None},
        )
        self._llm = llm
        self._api = None
        if cfg.hub_repo:
            from huggingface_hub import HfApi

            from math_post_training.utils.hub import get_hf_token

            self._api = HfApi(token=get_hf_token(required=True))
            self._api.create_repo(cfg.hub_repo, repo_type="dataset", private=True, exist_ok=True)

    # -- model ---------------------------------------------------------------------------------
    @property
    def llm(self) -> Any:
        if self._llm is None:
            from vllm import LLM

            self._llm = LLM(
                model=self.cfg.teacher,
                revision=self.cfg.teacher_revision,
                tokenizer_revision=self.cfg.teacher_revision,
                dtype=TEACHER.dtype,
                max_model_len=self.cfg.max_model_len,
                gpu_memory_utilization=self.cfg.gpu_memory_utilization,
                seed=self.cfg.seed,
            )
        return self._llm

    def _generate(self, problems: list[str]) -> list[Any]:
        from vllm import SamplingParams

        s = self.cfg.sampling
        params = SamplingParams(
            temperature=s.temperature,
            top_p=s.top_p,
            top_k=s.top_k,
            min_p=s.min_p,
            max_tokens=s.max_tokens,
            presence_penalty=s.presence_penalty,
            skip_special_tokens=False,
        )
        messages = [[{"role": "user", "content": format_prompt(p)}] for p in problems]
        return self.llm.chat(
            messages, params, chat_template_kwargs={"enable_thinking": self.cfg.thinking}, use_tqdm=False
        )

    def _push(self, rel: str, tries: int = 3) -> None:
        if self._api is None:
            return
        for i in range(tries):
            try:
                self._api.upload_file(
                    path_or_fileobj=str(self.out / rel),
                    path_in_repo=rel,
                    repo_id=self.cfg.hub_repo,
                    repo_type="dataset",
                )
                return
            except Exception as e:  # network errors: retry with back-off, then stop so chunks do not pile up unsaved
                log.warning("upload of %s failed (%d/%d): %r", rel, i + 1, tries, e)
                time.sleep(10 * (i + 1))
        raise RuntimeError(f"could not upload {rel}; local shards are kept, rerun to continue")

    # -- stages --------------------------------------------------------------------------------
    def make_rows(
        self, part: pd.DataFrame, outputs: Sequence[Any], stage: str, shard: str, seconds: float
    ) -> list[dict[str, Any]]:
        rows = []
        for (_, p), o in zip(part.iterrows(), outputs, strict=True):
            c = o.outputs[0]
            ids = [int(t) for t in c.token_ids]
            rows.append(
                {
                    "problem_id": p.problem_id,
                    "order": int(p["order"]),
                    "stage": stage,
                    "mode": "thinking" if self.cfg.thinking else "non-thinking",
                    "attempt": 1,
                    "subject": p.subject,
                    "level": int(p.level),
                    "stratum": p.stratum,
                    "source": p.source,
                    "gold": p.answer,
                    "prompt": format_prompt(p.problem),
                    "completion": c.text,
                    "token_ids": ids,
                    "n_tokens": len(ids),
                    "finish_reason": c.finish_reason,
                    "ends_with_eos": bool(ids) and ids[-1] in STOP_IDS,
                    **grade_response(p.answer, c.text, c.finish_reason, thinking=self.cfg.thinking).as_dict(),
                    "teacher_revision": self.cfg.teacher_revision,
                    "data_revision": self.cfg.data_revision,
                    "seed": self.cfg.seed,
                    "shard": shard,
                    "chunk_seconds": seconds,
                    "chunk_size": len(part),
                }
            )
        return rows

    def run_stage(
        self, stage: str, pool: pd.DataFrame, todo_filter: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    ) -> float:
        """Generate chunk by chunk until nothing is left or the session budget is spent; returns GPU seconds."""
        spent = 0.0
        while True:
            done = {r["problem_id"] for r in self.rows if r["stage"] == stage}
            todo = pool[~pool.problem_id.isin(done)]
            if todo_filter is not None:
                todo = todo_filter(todo)
            if todo.empty:
                break
            if time.time() - self.t_session > self.cfg.session_hours * 3600:
                log.info("session limit of %.1f h reached; rerun to continue", self.cfg.session_hours)
                break
            part = todo.head(self.cfg.chunk_size)
            t0 = time.time()
            outputs = self._generate(part.problem.tolist())
            secs = round(time.time() - t0, 1)
            # the first problem's order is unique within a stage, unlike a counter that restarts on rerun
            shard = f"shards/{stage}__{self.run_id}_{int(part['order'].iloc[0]):06d}.jsonl"
            rows = self.make_rows(part, outputs, stage, shard, secs)
            write_jsonl(self.out / shard, rows)
            self.rows += rows
            spent += secs
            self._push(shard)
            log.info(
                "[%s] %d problems in %.0fs | accepted %d, truncated %d, mean %.0f tokens",
                stage,
                len(rows),
                secs,
                sum(r["accepted"] for r in rows),
                sum(r["truncated"] for r in rows),
                np.mean([r["n_tokens"] for r in rows]),
            )
        return spent

    def run(self) -> dict[str, Any]:
        """Run stages A, A2 and B, then write the final files."""
        t_load = time.time()
        _ = self.llm
        seconds = {"load": time.time() - t_load}
        seconds["sft"] = self.run_stage(
            "sft", self.sft_pool, lambda t: t[t.stratum.isin(open_strata(self.rows, self.quota))]
        )
        seconds["sft_reserve"] = self.run_stage(
            "sft_reserve",
            self.reserve_pool,
            lambda t: t[t.stratum.isin(exhausted_open_strata(self.rows, self.quota, self.sft_pool))],
        )
        seconds["kd"] = self.run_stage("kd", self.kd_pool)
        atomic_write_json(self.out / "logs" / f"session_{self.run_id}.json", {"seconds": seconds})
        return self.finalize()

    def finalize(self) -> dict[str, Any]:
        """Select the SFT set, check invariants and write the training files."""
        df = pd.DataFrame(self.rows)
        if df.duplicated(["problem_id", "stage", "mode", "attempt"]).any():
            raise ValueError("duplicate (problem, stage, mode, attempt) rows")
        cand_n = self.sft_pool.stratum.value_counts().to_dict()
        res_n = self.reserve_pool.stratum.value_counts().to_dict()
        sel, rep = select_sft(df, self.quota), fill_report(df, self.quota, cand_n, res_n)
        unfinished = rep[(rep.shortfall > 0) & ((rep.cand_left > 0) | (rep.reserve_left > 0))]
        if not unfinished.empty:
            raise RuntimeError(f"{len(unfinished)} strata below quota with untried problems: rerun generation")
        kd_all = df[df.stage == "kd"].sort_values("order")
        if len(kd_all) != len(self.kd_pool) or (kd_all.problem_id.values != self.kd_pool.problem_id.values).any():
            raise RuntimeError("KD stage incomplete or out of order: rerun generation")
        if set(sel.problem_id) & set(kd_all.problem_id):
            raise ValueError("SFT and KD problems overlap")
        outputs = {"sft_nonthinking": sel, "kd_nonthinking": kd_all, "kd_complete": kd_all[~kd_all.truncated]}
        for name, d in outputs.items():
            d.to_json(self.out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        df.sort_values(["stage", "mode", "order"]).to_json(
            self.out / "raw_attempts.jsonl", orient="records", lines=True, force_ascii=False
        )
        rep.to_csv(self.out / "sft_fill_report.csv", index=False)
        summary = {
            "sft_attempts": int(df.stage.isin(SFT_STAGES).sum()),
            "sft_selected": len(sel),
            "sft_from_reserve": int(sel.from_reserve.sum()),
            "kd_complete": int((~kd_all.truncated).sum()),
            "kd_correct_and_complete": int((kd_all.accepted).sum()),
            "strata_with_shortfall": int((rep.shortfall > 0).sum()),
        }
        atomic_write_json(self.out / "compute_summary.json", summary)
        return summary


def run_teacher_generation(cfg: TeacherGenConfig) -> dict[str, Any]:
    return TeacherGenerator(cfg).run()
