"""Command-line entry point: ``mpt <command> --config configs/<file>.yaml [--set key=value ...]``.

Commands follow the pipeline order::

    mpt prepare-data      --config configs/data.yaml
    mpt generate-teacher  --config configs/teacher_generation.yaml
    mpt build-pools       --traces runs/teacher_traces --data-dir data --model runs/s1_teacher/final
    mpt train-sft         --config configs/s1_sft_teacher.yaml
    mpt distill           --config configs/s2_kd_offpolicy.yaml [--stage merge]
    mpt train-dapo        --config configs/rl_dapo_g4.yaml
    mpt train-sdpo        --config configs/s5c_sdpo_frozen.yaml
    mpt merge             --model-dir ... --adapter ... --out ... --pool ...
    mpt evaluate          --config configs/eval_math500.yaml --model kd_onpolicy
    mpt grade             --config configs/eval_math500.yaml
    mpt report            # figures and SDPO tables from results/ (CPU only)
    mpt verify-grader
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from math_post_training import __version__
from math_post_training.config import load_config


def _add_config(p: argparse.ArgumentParser, required: bool = True) -> None:
    p.add_argument("--config", required=required, help="YAML config file")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value (repeatable)",
    )


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=1, default=str))


def cmd_prepare_data(a: argparse.Namespace) -> None:
    from math_post_training.data.pipeline import DataConfig, prepare_dataset

    manifest = prepare_dataset(load_config(DataConfig, a.config, a.overrides))
    _print({"files": list(manifest["files"])})


def cmd_generate_teacher(a: argparse.Namespace) -> None:
    from math_post_training.teacher.generation import TeacherGenConfig, run_teacher_generation

    _print(run_teacher_generation(load_config(TeacherGenConfig, a.config, a.overrides)))


def cmd_build_pools(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from math_post_training.data import pools
    from math_post_training.utils.io import jsonl_hash, read_jsonl, write_jsonl

    tok = AutoTokenizer.from_pretrained(a.model)
    render = pools.chat_renderer(tok)
    kd = read_jsonl(Path(a.traces) / "kd_complete.jsonl")
    cand = {str(r["problem_id"]): r for r in read_jsonl(Path(a.data_dir) / "kd_candidates.jsonl")}
    built = {
        "kd": pools.build_kd_pool(kd, render),
        "opsd": pools.build_opsd_pool(kd, cand, render),
        "rl": pools.build_rl_pool(kd, render),
        "sdpo": pools.build_sdpo_pool(kd),
    }
    out = Path(a.out)
    report = {}
    for name, rows in built.items():
        write_jsonl(out / f"{name}_pool.jsonl", rows)
        h = jsonl_hash(rows)
        report[name] = {"rows": len(rows), "hash": h, "matches_reported_run": h == pools.POOL_HASHES[name]}
    _print(report)


def cmd_train_sft(a: argparse.Namespace) -> None:
    from math_post_training.training.sft import SFTConfig, train_sft

    _print({k: v for k, v in train_sft(load_config(SFTConfig, a.config, a.overrides)).items() if k != "config"})


def cmd_distill(a: argparse.Namespace) -> None:
    from math_post_training.training.distill import DistillationTrainer, DistillConfig

    trainer = DistillationTrainer(load_config(DistillConfig, a.config, a.overrides))
    result = trainer.merge() if a.stage == "merge" else trainer.train()
    _print({k: v for k, v in result.items() if k not in ("config", "log_history")})


def cmd_train_dapo(a: argparse.Namespace) -> None:
    from math_post_training.training.dapo import DAPOConfig, train_dapo

    _print(train_dapo(load_config(DAPOConfig, a.config, a.overrides)))


def cmd_train_sdpo(a: argparse.Namespace) -> None:
    from math_post_training.training.sdpo import SDPOConfig, train_sdpo

    _print(train_sdpo(load_config(SDPOConfig, a.config, a.overrides)))


def cmd_merge(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from math_post_training.training.common import merge_adapter
    from math_post_training.utils.io import read_jsonl

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    prompt = read_jsonl(a.pool)[0]["prompt"]
    if isinstance(prompt, list):  # conversational (SDPO) pool
        ids = tok.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False
        )["input_ids"]
    else:
        ids = tok(prompt).input_ids
    _print(merge_adapter(a.model_dir, a.adapter, a.out, ids, tok))


def cmd_evaluate(a: argparse.Namespace) -> None:
    from math_post_training.evaluation.generate import EvalConfig, generate

    cfg = load_config(EvalConfig, a.config, a.overrides)
    for name in a.model or list(cfg.models):
        print(generate(cfg, name))


def cmd_grade(a: argparse.Namespace) -> None:
    import pandas as pd

    from math_post_training.evaluation import metrics
    from math_post_training.evaluation.generate import EvalConfig
    from math_post_training.utils.io import read_jsonl

    cfg = load_config(EvalConfig, a.config, a.overrides)
    out = Path(cfg.output_dir)
    problems = pd.DataFrame(read_jsonl(cfg.problems))
    problems["uid"] = "math500:" + problems.problem_id.astype(str)
    problems["answer"] = problems.answer.astype(str)
    graded = []
    for name in cfg.models:
        greedy = {r["uid"]: r for r in read_jsonl(out / f"{name}_raw.jsonl")}
        samples = {r["uid"]: r for r in read_jsonl(out / f"{name}_samples.jsonl")}
        graded.append(metrics.grade_model(name, problems, greedy, samples, cfg.sampling.get("n", 4)))
    res = pd.concat(graded, ignore_index=True)
    res.to_json(out / "graded.jsonl", orient="records", lines=True, force_ascii=False)
    table = metrics.accuracy_table(res, order=list(cfg.models))
    table.to_csv(out / "accuracy_math500.csv")
    metrics.outcome_table(res).to_csv(out / "greedy_outcome.csv")
    metrics.breakdown(res, "level").to_csv(out / "greedy_by_level.csv")
    metrics.breakdown(res, "subject").to_csv(out / "greedy_by_subject.csv")
    print(table.to_string())


def cmd_report(a: argparse.Namespace) -> None:
    from math_post_training.evaluation.report import build_report

    _print(build_report(a.results, a.assets))


def cmd_verify_grader(a: argparse.Namespace) -> None:
    from math_post_training.constants import GRADER_SHA
    from math_post_training.grading import grader_source_hash

    h = grader_source_hash()
    print(f"grader hash {h} | expected {GRADER_SHA} | {'OK' if h == GRADER_SHA else 'MISMATCH'}")
    if h != GRADER_SHA:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mpt", description="Math reasoning post-training: distillation vs RL for small LMs."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func, help_: str, config: bool = True) -> argparse.ArgumentParser:  # type: ignore[no-untyped-def]
        p = sub.add_parser(name, help=help_)
        if config:
            _add_config(p)
        p.set_defaults(func=func)
        return p

    add("prepare-data", cmd_prepare_data, "build the leakage-free MATH partitions")
    add("generate-teacher", cmd_generate_teacher, "generate teacher traces with vLLM (resumable)")
    p = add("build-pools", cmd_build_pools, "build the KD / OPSD / RL / SDPO training pools", config=False)
    p.add_argument("--traces", required=True, help="folder with kd_complete.jsonl")
    p.add_argument("--data-dir", required=True, help="folder with kd_candidates.jsonl")
    p.add_argument("--model", required=True, help="S1-Teacher checkpoint (for the chat template)")
    p.add_argument("--out", default="runs/pools")
    add("train-sft", cmd_train_sft, "cold-start LoRA SFT (S1)")
    p = add("distill", cmd_distill, "off/on-policy KD, OPSD or continued SFT")
    p.add_argument("--stage", choices=["train", "merge"], default="train")
    add("train-dapo", cmd_train_dapo, "DAPO-style GRPO (optionally with dynamic sampling)")
    add("train-sdpo", cmd_train_sdpo, "self-distillation policy optimisation")
    p = add("merge", cmd_merge, "merge a LoRA adapter (DAPO/SDPO) and verify it", config=False)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pool", required=True, help="training pool (its first prompt is the merge probe)")
    p = add("evaluate", cmd_evaluate, "generate MATH-500 answers with vLLM")
    p.add_argument("--model", action="append", help="model key from the config (repeatable; default: all)")
    add("grade", cmd_grade, "grade generated answers and write the result tables")
    p = add("report", cmd_report, "rebuild README figures and SDPO tables from results/", config=False)
    p.add_argument("--results", default="results")
    p.add_argument("--assets", default="assets")
    add("verify-grader", cmd_verify_grader, "check the frozen grader hash", config=False)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
