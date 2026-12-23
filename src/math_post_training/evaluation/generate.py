"""MATH-500 generation with vLLM: one greedy and ``n`` sampled answers per problem (no grading here).

Run one model per process (``mpt evaluate --model <name>``) so GPU memory is fully released
between models. Outputs ``<out>/<name>_raw.jsonl``, ``<name>_samples.jsonl`` and, written last,
``<name>.meta.json`` with timings and the exact config; a rerun with an identical config is skipped.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from math_post_training.constants import PROMPT_TEMPLATE, SEED, STOP_IDS
from math_post_training.utils.io import atomic_write_json, read_json, read_jsonl, write_jsonl
from math_post_training.utils.runtime import ConfigMismatchError

log = logging.getLogger(__name__)


@dataclass
class ModelSpec:
    model: str
    revision: str | None = None
    dtype: str = "bfloat16"
    label: str = ""
    train_gpu_hours: float | None = None  # stage cost, for the compute table
    cumulative_gpu_hours: float | None = None  # from the base student, incl. teacher traces and S1


@dataclass
class EvalConfig:
    problems: str = "data/math500.jsonl"
    output_dir: str = "runs/eval"
    models: dict[str, ModelSpec] = field(default_factory=dict)
    max_tokens: int = 4096
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.90
    greedy: dict[str, Any] = field(default_factory=lambda: {"temperature": 0.0})
    sampling: dict[str, Any] = field(default_factory=lambda: {"n": 4, "temperature": 0.6, "top_p": 0.95, "top_k": 20})
    seed: int = SEED

    def __post_init__(self) -> None:
        self.models = {k: v if isinstance(v, ModelSpec) else ModelSpec(**v) for k, v in self.models.items()}


def run_config(cfg: EvalConfig, name: str) -> dict[str, Any]:
    """Everything that determines the generated text of one model."""
    return {
        **asdict(cfg.models[name]),
        "prompt": PROMPT_TEMPLATE,
        "enable_thinking": False,
        "max_tokens": cfg.max_tokens,
        "stop_token_ids": list(STOP_IDS),
        "skip_special_tokens": False,
        "generation_config": "vllm",
        "greedy": cfg.greedy,
        "sampling": cfg.sampling,
        "max_model_len": cfg.max_model_len,
        "seed": cfg.seed,
    }


def generate(cfg: EvalConfig, name: str) -> Path:
    """Generate answers of model ``name``; returns the meta-file path."""
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / f"{name}.meta.json"
    run_cfg = run_config(cfg, name)
    compare = {k: v for k, v in run_cfg.items() if k not in ("label", "train_gpu_hours", "cumulative_gpu_hours")}
    if meta_path.exists():
        saved = {k: v for k, v in read_json(meta_path)["config"].items() if k in compare}
        if saved != compare:
            raise ConfigMismatchError(f"{meta_path} was generated with different settings")
        log.info("%s already generated, skipping", name)
        return meta_path

    import torch
    from vllm import LLM, SamplingParams

    rows = read_jsonl(cfg.problems)
    spec = cfg.models[name]
    t0 = time.time()
    llm = LLM(
        model=spec.model,
        revision=spec.revision,
        tokenizer_revision=spec.revision,
        dtype=spec.dtype,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        seed=cfg.seed,
        generation_config="vllm",
    )
    load_s = time.time() - t0
    messages = [[{"role": "user", "content": PROMPT_TEMPLATE.replace("{problem}", r["problem"])}] for r in rows]
    stop = {"max_tokens": cfg.max_tokens, "stop_token_ids": list(STOP_IDS), "skip_special_tokens": False}

    def run(params: dict[str, Any]) -> tuple[list[Any], float]:
        t = time.time()
        outs = llm.chat(
            messages, SamplingParams(**params, **stop), chat_template_kwargs={"enable_thinking": False}, use_tqdm=True
        )
        return outs, time.time() - t

    def pack(c: Any) -> dict[str, Any]:
        return {"completion": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason}

    greedy, g_s = run(cfg.greedy)
    sampled, s_s = run(cfg.sampling)
    uid = lambda r: r.get("uid") or f"math500:{r['problem_id']}"  # noqa: E731
    write_jsonl(
        out / f"{name}_raw.jsonl", ({"uid": uid(r), **pack(o.outputs[0])} for r, o in zip(rows, greedy, strict=True))
    )
    write_jsonl(
        out / f"{name}_samples.jsonl",
        ({"uid": uid(r), "samples": [pack(c) for c in o.outputs]} for r, o in zip(rows, sampled, strict=True)),
    )
    n_tok = lambda outs: sum(len(c.token_ids) for o in outs for c in o.outputs)  # noqa: E731
    atomic_write_json(
        meta_path,
        {
            "config": run_cfg,
            "gpu": torch.cuda.get_device_name(0),
            "load_seconds": round(load_s, 1),
            "greedy_seconds": round(g_s, 1),
            "sampled_seconds": round(s_s, 1),
            "greedy_tokens": n_tok(greedy),
            "sampled_tokens": n_tok(sampled),
        },
    )
    return meta_path
