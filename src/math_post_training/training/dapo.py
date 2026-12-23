"""DAPO-style GRPO with TRL and colocated vLLM (notebooks 04 and 04c).

* binary correctness reward plus a soft overlong penalty (:mod:`math_post_training.rewards`);
* clip-higher (eps 0.2 / 0.28), token-level ``dapo`` loss, no KL term (beta = 0);
* group-normalised advantages; truncated completions are *not* masked (they are penalised);
* optional bounded dynamic sampling (:mod:`math_post_training.dynamic_sampling`).
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID, SEED
from math_post_training.training.common import lora_config
from math_post_training.utils.io import append_jsonl, atomic_write_json, read_jsonl
from math_post_training.utils.runtime import ProcessTimer, assert_same_config

log = logging.getLogger(__name__)


@dataclass
class DAPOConfig:
    model_dir: str = "runs/s1_teacher/final"
    pool: str = "runs/pools/rl_pool.jsonl"  # problem_id, prompt (rendered), gold, level
    output_dir: str = "runs/dapo"
    lora_r: int = 32
    lora_alpha: int = 64
    lr: float = 1e-5
    micro_batch: int = 2
    accum: int = 8
    num_generations: int = 4
    num_iterations: int = 2
    temperature: float = 1.0
    max_completion: int = 4096
    buffer: int = 768
    eps_low: float = 0.2
    eps_high: float = 0.28
    epochs: int = 1
    max_steps: int = -1
    save_steps: int = 20
    seed: int = SEED
    vllm_mem: float = 0.30
    vllm_max_len: int = 5120  # raised automatically to fit the longest prompt + max_completion
    # dynamic sampling (04c); disabled when dyn_max_extra == 0
    dyn_extra_prompts: int = 4
    dyn_max_extra: int = 0
    dyn_min_rounds: int = 1
    report_to: str = "none"
    stop_after: int = 0

    @property
    def batch(self) -> int:
        return self.micro_batch * self.accum

    def __post_init__(self) -> None:
        if self.batch % self.num_generations:
            raise ValueError("micro_batch * accum must be a multiple of num_generations")


def epoch_steps(pool_size: int, cfg: DAPOConfig) -> int:
    """Optimizer steps of one pass: (prompts / prompts-per-batch) rollout batches x num_iterations."""
    return (pool_size // (cfg.batch // cfg.num_generations)) * cfg.num_iterations


def vllm_context(max_prompt_tokens: int, cfg: DAPOConfig) -> int:
    """vLLM context large enough for the longest prompt plus a full completion (multiple of 256)."""
    return max(cfg.vllm_max_len, math.ceil((max_prompt_tokens + cfg.max_completion) / 256) * 256)


def grpo_config_kwargs(cfg: DAPOConfig, output_dir: str, vllm_max_len: int) -> dict[str, Any]:
    """Arguments of ``trl.GRPOConfig`` for the DAPO recipe (pure, unit-tested)."""
    return {
        "output_dir": output_dir,
        "max_steps": cfg.max_steps,
        "num_train_epochs": cfg.epochs,
        "learning_rate": cfg.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "bf16": True,
        "gradient_checkpointing": True,
        "seed": cfg.seed,
        "per_device_train_batch_size": cfg.micro_batch,
        "gradient_accumulation_steps": cfg.accum,
        "num_generations": cfg.num_generations,
        "num_iterations": cfg.num_iterations,
        "temperature": cfg.temperature,
        "top_p": 1.0,
        "top_k": 0,
        "max_completion_length": cfg.max_completion,
        "beta": 0.0,
        "epsilon": cfg.eps_low,
        "epsilon_high": cfg.eps_high,
        "loss_type": "dapo",
        "scale_rewards": "group",
        "mask_truncated_completions": False,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": cfg.vllm_mem,
        "vllm_max_model_length": vllm_max_len,
        "generation_kwargs": {"stop_token_ids": [IM_END_ID, ENDOFTEXT_ID]},
        "model_init_kwargs": {"dtype": "bfloat16"},
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": 2,
        "remove_unused_columns": False,
        "report_to": cfg.report_to,
    }


def draw_extra_prompts(
    rows: list[dict[str, Any]], seen: set[str], seed: int, step: int, round_: int, n: int, group: int
) -> list[dict[str, Any]]:
    """Unseen prompts for an extra dynamic-sampling round; seeded by (seed, step, round) so restarts reproduce it."""
    rng = random.Random(f"{seed}-{step}-{round_}")
    free = [r for r in rows if r["problem_id"] not in seen]
    new = rng.sample(free, min(n, len(free)))
    seen.update(r["problem_id"] for r in new)
    return [dict(r) for r in new for _ in range(group)]


def train_dapo(cfg: DAPOConfig) -> dict[str, Any]:
    """Run DAPO training; resumes from the last Trainer checkpoint in ``output_dir``."""
    from datasets import Dataset
    from transformers import AutoTokenizer, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    from math_post_training.dynamic_sampling import dynamic_collect, track
    from math_post_training.rewards import make_correctness_reward
    from math_post_training.training.callbacks import EpochLength, FiniteMetrics, StopAfter

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert_same_config(
        out / "config.json", {k: v for k, v in asdict(cfg).items() if k not in ("stop_after", "report_to")}
    )
    timer = ProcessTimer(out / "processes.json")
    rows = read_jsonl(cfg.pool)
    set_seed(cfg.seed)  # before the adapter is created: every run starts from the same LoRA weights

    with timer.track("train"):
        tok = AutoTokenizer.from_pretrained(cfg.model_dir)
        max_prompt = max(len(tok(r["prompt"]).input_ids) for r in rows)
        correctness, overlong = make_correctness_reward(
            cfg.max_completion, cfg.buffer, cfg.num_generations, tok, str(out / "reward_log.jsonl")
        )
        tracked = track(correctness)
        args = GRPOConfig(**grpo_config_kwargs(cfg, str(out / "checkpoints"), vllm_context(max_prompt, cfg)))
        dynamic = cfg.dyn_max_extra > 0

        class DynamicGRPOTrainer(GRPOTrainer):
            """Replaces constant-correctness groups by groups of new prompts before the update."""

            def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> Any:
                if not (dynamic and self.model.training):
                    return super()._generate_and_score_completions(inputs)
                if self.accelerator.num_processes != 1:
                    raise RuntimeError("dynamic sampling is implemented for a single process")
                seen = {x["problem_id"] for x in inputs}
                batch, st = dynamic_collect(
                    lambda x: GRPOTrainer._generate_and_score_completions(self, x),
                    lambda: tracked.last,
                    inputs,
                    lambda i: draw_extra_prompts(
                        rows, seen, cfg.seed, self.state.global_step, i, cfg.dyn_extra_prompts, cfg.num_generations
                    ),
                    cfg.num_generations,
                    cfg.dyn_max_extra,
                    self.processing_class.pad_token_id,
                    cfg.dyn_min_rounds,
                )
                append_jsonl(out / "dyn_log.jsonl", {**st, "step": self.state.global_step})
                if st["mixed"] == 0:
                    log.warning(
                        "step %d: no mixed group after %d rounds; zero-advantage batch",
                        self.state.global_step,
                        st["rounds"],
                    )
                for k in ("rounds", "mixed", "filled", "surplus"):
                    self._metrics["train"][f"dynamic_sampling/{k}"].append(st[k])
                return batch

        trainer = DynamicGRPOTrainer(
            model=cfg.model_dir,
            reward_funcs=[tracked, overlong],
            args=args,
            train_dataset=Dataset.from_list(rows),
            peft_config=lora_config(cfg.lora_r, cfg.lora_alpha),
            callbacks=[
                StopAfter(cfg.stop_after),
                FiniteMetrics(),
                EpochLength(epoch_steps(len(rows), cfg), enforce=cfg.max_steps < 0),
            ],
        )
        ckpt = out / "checkpoints"
        trainer.train(resume_from_checkpoint=get_last_checkpoint(str(ckpt)) if ckpt.is_dir() else None)
        history = trainer.state.log_history
        atomic_write_json(out / "log_history.json", history)
        done = trainer.state.global_step >= trainer.state.max_steps
        if done:
            trainer.save_model(str(out / "final" / "adapter"))

    rewards = [h["reward"] for h in history if "reward" in h]
    summary = {
        "config": asdict(cfg),
        "steps": trainer.state.global_step,
        "first_reward": rewards[0] if rewards else None,
        "final_reward": rewards[-1] if rewards else None,
        "gpu_hours": round(timer.hours(), 3),
    }
    if done:
        atomic_write_json(out / "final" / "train_summary.json", summary)
    return summary
