"""Self-Distillation Policy Optimisation (SDPO) with TRL's experimental trainer (notebooks 08, 08b, 08c).

For each rollout group, samples whose group contains *another* correct answer are re-scored by a
teacher that sees the problem plus that successful answer as a demonstration; the student is
pulled towards the teacher's top-100 token distribution (JSD, alpha = 0.5, importance-ratio clip 2).

Three teacher variants were run:

* ``s5``  - EMA of the student, rate 0.05 (collapsed at step ~114);
* ``s5b`` - EMA, rate 0.01 (collapsed at step ~348);
* ``s5c`` - frozen S1-Teacher (adapter disabled), completed 1,660 steps.

Two fixes to TRL are applied: rollout log-probs are scored in micro-batches (one pass over
16 x 4,096 x 151,936 logits needs ~18.5 GiB), and the EMA teacher is restored on resume.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID, SEED
from math_post_training.training.common import lora_config
from math_post_training.utils.io import append_jsonl, atomic_write_json, read_jsonl
from math_post_training.utils.runtime import ProcessTimer, assert_same_config

log = logging.getLogger(__name__)

REPROMPT_TEMPLATE = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
SOLUTION_TEMPLATE = "\nCorrect solution:\n\n{successful_previous_attempt}"


@dataclass
class SDPOConfig:
    model_dir: str = "runs/s1_teacher/final"
    pool: str = "runs/pools/sdpo_pool.jsonl"  # conversational prompts: [{"role": "user", "content": ...}]
    output_dir: str = "runs/sdpo_frozen"
    teacher_kind: str = "base"  # "base" (frozen S1-Teacher) or "ema"
    ema_rate: float = 0.05
    sync_steps: int = 1
    lora_r: int = 32
    lora_alpha: int = 64
    lr: float = 1e-5
    micro_batch: int = 2
    accum: int = 8
    num_generations: int = 4
    num_iterations: int = 2
    temperature: float = 1.0
    max_completion: int = 4096
    epochs: int = 1
    max_steps: int = -1
    save_steps: int = 20
    seed: int = SEED
    vllm_mem: float = 0.30
    vllm_max_len: int = 5888
    topk: int = 100
    alpha: float = 0.5
    is_clip: float = 2.0
    max_reprompt: int = 10240
    dead_run_batches: int = 0  # stop after this many rollout batches without a correct answer (0 = off)
    stop_after: int = 0

    def __post_init__(self) -> None:
        if self.teacher_kind not in ("base", "ema"):
            raise ValueError("teacher_kind must be 'base' or 'ema'")


def sdpo_config_kwargs(cfg: SDPOConfig, output_dir: str) -> dict[str, Any]:
    """Arguments of ``trl.experimental.sdpo.SDPOConfig`` (pure, unit-tested)."""
    teacher = {"teacher_model_kind": cfg.teacher_kind}
    if cfg.teacher_kind == "ema":
        teacher |= {"teacher_update_rate": cfg.ema_rate, "teacher_sync_steps": cfg.sync_steps}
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
        "max_prompt_length": None,
        "max_completion_length": cfg.max_completion,
        "chat_template_kwargs": {"enable_thinking": False},
        "generation_kwargs": {"stop_token_ids": [IM_END_ID, ENDOFTEXT_ID]},
        "model_init_kwargs": {"dtype": "bfloat16"},
        "mask_truncated_completions": False,
        "distillation_weight": 1.0,
        "distillation_mode": "topk_logits",
        "distillation_alpha": cfg.alpha,
        "distillation_topk": cfg.topk,
        "distillation_add_tail": True,
        "distillation_is_clip": cfg.is_clip,
        **teacher,
        "use_successful_as_teacher": True,
        "success_reward_threshold": 1.0,
        "dont_reprompt_on_self_success": True,
        "include_environment_feedback": False,
        "remove_thinking_from_demonstration": True,
        "max_reprompt_len": cfg.max_reprompt,
        "reprompt_template": REPROMPT_TEMPLATE,
        "solution_template": SOLUTION_TEMPLATE,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "vllm_gpu_memory_utilization": cfg.vllm_mem,
        "vllm_max_model_length": cfg.vllm_max_len,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": None,
        "remove_unused_columns": False,
        "report_to": "none",
    }


def patch_microbatched_rollout_logps(trainer: Any, micro_batch: int) -> None:
    """Score old log-probs in micro-batches instead of one forward pass over the whole rollout batch."""
    import torch
    from trl.trainer.utils import selective_log_softmax

    args = trainer.args

    def rollout_logps(prompt_ids: Any, prompt_mask: Any, completion_ids: Any, completion_mask: Any) -> Any:
        if args.gradient_accumulation_steps % (args.steps_per_generation * trainer.num_iterations) == 0:
            return None  # on-policy step: TRL uses the current log-probs
        out = []
        with torch.no_grad():
            for i in range(0, len(completion_ids), micro_batch):
                ids = torch.cat([prompt_ids[i : i + micro_batch], completion_ids[i : i + micro_batch]], dim=1)
                mask = torch.cat([prompt_mask[i : i + micro_batch], completion_mask[i : i + micro_batch]], dim=1)
                logits = trainer._forward_logits(trainer.model, ids, mask, completion_ids.size(1))
                out.append(selective_log_softmax(logits, completion_ids[i : i + micro_batch]))
        return torch.cat(out)

    trainer._compute_rollout_logps = rollout_logps


def train_sdpo(cfg: SDPOConfig) -> dict[str, Any]:
    """Run SDPO training (resumable)."""
    from datasets import Dataset
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl.experimental.sdpo import SDPOConfig as TRLSDPOConfig
    from trl.experimental.sdpo import SDPOTrainer

    from math_post_training.rewards import make_correctness_reward
    from math_post_training.training.callbacks import FiniteMetrics, StopAfter

    out = Path(cfg.output_dir)
    ckpt = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    assert_same_config(out / "config.json", {k: v for k, v in asdict(cfg).items() if k != "stop_after"})
    timer = ProcessTimer(out / "processes.json")
    rows = read_jsonl(cfg.pool)
    set_seed(cfg.seed)
    last = get_last_checkpoint(str(ckpt)) if ckpt.is_dir() else None
    if last and os.path.isdir(f"{last}/teacher"):
        # The Trainer would load the teacher sub-folder as a second adapter and skip the student: move it aside.
        os.replace(f"{last}/teacher/adapter_model.safetensors", f"{last}/teacher_ema.safetensors")
        shutil.rmtree(f"{last}/teacher")

    with timer.track("train"):
        tok = AutoTokenizer.from_pretrained(cfg.model_dir)
        correctness, _ = make_correctness_reward(
            cfg.max_completion, cfg.max_completion, cfg.num_generations, tok, str(out / "reward_log.jsonl")
        )
        last_ok: dict[str, Any] = {"ok": []}

        def reward(prompts: Any, completions: Any, completion_ids: Any, gold: Any, **kw: Any) -> list[float]:
            # SDPO prompts are conversations; group integrity is checked on problem ids instead
            r = correctness(kw["problem_id"], completions, completion_ids, gold, **kw)
            last_ok["ok"] = [x > 0 for x in r]
            return r

        reward.__name__ = "correctness"

        class TeacherLog(TrainerCallback):
            """Logs teacher prompt length and reprompted samples; stops if TRL would cut a teacher prompt."""

            def on_self_distillation_batch_prepared(
                self,
                args,
                state,
                control,
                completion_ids=None,
                teacher_input_ids=None,
                self_distillation_mask=None,
                **kw,
            ):  # type: ignore[no-untyped-def]
                n = teacher_input_ids.size(1) - completion_ids.size(1)
                if n >= cfg.max_reprompt:
                    raise RuntimeError(f"teacher prompt of {n} tokens would be truncated by max_reprompt_len")
                append_jsonl(
                    out / "teacher_log.jsonl",
                    {
                        "step": state.global_step,
                        "teacher_prompt_tokens": n,
                        "reprompted": int(self_distillation_mask.sum()),
                        "samples": len(self_distillation_mask),
                    },
                )

        class DeadRun(TrainerCallback):
            """Stop once no rollout batch has had a correct answer for ``dead_run_batches`` batches (no signal is left)."""

            def __init__(self) -> None:
                self.dead, self.stop = 0, False

            def on_self_distillation_batch_prepared(self, *a: Any, **kw: Any) -> None:
                self.dead = 0 if any(last_ok["ok"]) else self.dead + 1
                self.stop = self.dead >= cfg.dead_run_batches

            def on_step_end(self, args, state, control, **kw):  # type: ignore[no-untyped-def]
                if self.stop and state.global_step % cfg.num_iterations == 0:
                    atomic_write_json(
                        out / "guard_stop.json",
                        {"step": state.global_step, "batches_without_correct_answer": self.dead},
                    )
                    control.should_save = control.should_training_stop = True
                return control

        callbacks = [StopAfter(cfg.stop_after), FiniteMetrics(), TeacherLog()] + (
            [DeadRun()] if cfg.dead_run_batches else []
        )
        trainer = SDPOTrainer(
            model=cfg.model_dir,
            reward_funcs=[reward],
            args=TRLSDPOConfig(**sdpo_config_kwargs(cfg, str(ckpt))),
            train_dataset=Dataset.from_list(rows),
            peft_config=lora_config(cfg.lora_r, cfg.lora_alpha),
            callbacks=callbacks,
        )
        patch_microbatched_rollout_logps(trainer, cfg.micro_batch)

        if cfg.teacher_kind == "ema":
            from trl.experimental.sdpo.teacher_sync import PEFTAdapterEMACallback

            ema = next(c for c in trainer.callback_handler.callbacks if isinstance(c, PEFTAdapterEMACallback))

            class EMAState(TrainerCallback):
                """TRL does not restore the EMA teacher on resume: load the copy saved with the checkpoint."""

                def on_train_begin(self, args, state, control, **kw):  # type: ignore[no-untyped-def]
                    if not last:
                        return
                    saved = load_file(f"{last}/teacher_ema.safetensors")
                    if set(saved) != set(ema.shadow_weights):
                        raise ValueError("saved teacher adapter does not match the model")
                    for k, v in saved.items():
                        ema.shadow_weights[k] = v.to(ema.shadow_weights[k])
                    model = trainer.accelerator.unwrap_model(trainer.model)
                    keep = model.active_adapter
                    model.set_adapter("teacher")
                    set_peft_model_state_dict(model, ema.shadow_weights, adapter_name="teacher")
                    model.set_adapter(keep)

            trainer.add_callback(EMAState())  # after TRL's callback, which creates the teacher adapter

        trainer.train(resume_from_checkpoint=last)
        history = trainer.state.log_history
        atomic_write_json(out / "log_history.json", history)
        done = trainer.state.global_step >= trainer.state.max_steps
        if done:
            trainer.save_model(str(out / "final" / "adapter"))

    summary = {
        "config": asdict(cfg),
        "steps": trainer.state.global_step,
        "completed": done,
        "gpu_hours": round(timer.hours(), 3),
    }
    if done:
        atomic_write_json(out / "final" / "train_summary.json", summary)
    return summary
