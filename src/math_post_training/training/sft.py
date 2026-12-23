"""Cold-start SFT (S1, notebook 03): LoRA on Qwen3-1.7B-Base with completion-only loss.

Two matched runs use the *same* 1,000 problems and the same initial adapter:

* ``teacher`` - verified, complete Qwen3-8B answers (final stop token -> ``<|endoftext|>``);
* ``human``   - the human-written MATH solutions of the same problems (control).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID, NON_THINKING_SUFFIX, SEED, STUDENT, format_prompt
from math_post_training.data.pools import eos_aligned_teacher_ids
from math_post_training.grading import check_answer
from math_post_training.training.common import MERGE_TOLERANCE, lora_config
from math_post_training.utils.io import atomic_write_json, read_jsonl, write_jsonl
from math_post_training.utils.runtime import ProcessTimer, assert_same_config

log = logging.getLogger(__name__)
IGNORE_INDEX = -100


@dataclass
class SFTConfig:
    source: str = "teacher"  # "teacher" or "human"
    sft_traces: str = "runs/teacher_traces/sft_nonthinking.jsonl"
    data_dir: str = "data"  # for the human solutions (sft_candidates + reserve)
    output_dir: str = "runs/s1_teacher"
    student: str = STUDENT.repo
    student_revision: str = STUDENT.revision
    lora_r: int = 32
    lora_alpha: int = 64
    lr: float = 1e-4
    epochs: int = 2
    micro_batch: int = 2
    accum: int = 8
    max_len: int = 4096
    warmup_ratio: float = 0.05
    save_steps: int = 25
    seed: int = SEED
    max_human_mismatch: float = 0.01  # share of human solutions the grader may reject


def encode_example(prompt_ids: Sequence[int], answer_ids: Sequence[int]) -> dict[str, list[int]]:
    """Concatenate prompt and answer; only answer tokens carry labels."""
    p, a = list(prompt_ids), list(answer_ids)
    return {"input_ids": p + a, "labels": [IGNORE_INDEX] * len(p) + a, "attention_mask": [1] * (len(p) + len(a))}


def build_sft_examples(
    sft_rows: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Mapping[str, Any]],
    source: str,
    render: Callable[[str], str],
    encode: Callable[[str], list[int]],
    max_len: int,
    max_human_mismatch: float = 0.01,
) -> list[dict[str, list[int]]]:
    """Tokenised SFT examples for ``source`` ("teacher" or "human") over the same problems."""
    if source not in ("teacher", "human"):
        raise ValueError(f"unknown SFT source {source!r}")
    bad = []
    examples = []
    for r in sft_rows:
        c = candidates[str(r["problem_id"])]
        if r["prompt"] != format_prompt(c["problem"]) or str(r["gold"]) != str(c["answer"]):
            raise ValueError(f"problem {r['problem_id']}: SFT record does not match the frozen dataset")
        text = render(r["prompt"])
        if not text.endswith(NON_THINKING_SUFFIX):
            raise ValueError("rendered prompt must end with the empty think block")
        if source == "teacher":
            answer = eos_aligned_teacher_ids(r["token_ids"])
        else:
            if not check_answer(c["answer"], c["solution"])[0]:
                bad.append(r["problem_id"])
            answer = [*encode(c["solution"]), ENDOFTEXT_ID]
        ex = encode_example(encode(text), answer)
        if len(ex["input_ids"]) > max_len:
            raise ValueError(f"problem {r['problem_id']}: {len(ex['input_ids'])} tokens > max_len={max_len}")
        examples.append(ex)
    if len(bad) > max_human_mismatch * len(sft_rows):
        raise ValueError(f"{len(bad)} human solutions disagree with their reference answer")
    return examples


def adapter_hash(model: Any) -> str:
    """Hash of the trainable weights: equal across sources proves identical initialisation."""
    return hashlib.sha256(
        b"".join(p.detach().float().cpu().numpy().tobytes() for p in model.parameters() if p.requires_grad)
    ).hexdigest()[:12]


def train_sft(cfg: SFTConfig) -> dict[str, Any]:
    """Train, merge and save one S1 model. Resumes from the last HF Trainer checkpoint."""
    import numpy as np
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    from math_post_training.data.pools import chat_renderer

    out = Path(cfg.output_dir)
    final = out / "final"
    out.mkdir(parents=True, exist_ok=True)
    assert_same_config(out / "config.json", asdict(cfg))
    timer = ProcessTimer(out / "processes.json")

    with timer.track("train"):
        tok = AutoTokenizer.from_pretrained(cfg.student, revision=cfg.student_revision)
        if (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) != (IM_END_ID, ENDOFTEXT_ID):
            raise ValueError("unexpected stop-token ids in the student tokenizer")
        sft_rows = read_jsonl(cfg.sft_traces)
        candidates = {
            str(r["problem_id"]): r
            for f in ("sft_candidates", "reserve")
            for r in read_jsonl(Path(cfg.data_dir) / f"{f}.jsonl")
        }
        data = build_sft_examples(
            sft_rows,
            candidates,
            cfg.source,
            chat_renderer(tok),
            lambda s: tok(s, add_special_tokens=False).input_ids,
            cfg.max_len,
            cfg.max_human_mismatch,
        )
        write_jsonl(out / "data.jsonl", data)

        set_seed(cfg.seed)  # before the adapter is created: every source starts from the same LoRA weights
        model = AutoModelForCausalLM.from_pretrained(
            cfg.student, revision=cfg.student_revision, dtype=torch.bfloat16
        ).to("cuda")
        model.config.use_cache = False
        model.enable_input_require_grads()
        model = get_peft_model(model, lora_config(cfg.lora_r, cfg.lora_alpha))
        init_hash = adapter_hash(model)
        args = TrainingArguments(
            output_dir=str(out / "checkpoints"),
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.micro_batch,
            gradient_accumulation_steps=cfg.accum,
            learning_rate=cfg.lr,
            lr_scheduler_type="cosine",
            warmup_steps=cfg.warmup_ratio,
            weight_decay=0.0,
            max_grad_norm=1.0,
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=5,
            save_strategy="steps",
            save_steps=cfg.save_steps,
            save_total_limit=2,
            seed=cfg.seed,
            data_seed=cfg.seed,
            remove_unused_columns=False,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=Dataset.from_list(data),
            processing_class=tok,
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=IGNORE_INDEX),
        )
        ckpt_dir = out / "checkpoints"
        trainer.train(resume_from_checkpoint=get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None)
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError("the loss became NaN or inf")
        model.save_pretrained(final / "adapter")

    with timer.track("merge"):
        x = torch.tensor([data[0]["input_ids"]], device="cuda")
        n_prompt = sum(lbl == IGNORE_INDEX for lbl in data[0]["labels"])

        def answer_logprobs(m: Any) -> Any:
            with torch.no_grad():
                lp = m(input_ids=x).logits[0, :-1].float().log_softmax(-1)
            return lp.gather(-1, x[0, 1:, None])[:, 0][n_prompt - 1 :]

        model.eval()
        before = answer_logprobs(model)
        merged = model.merge_and_unload()
        diff = (before - answer_logprobs(merged)).abs()
        if diff.mean() >= MERGE_TOLERANCE:
            raise RuntimeError("merged model does not match the adapter model")
        merged.config.use_cache = True
        merged.generation_config.eos_token_id = [IM_END_ID, ENDOFTEXT_ID]
        merged.save_pretrained(final)
        tok.save_pretrained(final)

    summary = {
        "config": asdict(cfg),
        "examples": len(data),
        "steps": trainer.state.max_steps,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "answer_tokens_per_epoch": sum(lbl != IGNORE_INDEX for e in data for lbl in e["labels"]),
        "adapter_init_hash": init_hash,
        "merge_logprob_diff_mean": round(float(diff.mean()), 4),
        "gpu_hours": round(timer.hours(), 3),
    }
    atomic_write_json(final / "train_summary.json", summary)
    log.info("S1-%s: %d steps, loss %.3f -> %.3f", cfg.source, summary["steps"], losses[0], losses[-1])
    return summary
