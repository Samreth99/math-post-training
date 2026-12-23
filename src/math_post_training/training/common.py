"""Helpers shared by every trainer: LoRA config, fixed-continuation probe and adapter merging."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID
from math_post_training.utils.io import atomic_write_json

FIXED_CONTINUATION = "Let x = 2. Then x + 2 = 4, so the answer is 4."
MERGE_TOLERANCE = 0.2  # mean |delta log p| allowed between adapter model and merged model


def lora_config(r: int = 32, alpha: int = 64) -> Any:
    """LoRA on every linear layer, no dropout: identical for all methods."""
    from peft import LoraConfig

    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")


def fixed_continuation_logp(
    model: Any,
    prompt_ids: Sequence[int],
    continuation_ids: Sequence[int],
    vocab: int | None = None,
    adapter_off: bool = False,
) -> Any:
    """Per-token log-probs of a fixed continuation after ``prompt_ids``.

    Used as a cheap fingerprint of the model: it shows that training moved the weights, that a
    frozen teacher did not move, and that merging the adapter preserved the function.
    """
    import torch

    x = torch.tensor([list(prompt_ids) + list(continuation_ids)], device=model.device)
    was_training = model.training
    model.eval()
    with torch.no_grad(), model.disable_adapter() if adapter_off else contextlib.nullcontext():
        logits = model(input_ids=x).logits[0, :-1]
        if vocab is not None:
            logits = logits[:, :vocab]
        lp = logits.float().log_softmax(-1)
    model.train(was_training)
    return lp.gather(-1, x[0, 1:, None])[:, 0][len(prompt_ids) - 1 :].cpu()


def merge_adapter(
    model_dir: str,
    adapter_dir: str | Path,
    out_dir: str | Path,
    probe_prompt_ids: Sequence[int],
    tokenizer: Any,
    device: str = "cuda",
    base_model: Any = None,
) -> dict[str, float]:
    """Merge a LoRA adapter into its base model, verify and save it for vLLM.

    Raises ``RuntimeError`` if the merged model's fixed-continuation log-probs deviate from the
    adapter model's by more than :data:`MERGE_TOLERANCE` on average.
    """
    import torch
    from peft import PeftModel

    if base_model is None:
        from transformers import AutoModelForCausalLM

        base_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval()
    cont = tokenizer(FIXED_CONTINUATION, add_special_tokens=False).input_ids
    before = fixed_continuation_logp(model, probe_prompt_ids, cont)
    merged = model.merge_and_unload()
    diff = (before - fixed_continuation_logp(merged, probe_prompt_ids, cont)).abs()
    if float(diff.mean()) >= MERGE_TOLERANCE:
        raise RuntimeError(f"merged model differs from the adapter model (mean |dlogp| = {float(diff.mean()):.3f})")
    merged.config.use_cache = True
    merged.generation_config.eos_token_id = [IM_END_ID, ENDOFTEXT_ID]
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    result = {
        "merge_logprob_diff_mean": round(float(diff.mean()), 4),
        "merge_logprob_diff_max": round(float(diff.max()), 4),
    }
    atomic_write_json(Path(out_dir) / "merge_summary.json", result)
    return result
