"""End-to-end CPU run of the shared distillation trainer with a tiny randomly initialised model.

Covers every method (off/on-policy KD, OPSD, continued SFT): training, checkpoint resume at the
exact step, frozen self-teacher, and adapter merging.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from math_post_training.constants import ENDOFTEXT_ID, VOCAB_SIZE  # noqa: E402
from math_post_training.training.distill import DistillationTrainer, DistillConfig  # noqa: E402
from math_post_training.utils.io import read_json, write_jsonl  # noqa: E402

pytestmark = pytest.mark.slow


class CharTokenizer:
    """Maps characters to ids 10..265 (never a stop token); the vocabulary size matches Qwen3."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[10 + (ord(c) % 256) for c in text])

    def __len__(self):
        return VOCAB_SIZE

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 10) if 10 <= i < 266 else "" for i in ids)

    def save_pretrained(self, path):
        pass


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=512,
    )
    return transformers.LlamaForCausalLM(cfg)


@pytest.fixture
def pool_file(tmp_path):
    rows = [
        {
            "problem_id": f"p{i}",
            "prompt": f"Q{i}: what is {i}+1?",
            "tprompt": f"Q{i}: what is {i}+1? Reference: {i + 1}.",
            "gold": str(i + 1),
            "level": 1,
            "answer_ids": [20 + i, 30, 40, ENDOFTEXT_ID],
        }
        for i in range(4)
    ]
    path = tmp_path / "pool.jsonl"
    write_jsonl(path, rows)
    return path


def make_cfg(method, pool, out, **kw):
    base = {
        "method": method,
        "pool": str(pool),
        "output_dir": str(out),
        "lora_r": 4,
        "lora_alpha": 8,
        "lr": 1e-2,
        "batch": 2,
        "save_every": 2,
        "device": "cpu",
        "cap": 4,
        "reuse": 1,
        "probe_cap": 8,
        "clip": 0.05 if method == "opsd" else None,
    }
    return DistillConfig(**{**base, **kw})


@pytest.mark.parametrize("method", ["kd_offpolicy", "kd_onpolicy", "opsd", "sft_continued"])
def test_train_resume_and_merge(method, pool_file, tmp_path):
    out = tmp_path / method
    tok = CharTokenizer()
    teacher = tiny_model(seed=1) if method.startswith("kd") else None

    # session 1: stop after one step (smoke test), session 2: resume to the end
    first = DistillationTrainer(
        make_cfg(method, pool_file, out, stop_after=1), model=tiny_model(), tokenizer=tok, teacher=teacher
    )
    s1 = first.train()
    assert s1["steps"] == 1 and (out / "ckpt.pt").exists() and not (out / "final").exists()

    second = DistillationTrainer(make_cfg(method, pool_file, out), model=tiny_model(), tokenizer=tok, teacher=teacher)
    s2 = second.train()
    assert s2["steps"] == 2
    history = read_json(out / "log_history.json")
    assert [h["step"] for h in history] == [1, 2]
    assert all(h["tokens"] > 0 and h["grad_norm"] >= 0 for h in history)
    assert s2["adapter_delta_l2"] > 0
    assert (out / "final" / "adapter").is_dir()
    if method == "opsd":
        assert s2["teacher_drift"] == pytest.approx(0.0, abs=1e-6)  # adapter off == frozen S1 weights
        assert "kl_raw" in history[0] and "clipped_per_token" in history[0]
    if method.endswith("onpolicy") or method == "opsd":
        assert "roll_accuracy" in history[0]

    merged = DistillationTrainer(make_cfg(method, pool_file, out), model=tiny_model(), tokenizer=tok).merge()
    assert merged["merge_logprob_diff_mean"] < 0.2
    assert (out / "final" / "config.json").exists()


def test_changed_config_is_refused(pool_file, tmp_path):
    from math_post_training.utils.runtime import ConfigMismatchError

    out = tmp_path / "run"
    DistillationTrainer(make_cfg("kd_offpolicy", pool_file, out), tokenizer=CharTokenizer())
    with pytest.raises(ConfigMismatchError):
        DistillationTrainer(make_cfg("kd_offpolicy", pool_file, out, lr=1e-3), tokenizer=CharTokenizer())
