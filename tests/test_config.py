"""Config loading: every shipped YAML must load into its dataclass; typos must fail."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from math_post_training.config import ConfigError, config_fingerprint, deep_merge, load_config, parse_overrides
from math_post_training.data.pipeline import DataConfig
from math_post_training.evaluation.generate import EvalConfig, ModelSpec
from math_post_training.teacher.generation import TeacherGenConfig
from math_post_training.training.dapo import DAPOConfig
from math_post_training.training.distill import DistillConfig
from math_post_training.training.sdpo import SDPOConfig
from math_post_training.training.sft import SFTConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SCHEMA = {
    "data.yaml": DataConfig,
    "teacher_generation.yaml": TeacherGenConfig,
    "s1_sft_teacher.yaml": SFTConfig,
    "s1_sft_human.yaml": SFTConfig,
    "s2_kd_offpolicy.yaml": DistillConfig,
    "s3_kd_onpolicy.yaml": DistillConfig,
    "s4_opsd_clip.yaml": DistillConfig,
    "s4b_opsd_noclip.yaml": DistillConfig,
    "s6_sft_continued.yaml": DistillConfig,
    "rl_dapo_g4.yaml": DAPOConfig,
    "rl_dapo_dynamic_g8.yaml": DAPOConfig,
    "s5_sdpo_ema005.yaml": SDPOConfig,
    "s5b_sdpo_ema001.yaml": SDPOConfig,
    "s5c_sdpo_frozen.yaml": SDPOConfig,
    "eval_math500.yaml": EvalConfig,
}


def test_every_config_file_has_a_schema():
    assert {p.name for p in CONFIGS.glob("*.yaml")} == set(SCHEMA)


@pytest.mark.parametrize("name", sorted(SCHEMA))
def test_config_loads(name):
    cfg = load_config(SCHEMA[name], CONFIGS / name)
    assert cfg is not None


def test_specific_values():
    assert load_config(DistillConfig, CONFIGS / "s4_opsd_clip.yaml").clip == pytest.approx(1e-6)
    assert load_config(DistillConfig, CONFIGS / "s4b_opsd_noclip.yaml").clip is None
    assert load_config(SFTConfig, CONFIGS / "s1_sft_human.yaml").source == "human"
    g8 = load_config(DAPOConfig, CONFIGS / "rl_dapo_dynamic_g8.yaml")
    assert (g8.batch, g8.num_generations, g8.dyn_max_extra) == (32, 8, 3)
    teacher = load_config(TeacherGenConfig, CONFIGS / "teacher_generation.yaml")
    assert teacher.sampling.top_k == 20 and teacher.sampling.max_tokens == 2048
    ev = load_config(EvalConfig, CONFIGS / "eval_math500.yaml")
    assert len(ev.models) == 12 and isinstance(ev.models["dapo"], ModelSpec)
    assert all(m.revision and len(m.revision) == 40 for m in ev.models.values())
    data = load_config(DataConfig, CONFIGS / "data.yaml")
    assert sum(data.difficulty_weights.values()) == pytest.approx(1.0)


def test_overrides_and_unknown_keys():
    cfg = load_config(DistillConfig, CONFIGS / "s2_kd_offpolicy.yaml", ["lr=1e-4", "batch=8"])
    assert cfg.lr == pytest.approx(1e-4) and cfg.batch == 8
    assert isinstance(load_config(DistillConfig, None, ["lr=1"]).lr, float)
    assert load_config(DistillConfig, None, ["clip=null"]).clip is None
    with pytest.raises(ConfigError, match="expected a number"):
        load_config(DistillConfig, None, ["lr=fast"])
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(DistillConfig, None, ["learning_rate=1"])
    with pytest.raises(ConfigError, match="key=value"):
        parse_overrides(["oops"])


def test_nested_override_and_merge():
    assert parse_overrides(["sampling.top_k=5", "name=x"]) == {"sampling": {"top_k": 5}, "name": "x"}
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
    cfg = load_config(TeacherGenConfig, CONFIGS / "teacher_generation.yaml", ["sampling.top_k=5"])
    assert cfg.sampling.top_k == 5 and cfg.sampling.top_p == pytest.approx(0.8)


def test_invalid_method_rejected():
    with pytest.raises(ValueError, match="unknown method"):
        DistillConfig(method="ppo")


def test_fingerprint_is_order_independent():
    @dataclass
    class C:
        a: int = 1
        b: list = field(default_factory=lambda: [1, 2])

    assert config_fingerprint(C()) == config_fingerprint(C(a=1))
    assert config_fingerprint(C(), keys=["a"]) == '{"a": 1}'
