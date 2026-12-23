"""Pure pieces of the trainers: schedules, seeds, TRL argument builders."""

import numpy as np
import pytest

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID
from math_post_training.training.dapo import (
    DAPOConfig,
    draw_extra_prompts,
    epoch_steps,
    grpo_config_kwargs,
    vllm_context,
)
from math_post_training.training.distill import DistillConfig, cut_at_stop, epoch_order, rollout_seed, steps_per_epoch
from math_post_training.training.sdpo import REPROMPT_TEMPLATE, SDPOConfig, sdpo_config_kwargs
from math_post_training.training.sft import IGNORE_INDEX, encode_example


def test_distill_schedule_matches_reported_runs():
    assert steps_per_epoch(3321, 16) == 208
    assert 3321 - 207 * 16 == 9  # size of the last batch
    a, b = epoch_order(42, 0, 3321), epoch_order(42, 0, 3321)
    assert (a == b).all() and sorted(a) == list(range(3321))
    assert not (epoch_order(42, 1, 3321) == a).all()
    assert rollout_seed(42, 0, 3) == 42 * 100003 + 3


def test_method_axes():
    assert (DistillConfig(method="kd_offpolicy").on_policy, DistillConfig(method="kd_offpolicy").objective) == (
        False,
        "reverse_kl",
    )
    assert DistillConfig(method="opsd").teacher_kind == "self"
    assert DistillConfig(method="sft_continued").teacher_kind is None


@pytest.mark.parametrize(
    ("generated", "expected"),
    [
        ([5, 6, ENDOFTEXT_ID, 7, 8], [5, 6, ENDOFTEXT_ID]),
        ([5, IM_END_ID, ENDOFTEXT_ID], [5, IM_END_ID]),
        ([5, 6], [5, 6]),
    ],
)
def test_cut_at_stop(generated, expected):
    assert cut_at_stop(generated) == expected


def test_encode_example_masks_prompt():
    ex = encode_example([1, 2, 3], [4, 5])
    assert ex == {"input_ids": [1, 2, 3, 4, 5], "labels": [IGNORE_INDEX] * 3 + [4, 5], "attention_mask": [1] * 5}


def test_dapo_schedule_and_context():
    g4 = DAPOConfig()
    assert epoch_steps(3321, g4) == 1660
    assert vllm_context(1544, g4) == 5888
    assert vllm_context(10, g4) == 5120
    with pytest.raises(ValueError):
        DAPOConfig(micro_batch=3, accum=1, num_generations=4)


def test_grpo_kwargs_encode_dapo_recipe():
    kw = grpo_config_kwargs(DAPOConfig(), "out", 5888)
    assert kw["loss_type"] == "dapo" and kw["beta"] == 0.0
    assert (kw["epsilon"], kw["epsilon_high"]) == (0.2, 0.28)
    assert kw["mask_truncated_completions"] is False and kw["scale_rewards"] == "group"
    assert kw["generation_kwargs"]["stop_token_ids"] == [IM_END_ID, ENDOFTEXT_ID]
    assert kw["vllm_max_model_length"] == 5888 and kw["top_k"] == 0


def test_draw_extra_prompts_is_seeded_and_skips_seen():
    rows = [{"problem_id": f"p{i}"} for i in range(50)]
    seen_a, seen_b = {"p0", "p1"}, {"p0", "p1"}
    a = draw_extra_prompts(rows, seen_a, 42, 7, 1, 4, 8)
    b = draw_extra_prompts(rows, seen_b, 42, 7, 1, 4, 8)
    assert a == b and len(a) == 32
    ids = {r["problem_id"] for r in a}
    assert len(ids) == 4 and not ids & {"p0", "p1"} and ids <= seen_a
    assert [r["problem_id"] for r in a[:8]] == [a[0]["problem_id"]] * 8  # group copies are consecutive


def test_sdpo_kwargs_by_teacher_kind():
    frozen = sdpo_config_kwargs(SDPOConfig(teacher_kind="base"), "out")
    ema = sdpo_config_kwargs(SDPOConfig(teacher_kind="ema", ema_rate=0.01), "out")
    assert frozen["teacher_model_kind"] == "base" and "teacher_update_rate" not in frozen
    assert ema["teacher_update_rate"] == 0.01 and ema["teacher_sync_steps"] == 1
    assert frozen["distillation_topk"] == 100 and frozen["distillation_alpha"] == 0.5
    assert frozen["reprompt_template"] == REPROMPT_TEMPLATE and frozen["max_prompt_length"] is None
    with pytest.raises(ValueError):
        SDPOConfig(teacher_kind="other")


def test_numpy_permutation_is_stable_across_versions():
    # The reported runs used RandomState(seed + epoch).permutation; its stream is frozen by NumPy.
    assert np.random.RandomState(42).permutation(5).tolist() == [1, 4, 2, 0, 3]
