"""Training-pool construction (notebooks 03-09)."""

import pytest

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID, NON_THINKING_SUFFIX, format_prompt
from math_post_training.data import pools
from math_post_training.utils.io import jsonl_hash


def render(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{NON_THINKING_SUFFIX}"


@pytest.fixture
def kd_rows():
    return [
        {
            "problem_id": "p1",
            "prompt": format_prompt("What is 1+1?"),
            "gold": "2",
            "level": 1,
            "token_ids": [5, 6, IM_END_ID],
        },
        {"problem_id": "p2", "prompt": format_prompt("What is 2+2?"), "gold": "4", "level": 2, "token_ids": [7, 8]},
    ]


@pytest.fixture
def candidates():
    return {
        "p1": {"problem": "What is 1+1?", "answer": "2", "solution": "1+1 = \\boxed{2}"},
        "p2": {"problem": "What is 2+2?", "answer": "4", "solution": "2+2 = \\boxed{4}"},
    }


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        ([1, 2, IM_END_ID], [1, 2, ENDOFTEXT_ID]),
        ([1, 2, ENDOFTEXT_ID], [1, 2, ENDOFTEXT_ID]),
        ([1, 2], [1, 2, ENDOFTEXT_ID]),
        ([], [ENDOFTEXT_ID]),
    ],
)
def test_eos_alignment(ids, expected):
    assert pools.eos_aligned_teacher_ids(ids) == expected


def test_kd_pool_rows_and_key_order(kd_rows):
    pool = pools.build_kd_pool(kd_rows, render)
    assert [list(r) for r in pool] == [["problem_id", "prompt", "gold", "level", "answer_ids"]] * 2
    assert pool[0]["answer_ids"] == [5, 6, ENDOFTEXT_ID] and pool[1]["answer_ids"] == [7, 8, ENDOFTEXT_ID]
    assert pool[0]["prompt"].endswith(NON_THINKING_SUFFIX)
    assert jsonl_hash(pool) == jsonl_hash(pools.build_kd_pool(kd_rows, render))  # deterministic


def test_rl_and_sdpo_pools(kd_rows):
    rl = pools.build_rl_pool(kd_rows, render)
    sdpo = pools.build_sdpo_pool(kd_rows)
    assert "answer_ids" not in rl[0]
    assert sdpo[0]["prompt"] == [{"role": "user", "content": kd_rows[0]["prompt"]}]


def test_pool_rejects_foreign_prompt_and_duplicates(kd_rows):
    with pytest.raises(ValueError, match="evaluation prompt"):
        pools.build_rl_pool([{**kd_rows[0], "prompt": "Solve: 1+1"}], render)
    with pytest.raises(ValueError, match="duplicate"):
        pools.build_rl_pool([kd_rows[0], kd_rows[0]], render)


def test_opsd_pool_contains_solution_only_for_teacher(kd_rows, candidates):
    pool = pools.build_opsd_pool(kd_rows, candidates, render)
    assert [list(r) for r in pool] == [["problem_id", "prompt", "tprompt", "gold", "level"]] * 2
    for row, c in zip(pool, candidates.values(), strict=True):
        assert c["solution"] in row["tprompt"] and c["solution"] not in row["prompt"]
        assert "derive the same final answer" in row["tprompt"]


def test_opsd_pool_rejects_mismatched_candidate(kd_rows, candidates):
    bad = {**candidates, "p1": {**candidates["p1"], "answer": "3"}}
    with pytest.raises(ValueError, match="does not match"):
        pools.build_opsd_pool(kd_rows, bad, render)
    empty = {**candidates, "p2": {**candidates["p2"], "solution": "  "}}
    with pytest.raises(ValueError, match="no reference solution"):
        pools.build_opsd_pool(kd_rows, empty, render)
