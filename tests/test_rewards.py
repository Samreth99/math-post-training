"""DAPO rewards: the case table from notebook 04, with a stub tokenizer."""

import json
import logging

import numpy as np
import pytest

from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID
from math_post_training.rewards import (
    TimeoutCounter,
    completion_text,
    is_truncated,
    make_correctness_reward,
    soft_overlong_penalty,
)

FILLER = 1  # token decoded as " the"


class StubTokenizer:
    """Encodes a text as one token holding it; filler tokens decode to ' the'."""

    def __init__(self):
        self.vocab: dict[int, str] = {FILLER: " the", ENDOFTEXT_ID: "<|endoftext|>", IM_END_ID: "<|im_end|>"}

    def encode_text(self, text: str) -> int:
        tid = 1000 + len(self.vocab)
        self.vocab[tid] = text
        return tid

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.vocab[i] for i in ids)


TOK = StubTokenizer()
MAX, BUFFER = 4096, 768


def box(x):
    return "so the answer is \\boxed{" + x + "}"


def enc(text, n, last=ENDOFTEXT_ID):
    tail = [] if last is None else [last]
    return [FILLER] * (n - 1 - len(tail)) + [TOK.encode_text(text)] + tail


CASES = [  # text, ids, gold, correctness, total
    (enc(box("3"), 500), "3", 1, 1.0),
    (enc(box(r"\frac{1}{2}"), 2500), "0.5", 1, 1.0),
    (enc(box("3"), 3712), "3", 1, 0.5),
    (enc(box("4"), 500), "3", -1, -1.0),
    (enc(box("4"), 3712), "3", -1, -1.5),
    (enc(box("3"), 4096, None), "3", -1, -2.0),  # truncated
    (enc("no box", 500), "3", -1, -1.0),
    (enc(r"\boxed{3} then \boxed{4", 500), "3", -1, -1.0),
    (enc(box("3"), 4096), "3", 1, 0.0),  # finished exactly at the limit
    (enc(box("3"), 300, IM_END_ID), "3", 1, 1.0),
    (enc(box("3"), 100, None), "3", 1, 1.0),  # short, no stop token: not truncated
    (enc(box("5"), 100), "3", -1, -1.0),
]


@pytest.mark.parametrize(("n", "expected"), [(0, 0.0), (3328, 0.0), (3712, -0.5), (4096, -1.0), (5000, -1.0)])
def test_soft_overlong_penalty(n, expected):
    assert soft_overlong_penalty(n, MAX, BUFFER) == pytest.approx(expected)


def test_truncation_and_decoding():
    assert not is_truncated(enc("x", 4096), 4096)
    assert is_truncated(enc("x", 4096, None), 4096)
    assert not is_truncated(enc("x", 100, None), 4096)
    text = completion_text(enc(box("3"), 50), TOK)
    assert text.endswith("\\boxed{3}") and "<|endoftext|>" not in text


def test_reward_case_table(tmp_path):
    log = tmp_path / "log.jsonl"
    correctness, overlong = make_correctness_reward(MAX, BUFFER, 4, TOK, str(log))
    for k in range(0, len(CASES), 4):
        group = CASES[k : k + 4]
        ids = [c[0] for c in group]
        r = correctness(
            prompts=[f"p{k}"] * 4,
            completions=["unused"] * 4,
            completion_ids=ids,
            gold=[c[1] for c in group],
            problem_id=[f"p{k}"] * 4,
            level=[3] * 4,
        )
        total = np.array(r) + np.array(overlong(completion_ids=ids))
        assert r == [c[2] for c in group]
        assert np.allclose(total, [c[3] for c in group])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 3 and rows[0]["zero_var_correct"] == 0


def test_reward_rejects_interleaved_groups():
    correctness, _ = make_correctness_reward(MAX, BUFFER, 4, TOK)
    with pytest.raises(ValueError, match="consecutive"):
        correctness(
            prompts=["a", "b", "a", "b"], completions=["x"] * 4, completion_ids=[enc("x", 5)] * 4, gold=["1"] * 4
        )


def test_reward_logs_mid_sequence_stop(tmp_path):
    log = tmp_path / "log.jsonl"
    correctness, _ = make_correctness_reward(MAX, BUFFER, 4, TOK, str(log))
    correctness(
        prompts=["a"] * 4,
        completions=["x"] * 4,
        completion_ids=[[FILLER, IM_END_ID, FILLER, ENDOFTEXT_ID]] + [enc("x", 5)] * 3,
        gold=["1"] * 4,
    )
    assert json.loads(log.read_text())["mid_stop"] == 1


def test_timeout_counter_counts_only_timeouts():
    counter = TimeoutCounter()
    logger = logging.getLogger("math_verify_test")
    logger.addHandler(counter)
    logger.warning("Timeout during comparison")
    logger.warning("Something else")
    logger.removeHandler(counter)
    assert counter.n == 1
