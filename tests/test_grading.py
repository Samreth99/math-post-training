"""The frozen grader: behaviour from the notebooks' asserts, plus the source-hash lock."""

import pytest

from math_post_training.constants import GRADER_SHA
from math_post_training.grading import check_answer, grade_response, grader_source_hash, last_boxed, same_answer


def test_source_hash_matches_experiments():
    assert grader_source_hash() == GRADER_SHA


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so \boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{\{1,2\}}", r"\{1,2\}"),
        (r"\boxed{2} then \boxed{3}", "3"),
        (r"\boxed 7 done", "7"),
        (r"\fbox{5}", "5"),
        ("no box", None),
        (r"\boxed{3} actually \boxed{4", None),  # malformed last box: no fallback to the 3
        ("", None),
        (r"ends with \boxed", None),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize(
    ("gold", "response", "thinking", "expected"),
    [
        ("3", r"maybe \boxed{3} but actually \boxed{4}", False, (False, "incorrect")),
        ("3", r"maybe \boxed{4} but actually \boxed{3}", False, (True, "correct")),
        ("3", r"\boxed{3} actually \boxed{4", False, (False, "no_answer")),
        ("4", r"<think>try \boxed{9}</think> so \boxed{4}", False, (True, "correct")),
        ("4", r"<think>never closed \boxed{4}", True, (False, "unclosed_think")),
        ("4", r"<think>never closed \boxed{4}", False, (False, "unclosed_think")),
        ("4", r"<think>a</think> x <think> \boxed{4}", False, (False, "unclosed_think")),
        ("4", "no box here", False, (False, "no_answer")),
        ("4", r"\boxed{4}", True, (False, "unclosed_think")),  # thinking mode requires a closed block
    ],
)
def test_check_answer(gold, response, thinking, expected):
    assert check_answer(gold, response, thinking=thinking) == expected


@pytest.mark.parametrize(
    ("gold", "pred"),
    [
        (r"\frac{1}{2}", "0.5"),
        (r"2\sqrt{3}", r"\sqrt{12}"),
        ("1,3", "3,1"),
        (r"\left( 3, \frac{\pi}{2} \right)", r"(3, \pi/2)"),
    ],
)
def test_same_answer_equivalences(gold, pred):
    assert same_answer(gold, pred)


def test_same_answer_rejects_different_and_garbage():
    assert not same_answer("5", "6")
    assert not same_answer("", "")


def test_grade_response_truncation_is_never_accepted():
    ok = grade_response("3", r"\boxed{3}", "stop")
    cut = grade_response("3", r"\boxed{3}", "length")
    assert ok.accepted and ok.correct and not ok.truncated
    assert cut.correct and cut.truncated and not cut.accepted
    assert set(ok.as_dict()) == {"correct", "accepted", "truncated", "status"}
