r"""Shared mathematical answer verifier (frozen).

Every stage of the project grades answers with these four functions: teacher-trace
filtering, RL rewards, rollout accuracy and the final MATH-500 evaluation. They are
copied byte-for-byte from the experiment notebooks, where each notebook asserted that
their combined source hash equals :data:`math_post_training.constants.GRADER_SHA`.

Do **not** edit or reformat the four functions: ``tests/test_grading.py`` recomputes the
hash, so any change (even whitespace) is caught. Add new helpers *below* them.

Grading rules
-------------
* Only the last ``\boxed{...}`` (or ``\fbox``) counts; braces are matched, and a cut-off
  final box is a missing answer (no fallback to an earlier box).
* Text before the last ``</think>`` is ignored; an unclosed ``<think>`` block is rejected.
* Equivalence is decided by Math-Verify, with the gold answer first (``verify`` is not
  symmetric).
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
from dataclasses import asdict, dataclass

from math_verify import LatexExtractionConfig, parse, verify

__all__ = [
    "GradeResult",
    "check_answer",
    "grade_response",
    "grader_source_hash",
    "last_boxed",
    "parse_boxed",
    "same_answer",
]

# --- frozen grader: begin (byte-identical to the notebooks) ---------------------------
def last_boxed(s):
    r"""Content of the last \boxed{...} in s, or None.
    Braces are counted, so \boxed{\frac{1}{2}} works. If the last box is cut off
    we return None, we do not fall back to an earlier box."""
    ms = list(re.finditer(r"\\(?:boxed|fbox)\s*", s or ""))
    if not ms:
        return None
    j = ms[-1].end()
    if j >= len(s):
        return None
    if s[j] != "{":                           # old style: \boxed 5
        mm = re.match(r"[^\s$]+", s[j:])
        return mm.group(0) if mm else None
    depth, k = 0, j
    while k < len(s):
        c = s[k]
        if c == "\\":                         # skip escaped chars like \{ \}
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k].strip()
        k += 1
    return None                               # braces never closed


def parse_boxed(ans):
    """Parse an answer string (without \\boxed) with Math-Verify."""
    return parse("\\boxed{" + ans + "}", extraction_config=[LatexExtractionConfig()])


def same_answer(gold, pred):
    """True if the two answers are mathematically equal. Gold goes first, verify() is not symmetric."""
    try:
        g, p = parse_boxed(gold), parse_boxed(pred)
        return bool(g) and bool(p) and bool(verify(g, p))
    except Exception:
        return False


def check_answer(gold, response, thinking=False):
    """Grade one model response against the gold answer. Returns (correct, status).
    status: correct / incorrect / no_answer / unclosed_think.
    Only the text after the last </think> is graded. A <think> that is never closed
    means the answer is not trusted (thinking=True also requires a </think>)."""
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[1]
    elif thinking or "<think>" in response:
        return False, "unclosed_think"
    if "<think>" in response:
        return False, "unclosed_think"
    pred = last_boxed(response)
    if pred is None:
        return False, "no_answer"
    ok = same_answer(gold, pred)
    return ok, "correct" if ok else "incorrect"


# --- frozen grader: end ---------------------------------------------------------------


def _disable_math_verify_timeouts_off_posix() -> None:
    """Make Math-Verify usable on Windows without touching the frozen functions.

    On POSIX, Math-Verify times out slow comparisons with ``signal.alarm``. Elsewhere it runs each
    call in a ``multiprocessing.Process`` around a *local* closure, which cannot be pickled under
    the ``spawn`` start method: every ``parse``/``verify`` then fails and ``same_answer`` silently
    returns ``False``. We replace that decorator by a pass-through (no timeout), which gives the
    same grades as the Linux runs except for pathological inputs that would have timed out.
    """
    if os.name == "posix":
        return
    import logging

    import math_verify.grader
    import math_verify.parser

    def no_timeout(timeout_seconds=None):  # noqa: ARG001 - same signature as math_verify.utils.timeout
        return lambda func: func

    math_verify.grader.timeout = no_timeout
    math_verify.parser.timeout = no_timeout
    logging.getLogger(__name__).warning("Math-Verify timeouts disabled: not supported on %s (results otherwise identical)", os.name)


_disable_math_verify_timeouts_off_posix()


def grader_source_hash() -> str:
    """Return the 16-hex-digit hash the notebooks used to pin the grader source."""
    src = "".join(inspect.getsource(f) for f in (last_boxed, parse_boxed, same_answer, check_answer))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class GradeResult:
    """Outcome of grading one generated response.

    ``accepted`` additionally requires that generation stopped on its own: a response
    that hit the token limit is never used as a training target and never counts as correct
    in evaluation.
    """

    correct: bool
    accepted: bool
    truncated: bool
    status: str

    def as_dict(self) -> dict[str, bool | str]:
        return asdict(self)


def grade_response(gold: str, text: str, finish_reason: str | None, thinking: bool = False) -> GradeResult:
    """Grade a response and flag truncation (``finish_reason == "length"``)."""
    ok, status = check_answer(gold, text, thinking=thinking)
    truncated = finish_reason == "length"
    return GradeResult(correct=ok, accepted=ok and not truncated, truncated=truncated, status=status)
