"""Training pools shared by the post-training methods (notebooks 03-09).

Every post-SFT method trains on the same 3,321 KD problems whose teacher answer finished within
the token limit, in the same order. Pool rows by method:

* KD / continued SFT: ``problem_id, prompt (chat-rendered), gold, level, answer_ids``;
* OPSD: ``problem_id, prompt, tprompt, gold, level`` (``tprompt`` adds the reference solution);
* DAPO: ``problem_id, prompt, gold, level``;
* SDPO: as DAPO but ``prompt`` is a conversation (TRL inserts demonstrations into it).

``answer_ids`` are the teacher's completion tokens with the final stop token replaced by the
student's native ``<|endoftext|>``. Key order matches the original runs, so
:func:`~math_post_training.utils.io.jsonl_hash` reproduces the published pool hashes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from math_post_training.constants import ENDOFTEXT_ID, NON_THINKING_SUFFIX, STOP_IDS, format_prompt

Renderer = Callable[[str], str]

# Instruction from the OPSD authors' teacher prompt (non-thinking variant, no reasoning-first stage).
OPSD_TRANSITION = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)

# Short hashes of the pools used in the reported runs.
POOL_HASHES = {"kd": "54fd6468f89b", "opsd": "965f365103ce", "rl": "2e7969567678", "sdpo": "2ad369bbeefd"}


def chat_renderer(tokenizer: Any, enable_thinking: bool = False) -> Renderer:
    """Render a user message with the model's chat template and the assistant generation prefix."""

    def render(prompt: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    return render


def eos_aligned_teacher_ids(
    token_ids: Sequence[int], eos: int = ENDOFTEXT_ID, stop_ids: Sequence[int] = STOP_IDS
) -> list[int]:
    """Replace a final stop token by the student's EOS, or append it if the answer has none."""
    ids = list(token_ids)
    if ids and ids[-1] in stop_ids:
        ids[-1] = eos
    else:
        ids.append(eos)
    return ids


def _check_prompts(kd_complete: Sequence[Mapping[str, Any]]) -> None:
    prefix = format_prompt("")
    for r in kd_complete:
        if not r["prompt"].startswith(prefix):
            raise ValueError(f"problem {r['problem_id']}: prompt is not the evaluation prompt")
    if len({str(r["problem_id"]) for r in kd_complete}) != len(kd_complete):
        raise ValueError("duplicate problem ids in the pool")


def build_rl_pool(kd_complete: Sequence[Mapping[str, Any]], render: Renderer) -> list[dict[str, Any]]:
    """Pool for DAPO: rendered prompt and gold answer only (teacher answers are not used)."""
    _check_prompts(kd_complete)
    return [
        {
            "problem_id": str(r["problem_id"]),
            "prompt": render(r["prompt"]),
            "gold": str(r["gold"]),
            "level": int(r["level"]),
        }
        for r in kd_complete
    ]


def build_sdpo_pool(kd_complete: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Pool for SDPO: conversational prompts so TRL can build the re-prompt with a demonstration."""
    _check_prompts(kd_complete)
    return [
        {
            "problem_id": str(r["problem_id"]),
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "gold": str(r["gold"]),
            "level": int(r["level"]),
        }
        for r in kd_complete
    ]


def build_kd_pool(kd_complete: Sequence[Mapping[str, Any]], render: Renderer) -> list[dict[str, Any]]:
    """Pool for off-policy KD, on-policy KD and continued SFT, in the teacher-trace order."""
    return [
        {**row, "answer_ids": eos_aligned_teacher_ids(r["token_ids"])}
        for row, r in zip(build_rl_pool(kd_complete, render), kd_complete, strict=True)
    ]


def opsd_teacher_prompt(problem: str, solution: str) -> str:
    """Self-teacher message: problem, reference solution and the instruction to re-derive it."""
    return (
        f"Problem: {problem}\n\nHere is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{OPSD_TRANSITION}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    )


def build_opsd_pool(
    kd_complete: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Mapping[str, Any]],
    render: Renderer,
) -> list[dict[str, Any]]:
    """Same problems and order as the KD pool, with ``tprompt`` (the self-teacher prompt)."""
    pool = []
    for row, r in zip(build_rl_pool(kd_complete, render), kd_complete, strict=True):
        c = candidates[row["problem_id"]]
        if r["prompt"] != format_prompt(c["problem"]) or str(c["answer"]) != row["gold"]:
            raise ValueError(f"problem {row['problem_id']}: candidate record does not match the pool")
        if not str(c.get("solution", "")).strip():
            raise ValueError(f"problem {row['problem_id']}: no reference solution")
        tprompt = render(opsd_teacher_prompt(c["problem"], c["solution"]))
        if not (row["prompt"].endswith(NON_THINKING_SUFFIX) and tprompt.endswith(NON_THINKING_SUFFIX)):
            raise ValueError("student and teacher prompts must end with the same assistant prefix")
        if c["solution"] in row["prompt"]:
            raise ValueError(f"problem {row['problem_id']}: reference solution leaked into the student prompt")
        pool.append(
            {
                "problem_id": row["problem_id"],
                "prompt": row["prompt"],
                "tprompt": tprompt,
                "gold": row["gold"],
                "level": row["level"],
            }
        )
    return pool
