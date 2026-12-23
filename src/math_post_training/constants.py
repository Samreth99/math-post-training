"""Constants shared by every stage of the pipeline.

These values define the experimental protocol. Changing any of them breaks the
comparability of methods, so they live in one place and are imported everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

SEED = 42

# The prompt is identical for teacher generation, every training method and evaluation.
PROMPT_TEMPLATE = (
    "Solve the following mathematical problem.\n"
    "Provide a clear mathematical derivation and put your final answer in \\boxed{}.\n"
    "Problem:\n{problem}"
)

ENDOFTEXT_ID = 151643  # <|endoftext|>: native EOS of the base student (S1 is trained to emit it)
IM_END_ID = 151645  # <|im_end|>: chat end-of-turn, the teacher's usual stop token
STOP_IDS: tuple[int, int] = (ENDOFTEXT_ID, IM_END_ID)

VOCAB_SIZE = 151_669  # tokenizer entries shared by teacher and student
MODEL_OUTPUT_DIM = 151_936  # padded LM-head width; columns >= VOCAB_SIZE are excluded from every loss
NON_THINKING_SUFFIX = "<think>\n\n</think>\n\n"  # Qwen3 non-thinking mode inserts an empty think block

# Hash of the frozen grader source (see math_post_training.grading).
GRADER_SHA = "c903b0fddaab9927"

MATH_SUBJECTS: tuple[str, ...] = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

DATASET_REVISIONS: dict[str, str] = {
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
}


@dataclass(frozen=True)
class ModelRef:
    """A Hugging Face model pinned to an exact commit."""

    repo: str
    revision: str
    dtype: str = "bfloat16"


STUDENT = ModelRef("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "bfloat16")
TEACHER = ModelRef("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79", "float16")


def format_prompt(problem: str) -> str:
    """Fill the shared prompt.

    ``str.replace`` is used instead of ``str.format`` because the template contains the
    literal ``\\boxed{}``.
    """
    return PROMPT_TEMPLATE.replace("{problem}", problem)
