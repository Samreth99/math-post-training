"""``transformers`` callbacks shared by the TRL-based trainers (DAPO, SDPO)."""

from __future__ import annotations

import math
from typing import Any

from transformers import TrainerCallback


class StopAfter(TrainerCallback):
    """Smoke test: save and stop once ``global_step`` reaches ``stop_after``."""

    def __init__(self, stop_after: int) -> None:
        self.stop_after = stop_after

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.stop_after and state.global_step >= self.stop_after:
            control.should_save = True
            control.should_training_stop = True
        return control


class FiniteMetrics(TrainerCallback):
    """Fail fast if any logged metric is NaN or inf."""

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        bad = {k: v for k, v in (logs or {}).items() if isinstance(v, int | float) and not math.isfinite(v)}
        if bad:
            raise FloatingPointError(f"non-finite metrics at step {state.global_step}: {bad}")


class EpochLength(TrainerCallback):
    """Check that the Trainer's planned schedule matches one pass over the pool (within 1%)."""

    def __init__(self, expected_steps: int, enforce: bool) -> None:
        self.expected = expected_steps
        self.enforce = enforce

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.enforce and abs(state.max_steps - self.expected) > 0.01 * self.expected:
            raise ValueError(
                f"Trainer plans {state.max_steps} steps but one pass over the pool is {self.expected}: check batching"
            )
