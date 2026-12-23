"""Run bookkeeping: config locks, GPU-time accounting and seeding.

The notebooks ran on preemptible cloud GPUs across several sessions; these helpers make a
run resumable and its compute cost auditable.
"""

from __future__ import annotations

import atexit
import json
import os
import random
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from math_post_training.utils.io import atomic_write_json, read_json


class ConfigMismatchError(RuntimeError):
    """A run directory was created with different settings than the ones requested now."""


def assert_same_config(path: str | Path, config: Mapping[str, Any]) -> None:
    """Write ``config`` to ``path`` on first use; afterwards refuse to continue if it changed.

    This prevents resuming a checkpoint with, e.g., a different learning rate or data pool.
    """
    path = Path(path)
    current = json.loads(json.dumps(dict(config), sort_keys=True, default=str))
    if path.exists():
        saved = read_json(path)
        diff = {k: (saved.get(k), current.get(k)) for k in set(saved) | set(current) if saved.get(k) != current.get(k)}
        if diff:
            raise ConfigMismatchError(f"{path} was written with different settings (saved, now): {diff}")
    else:
        atomic_write_json(path, current)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - third-party code still draws from the legacy global state
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_query() -> dict[str, str]:
    """Name and memory of GPU 0 from ``nvidia-smi`` (empty dict without a GPU)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    name, mem = (s.strip() for s in out.splitlines()[0].split(",", 1))
    return {"gpu": name, "memory": mem}


@dataclass
class ProcessTimer:
    """Records wall-clock time of named processes into a JSON file, also on abnormal exit.

    Each process (e.g. ``train``, ``merge``, ``eval``) accumulates seconds over sessions, so
    the total GPU hours of a method can be reported even when it ran in several sessions.
    """

    path: Path
    records: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.path.exists():
            self.records = read_json(self.path)

    @contextmanager
    def track(self, name: str) -> Iterator[None]:
        start = time.time()
        rec = self.records.setdefault(name, {"seconds": 0.0, "sessions": 0})
        rec["sessions"] += 1
        base = rec["seconds"]

        def _flush() -> None:
            rec["seconds"] = base + (time.time() - start)
            atomic_write_json(self.path, self.records)

        atexit.register(_flush)  # still recorded if the process is interrupted
        try:
            yield
        finally:
            _flush()
            atexit.unregister(_flush)

    def hours(self, name: str | None = None) -> float:
        """GPU hours of one process, or of all processes."""
        recs = [self.records[name]] if name else list(self.records.values())
        return sum(r["seconds"] for r in recs) / 3600


@contextmanager
def timed(label: str) -> Iterator[dict[str, float]]:
    """Context manager that measures elapsed seconds into the yielded dict and prints them."""
    box: dict[str, float] = {}
    start = time.time()
    try:
        yield box
    finally:
        box["seconds"] = time.time() - start
        print(f"[{label}] {box['seconds'] / 60:.1f} min")
