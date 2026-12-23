"""File helpers: JSONL, hashing and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PathLike = str | os.PathLike[str]


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    """Read a JSON-lines file, skipping blank lines."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: PathLike, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write rows as JSON lines (UTF-8, no ASCII escaping), creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def append_jsonl(path: PathLike, row: Mapping[str, Any]) -> None:
    """Append one JSON line."""
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path: PathLike) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_json(path: PathLike, obj: Any, indent: int | None = 1) -> None:
    """Write JSON to a temporary file and rename it, so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=indent, default=str)
    os.replace(tmp, path)


def sha256_file(path: PathLike, chunk_size: int = 1 << 20) -> str:
    """Full SHA-256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def short_hash(data: str | bytes, n: int = 12) -> str:
    """First ``n`` hex digits of the SHA-256 of ``data`` (used to fingerprint configs and pools)."""
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()[:n]


def jsonl_hash(rows: Iterable[Mapping[str, Any]], n: int = 12) -> str:
    """Hash of rows serialised exactly as :func:`write_jsonl` would write them."""
    return short_hash("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), n)
