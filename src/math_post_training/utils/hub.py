"""Hugging Face Hub helpers.

Artifacts are referenced as ``hf://<repo_type>/<owner>/<name>@<revision>/<path>`` so every
input of an experiment is pinned to a commit. ``huggingface_hub`` is imported lazily.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from math_post_training.utils.io import read_jsonl

_HF_URI = re.compile(r"^hf://(?P<type>datasets|models)/(?P<repo>[^@/]+/[^@/]+)@(?P<rev>[^/]+)/(?P<path>.+)$")


@dataclass(frozen=True)
class HubFile:
    repo_type: str  # "dataset" or "model"
    repo_id: str
    revision: str
    filename: str


def parse_hf_uri(uri: str) -> HubFile:
    """Parse ``hf://datasets/owner/name@rev/path/file.jsonl``."""
    m = _HF_URI.match(uri)
    if not m:
        raise ValueError(f"not a pinned hf:// uri: {uri!r} (expected hf://datasets/owner/name@revision/path)")
    return HubFile(m["type"].rstrip("s"), m["repo"], m["rev"], m["path"])


def get_hf_token(required: bool = False) -> str | None:
    """Token from ``HF_TOKEN`` or the local ``hf auth login`` cache."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except ImportError:
            token = None
    if required and not token:
        raise RuntimeError("Hugging Face token needed: set HF_TOKEN or run `hf auth login`")
    return token


def resolve_path(path_or_uri: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Return a local path, downloading ``hf://`` files at their pinned revision."""
    s = str(path_or_uri)
    if not s.startswith("hf://"):
        return Path(s)
    from huggingface_hub import hf_hub_download

    f = parse_hf_uri(s)
    return Path(
        hf_hub_download(
            f.repo_id,
            f.filename,
            repo_type=f.repo_type,
            revision=f.revision,
            token=get_hf_token(),
            cache_dir=cache_dir,
        )
    )


def read_records(path_or_uri: str | Path) -> list[dict[str, Any]]:
    """Read a local or ``hf://`` JSONL file."""
    return read_jsonl(resolve_path(path_or_uri))


def upload_folder(
    folder: str | Path, repo_id: str, repo_type: str = "model", private: bool = True, message: str = ""
) -> str:
    """Create ``repo_id`` if needed, upload ``folder`` and return the commit hash."""
    from huggingface_hub import HfApi

    api = HfApi(token=get_hf_token(required=True))
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id, repo_type=repo_type, folder_path=str(folder), commit_message=message or "upload"
    )
    return info.oid
