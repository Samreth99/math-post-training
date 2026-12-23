"""Typed experiment configs loaded from YAML.

Every stage defines a dataclass of its hyper-parameters. :func:`load_config` fills it from a
YAML file plus ``key=value`` command-line overrides and rejects unknown keys, so a typo in a
config fails loudly instead of silently falling back to a default.
"""

from __future__ import annotations

import dataclasses
import json
import types
import typing
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for unknown keys, malformed overrides or values of the wrong shape."""


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """Turn ``["train.lr=1e-5", "name=run"]`` into a nested dict; values are parsed as YAML scalars."""
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"override {item!r} must look like key=value")
        key, raw = item.split("=", 1)
        node = out
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return out


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into a copy of ``base``."""
    merged = dict(base)
    for k, v in update.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _dataclass_type(tp: Any) -> type | None:
    """Return the dataclass inside ``tp`` (handles ``X | None``) or ``None``."""
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return tp
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        for arg in typing.get_args(tp):
            if dataclasses.is_dataclass(arg) and isinstance(arg, type):
                return arg
    return None


def _coerce(tp: Any, value: Any, where: str) -> Any:
    """Cast scalars to the annotated type: YAML 1.1 reads ``1e-4`` as a string, ints may stand for floats."""
    args = typing.get_args(tp) if typing.get_origin(tp) in (typing.Union, types.UnionType) else (tp,)
    if value is None or not isinstance(value, str | int | float) or isinstance(value, bool):
        return value
    if float in args and not isinstance(value, float):
        try:
            return float(value)
        except ValueError as e:
            raise ConfigError(f"{where}: expected a number, got {value!r}") from e
    if int in args and isinstance(value, str) and str not in args:
        try:
            return int(value)
        except ValueError as e:
            raise ConfigError(f"{where}: expected an integer, got {value!r}") from e
    return value


def from_dict(cls: type[T], data: Mapping[str, Any], _path: str = "") -> T:
    """Build dataclass ``cls`` from ``data`` recursively, rejecting unknown keys."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{_path or cls.__name__}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{_path or cls.__name__}: unknown key(s) {unknown}; allowed: {sorted(fields)}")
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        sub = _dataclass_type(hints[name])
        if sub is not None and isinstance(value, Mapping):
            value = from_dict(sub, value, f"{_path}{name}.")
        else:
            value = _coerce(hints[name], value, f"{_path}{name}")
        kwargs[name] = value
    return cls(**kwargs)


def load_config(cls: type[T], path: str | Path | None = None, overrides: Iterable[str] = ()) -> T:
    """Load ``cls`` from an optional YAML file and ``key=value`` overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data = deep_merge(data, parse_overrides(overrides))
    return from_dict(cls, data)


def config_to_dict(cfg: Any) -> dict[str, Any]:
    """Plain-dict view of a config dataclass (for logging and fingerprints)."""
    return dataclasses.asdict(cfg)


def config_fingerprint(cfg: Any, keys: Iterable[str] | None = None) -> str:
    """Canonical JSON of the selected config fields, used to refuse resuming with a different config."""
    d = config_to_dict(cfg)
    if keys is not None:
        d = {k: d[k] for k in keys}
    return json.dumps(d, sort_keys=True, default=str)
