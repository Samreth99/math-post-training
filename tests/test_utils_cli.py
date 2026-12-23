"""I/O helpers, run bookkeeping, Hub URIs and the CLI."""

import json

import pytest

from math_post_training import cli
from math_post_training.constants import PROMPT_TEMPLATE, format_prompt
from math_post_training.utils.hub import parse_hf_uri, resolve_path
from math_post_training.utils.io import (
    append_jsonl,
    atomic_write_json,
    jsonl_hash,
    read_json,
    read_jsonl,
    sha256_file,
    short_hash,
    write_jsonl,
)
from math_post_training.utils.runtime import ConfigMismatchError, ProcessTimer, assert_same_config


def test_format_prompt_keeps_boxed_braces():
    p = format_prompt("Compute {x}.")
    assert p.endswith("Problem:\nCompute {x}.") and "\\boxed{}" in p
    assert PROMPT_TEMPLATE.count("{problem}") == 1


def test_jsonl_roundtrip_and_hashes(tmp_path):
    rows = [{"a": 1, "t": "é"}, {"a": 2}]
    f = tmp_path / "sub" / "x.jsonl"
    write_jsonl(f, rows)
    append_jsonl(f, {"a": 3})
    assert read_jsonl(f) == [*rows, {"a": 3}]
    assert "é" in f.read_text(encoding="utf-8")  # no ASCII escaping, as in the original runs
    assert jsonl_hash(rows) == short_hash(f.read_bytes()[: -len(b'{"a": 3}\n')])
    assert len(sha256_file(f)) == 64


def test_atomic_write_json(tmp_path):
    f = tmp_path / "a" / "b.json"
    atomic_write_json(f, {"k": [1, 2]})
    assert read_json(f) == {"k": [1, 2]} and not f.with_suffix(".json.tmp").exists()


def test_assert_same_config(tmp_path):
    f = tmp_path / "config.json"
    assert_same_config(f, {"lr": 1e-5, "seed": 42})
    assert_same_config(f, {"seed": 42, "lr": 1e-5})
    with pytest.raises(ConfigMismatchError, match="lr"):
        assert_same_config(f, {"lr": 2e-5, "seed": 42})


def test_process_timer_accumulates_sessions(tmp_path):
    f = tmp_path / "processes.json"
    with ProcessTimer(f).track("train"):
        pass
    timer = ProcessTimer(f)
    with timer.track("train"):
        pass
    assert json.loads(f.read_text())["train"]["sessions"] == 2
    assert timer.hours("train") >= 0 and timer.hours() == timer.hours("train")


def test_hf_uri():
    f = parse_hf_uri("hf://datasets/user/data@abc123/sub/kd.jsonl")
    assert (f.repo_type, f.repo_id, f.revision, f.filename) == ("dataset", "user/data", "abc123", "sub/kd.jsonl")
    with pytest.raises(ValueError):
        parse_hf_uri("hf://datasets/user/data/kd.jsonl")  # revision is mandatory
    assert str(resolve_path("local/file.jsonl")).replace("\\", "/") == "local/file.jsonl"


def test_cli_parser_and_verify_grader(capsys):
    parser = cli.build_parser()
    args = parser.parse_args(["distill", "--config", "c.yaml", "--set", "lr=1", "--stage", "merge"])
    assert (args.command, args.overrides, args.stage) == ("distill", ["lr=1"], "merge")
    cli.main(["verify-grader"])
    assert "OK" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        parser.parse_args(["train-sft"])  # --config is required
