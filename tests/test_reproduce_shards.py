"""CI splits a large pull request's reproduction into shards (#13618)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.archive.cli_reproduce_helpers import _shard, shard_of
from openinterpretability.core.record_kinds import (
    MAX_SHARDS,
    RECORDS_PER_SHARD,
    shard_count,
    shard_matrix,
)

ROOT = Path(__file__).parents[1]


def test_shard_count_rounds_up_and_is_capped():
    assert [shard_count(n) for n in (0, 1, RECORDS_PER_SHARD)] == [1, 1, 1]
    assert shard_count(RECORDS_PER_SHARD + 1) == 2
    assert shard_count(RECORDS_PER_SHARD * MAX_SHARDS) == MAX_SHARDS
    assert shard_count(RECORDS_PER_SHARD * MAX_SHARDS + 1) == MAX_SHARDS


def test_shard_matrix_lists_each_shard_of_each_needed_model():
    counts = {"a": RECORDS_PER_SHARD + 1, "b": 1, "c": 500}
    assert shard_matrix(counts, ["a", "b"]) == [
        {"model": "a", "shard": "1/2"},
        {"model": "a", "shard": "2/2"},
        {"model": "b", "shard": "1/1"},
    ]
    assert shard_matrix(counts, ["missing"]) == [{"model": "missing", "shard": "1/1"}]
    assert len(shard_matrix(counts, ["_all"])) == MAX_SHARDS
    assert shard_matrix({"a": 70, "b": 70}, ["_all"])[-1] == {"model": "_all", "shard": "3/3"}


@pytest.mark.parametrize("n", [1, 2, 3, 7])
def test_the_shards_of_a_list_are_disjoint_complete_and_order_free(n):
    paths = [Path(f"wiki/explanations/m/{i:03d}/r.json") for i in range(20)]
    shards = [shard_of(paths, i, n) for i in range(1, n + 1)]
    assert sorted(p for shard in shards for p in shard) == sorted(paths)
    assert len({p for shard in shards for p in shard}) == len(paths)
    assert shards == [shard_of(list(reversed(paths)), i, n) for i in range(1, n + 1)]


@pytest.mark.parametrize("bad", ["0/2", "3/2", "a/2", "2", "1/", "-1/2"])
def test_a_bad_shard_is_refused(bad):
    with pytest.raises(click.BadParameter, match="is not I/N"):
        _shard(bad)


def test_reproduce_runs_only_its_shard(tmp_path, monkeypatch):
    records = []
    for i in range(5):
        path = tmp_path / f"r{i}.json"
        path.write_text('{"submission": {}}')
        records.append(str(path))
    result = CliRunner().invoke(cli, ["reproduce", "--shard", "2/2", *records])
    assert "Shard 2 of 2: 2 record(s)." in result.output
    assert f"FAILED: {records[1]}" in result.output and f"FAILED: {records[3]}" in result.output
    assert f"FAILED: {records[0]}" not in result.output
    assert "0/2 record(s) reproduced." in result.output


def test_reproduce_with_an_empty_shard_has_nothing_to_do(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"submission": {}}')
    result = CliRunner().invoke(cli, ["reproduce", "--shard", "2/2", str(path)])
    assert result.exit_code == 0, result.output
    assert result.output == "Shard 2 of 2: 0 record(s).\nNo records to reproduce.\n"


def test_reproduce_refuses_a_bad_shard(tmp_path):
    result = CliRunner().invoke(cli, ["reproduce", "--shard", "3/2"])
    assert result.exit_code == 2 and "'3/2' is not I/N" in result.output


def _shard_script() -> str:
    """The ``record-changes`` job's script that turns the changed records into shards."""
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]
    run = next(s["run"] for s in jobs["record-changes"]["steps"] if s.get("id") == "diff")
    blocks = re.findall(r"<<'PY'\n(.*?)\nPY\n", run, re.S)
    (script,) = [b for b in blocks if "shard_matrix" in b]
    return script


def test_the_workflow_turns_the_changed_records_into_shards(tmp_path):
    lines = [f"wiki/explanations/m/{i}/r.json" for i in range(RECORDS_PER_SHARD + 1)]
    lines += ["wiki/experiments/n/L0/N0-positive/r.json", ""]
    records = tmp_path / "records.txt"
    records.write_text("\n".join(lines))
    args = [sys.executable, "-I", "-", json.dumps(["m", "n"]), str(records)]
    out = subprocess.run(args, input=_shard_script(), capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout  # fmt: skip
    assert json.loads(out) == [
        {"model": "m", "shard": "1/2"},
        {"model": "m", "shard": "2/2"},
        {"model": "n", "shard": "1/1"},
    ]
