"""Tests for scripts/sister_seed_rows.py: the rotation seed of old sister rows (#9040)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.crossmodel.sisters import SisterRow

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "sister_seed_rows", ROOT / "scripts" / "sister_seed_rows.py"
)
assert spec and spec.loader
ssr = importlib.util.module_from_spec(spec)
sys.modules["sister_seed_rows"] = ssr
spec.loader.exec_module(ssr)


def _row(slug: str, other: str = "o/m", rotated: float | None = 0.1, **extra) -> SisterRow:
    return SisterRow(
        slug=slug, other=other, model_revision="r1", other_revision="r2", corpus="c",
        corpus_sha256="s", tokens=10, coverage=0.9, matches=[], rotated=rotated, **extra,
    )  # fmt: skip


def _d(row: SisterRow) -> dict:
    return row.model_dump()


def test_key_is_slug_other_and_rotated_and_none_for_an_estimate():
    assert ssr.key(_d(_row("m/L1/N2-positive"))) == ("m/L1/N2-positive", "o/m", 0.1)
    assert ssr.key(_d(_row("m/L1/N2-positive", rotated=None, rotated_estimate=0.2))) is None


def test_first_seen_keeps_the_first_version_of_each_value():
    a, b = _row("m/L1/N1-positive"), _row("m/L1/N2-positive")
    remeasured = _row("m/L1/N1-positive", rotated=0.3)
    history = [(False, [_d(a)]), (True, [_d(a), _d(b), _d(remeasured)])]
    first = ssr.first_seen(history)
    assert first == {ssr.key(_d(a)): False, ssr.key(_d(b)): True, ssr.key(_d(remeasured)): True}


def test_mark_sets_legacy_only_on_measured_rows_from_before_the_change():
    old, new = _row("m/L1/N1-positive"), _row("m/L1/N2-negative", other="p/q")
    estimate = _row("m/L1/N3-positive", rotated=None, rotated_estimate=0.2)
    rows = [old, new, estimate]
    counts = ssr.mark(rows, {ssr.key(_d(old)): False, ssr.key(_d(new)): True})
    assert [r.rotation_seed for r in rows] == ["legacy", None, None]
    assert counts == {("m", "o/m"): 1}


def test_mark_fails_on_a_measured_row_with_no_history():
    with pytest.raises(KeyError):
        ssr.mark([_row("m/L1/N1-positive")], {})


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_main_dates_rows_by_the_first_parent_history(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    rows = repo / "rows.jsonl"
    old, new = _row("m/L1/N1-positive"), _row("m/L1/N2-positive")

    def commit(message: str, *contents: SisterRow) -> str:
        rows.write_text("".join(r.model_dump_json() + "\n" for r in contents))
        _git(repo, "add", "rows.jsonl")
        _git(repo, "commit", "-q", "--allow-empty", "-m", message)
        return _git(repo, "rev-parse", "HEAD")

    commit("old row", old)
    change = commit("the seed change", old)
    commit("new row", old, new)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(ssr, "SEED_CHANGE", change)
    result = CliRunner().invoke(ssr.main, ["--rows", "rows.jsonl", "--ref", "main"])
    assert result.exit_code == 0, result.output
    marked = [SisterRow.model_validate_json(line) for line in rows.read_text().splitlines()]
    assert [r.rotation_seed for r in marked] == ["legacy", None]
    assert "m -> o/m: 1" in result.output and "1 legacy rows" in result.output
