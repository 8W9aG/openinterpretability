"""Test fail-closed conversion and compatibility with the real command."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from scripts.knowledge import fix_plan as plan


@pytest.mark.parametrize("counts", [[True, 1], [0, 1.0], [0, 0], [2, 1], [-1, 3]])
def test_invalid(counts):
    """Reject invalid denominators and non-integer evidence."""
    with pytest.raises(ValueError, match="positive denominator"):
        plan.rate(counts)


def test_reject(tmp_path, monkeypatch):
    """A below-floor knee must not be promoted by the ordinary selector."""
    source = Path(plan.__file__).parent / "run/matched.json"
    out = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["export", str(source), str(out)])
    with pytest.raises(SystemExit, match="No eligible knowledge edit"):
        runpy.run_path(plan.__file__, run_name="__main__")
    results = plan.read_rows(out)
    assert len(results) == 4
    assert all(r["control"] and "hops" in r["failed"] for r in results)
    assert plan.row("missing", {})["control"]
    result = CliRunner().invoke(cli, ["fix", "frontier", str(out), "--floor", "0.95"])
    assert result.exit_code == 0, result.output
    assert "chosen: None" in result.output
    with pytest.raises(FileExistsError):
        plan.export(source, out)


def test_boundary(tmp_path, monkeypatch, capsys):
    """Complete passing evidence may be compared but never applies an edit."""
    record = dict(
        direct=[99, 100],
        question=[95, 100],
        hops=[9, 10],
        changed=[1, 1000],
        unrelated=[0, 1000],
        general_loss=[1, 1000],
    )
    source = tmp_path / "scores"
    source.write_text(json.dumps({"ridge": record}))
    out = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["export", str(source), str(out)])
    plan.main()
    assert json.loads(capsys.readouterr().out)["chosen"] == "ridge"
    assert source.read_text() == json.dumps({"ridge": record})
    assert plan.row("bad", dict(record, changed=[2, 1000]))["failed"] == ["changed"]
