"""The untrained-model null's plan helpers (scripts/untrained_null.py, #3202, #3794)."""

import json
import sys
from pathlib import Path

from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import untrained_null as un  # noqa: E402


def test_init_seed_reads_the_plan_and_defaults_to_the_first_run():
    assert un.init_seed({"init_seed": 1}) == 1
    # A plan from #3202 has no init_seed: its untrained arm used INIT_SEED.
    assert un.init_seed({"units": []}) == un.INIT_SEED == 0


def test_study_plan_is_named_by_the_study_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(un, "cache_base", lambda: tmp_path / "cache")
    unit_dir = tmp_path / "exchange" / "p3794" / "u07"
    assert un.study_plan(unit_dir) == tmp_path / "cache" / "p3794" / "plan.json"


def test_plan_writes_the_init_seed(tmp_path):
    out = tmp_path / "plan.json"
    args = ["plan", "--pairs", "3", "--seed", "3794", "--init-seed", "1"]
    args += ["--work-dir", "exchange/p3794", "--out", str(out)]
    result = CliRunner().invoke(un.cli, args)
    assert result.exit_code == 0, result.output
    plan = json.loads(out.read_text())
    assert plan["seed"] == 3794 and plan["init_seed"] == 1
    assert len(plan["units"]) == 6  # each pair once per arm
    assert {u["arm"] for u in plan["units"]} == set(un.ARMS)
    assert all(u["dir"].startswith("exchange/p3794/u") for u in plan["units"])


def test_plan_defaults_to_the_first_runs_init_seed(tmp_path):
    out = tmp_path / "plan.json"
    result = CliRunner().invoke(un.cli, ["plan", "--pairs", "2", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["init_seed"] == un.INIT_SEED


def test_strengths_finds_the_study_plan_without_plan_option(tmp_path, monkeypatch):
    monkeypatch.setattr(un, "cache_base", lambda: tmp_path / "cache")
    unit_dir = tmp_path / "exchange" / "p9" / "u00"
    unit_dir.mkdir(parents=True)
    plan_file = tmp_path / "cache" / "p9" / "plan.json"
    plan_file.parent.mkdir(parents=True)
    unit = {"name": "u00", "arm": "untrained", "dir": str(unit_dir)}
    plan_file.write_text(json.dumps({"init_seed": 5, "units": [unit]}))
    calls = []
    monkeypatch.setattr(un, "runner", lambda *a: calls.append(a) or "run")
    monkeypatch.setattr(un, "print_strengths", lambda d, t, run: calls.append((d, t, run)))
    result = CliRunner().invoke(un.cli, ["strengths", str(unit_dir), "a text"])
    assert result.exit_code == 0, result.output
    assert calls == [("untrained", "cpu", 5), (unit_dir, ("a text",), "run")]


def test_strengths_reads_a_named_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(un, "cache_base", lambda: tmp_path / "no-cache")
    unit_dir = tmp_path / "exchange" / "p9" / "u00"
    unit_dir.mkdir(parents=True)
    plan_file = tmp_path / "plan.json"
    unit = {"name": "u00", "arm": "trained", "dir": str(unit_dir)}
    plan_file.write_text(json.dumps({"units": [unit]}))  # a #3202 plan: no init_seed
    calls = []
    monkeypatch.setattr(un, "runner", lambda *a: calls.append(a) or "run")
    monkeypatch.setattr(un, "print_strengths", lambda d, t, run: None)
    args = ["strengths", str(unit_dir), "a text", "--plan", str(plan_file)]
    result = CliRunner().invoke(un.cli, args)
    assert result.exit_code == 0, result.output
    assert calls == [("trained", "cpu", un.INIT_SEED)]
