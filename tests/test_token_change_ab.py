"""The TokenChange A/B runner and reader (scripts/token_change_ab.py, #7334)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "token_change_ab", ROOT / "scripts" / "token_change_ab.py"
)
ab = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ab)

LINE = "Tokens whose mean logit changes most when this pole is steered up. Rise: 'x'.\n"


EVIDENCE = {
    "token_change": {"promoted": [" Ltd", "Company", "£"]},
    "vocabulary_lens": {"jacobian_promoted": [" Company"]},
}


def _record(status, spec=0.9, sens=1.0, scores=None, effect=None):
    """A record with only the fields that the reader uses."""
    gates = {"specificity": spec >= 0.8, "sensitivity": True}
    return {
        "submission": {"natural_language_explanation": f"claim {status}", "output_effect": effect},
        "verdict": {
            "status": status,
            "metrics": {"specificity": spec, "sensitivity": sens, "gates": gates},
            "explanation_scores": scores,
        },
    }


class FakeRun:
    """Stands in for ``sh``: records each command and writes what the real one would."""

    def __init__(self, scan_writes: bool = True):
        self.calls: list[list[str]] = []
        self.scan_writes = scan_writes

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        if "--evidence-out" in args and self.scan_writes:
            ev = Path(args[args.index("--evidence-out") + 1])
            ev.write_text("{}")
            ev.with_suffix(".prompt.md").write_text(
                f"head\n{LINE}write to `{ev.parent}/ev.hypothesis.json`\n"
            )
        if "--check-probes" in args:
            probes = Path(args[args.index("--check-probes") + 1])
            probes.with_name("review.check.prompt.md").write_text("check")
        if "ask" in args:
            return (
                "model: external/claude-haiku-5-5\n"
                if "haiku" in args
                else "model: external/deepseek-flash\n"
            )
        return ""


def test_studied_units_reads_positive_records_and_stops(tmp_path):
    slug = "EleutherAI--pythia-70m"
    (tmp_path / "experiments" / slug / "L2" / "N5-positive").mkdir(parents=True)
    (tmp_path / "experiments" / slug / "L2" / "N6-negative").mkdir(parents=True)
    (tmp_path / "stops" / slug / "L3" / "N7-positive").mkdir(parents=True)
    assert ab.studied_units(tmp_path, slug) == {(2, 5), (3, 7)}


def test_draw_units_is_seeded_and_unique():
    units = ab.draw_units(set(), 6, 2048)
    assert units == ab.draw_units(set(), 6, 2048)
    assert len(set(units)) == ab.UNITS


def test_cut_token_change_refuses_two_paragraphs():
    with pytest.raises(ValueError, match="found 2"):
        ab.cut_token_change(LINE + LINE)


def test_asked_model_refuses_output_with_no_model():
    with pytest.raises(ValueError, match="no model"):
        ab.asked_model("done\n")


def test_sh_returns_stdout_and_raises_on_failure():
    assert ab.sh(["echo", "hi"]) == "hi\n"
    with pytest.raises(subprocess.CalledProcessError):
        ab.sh(["false"])


def test_run_unit_runs_both_arms_on_one_scan(tmp_path):
    run = FakeRun()
    ab.run_unit(tmp_path, 1, 2, Path("c.jsonl"), run)
    unit = tmp_path / "L1-N2"
    assert sum("--evidence-out" in c for c in run.calls) == 1
    on, off = (unit / arm / "ev.prompt.md" for arm in ab.ARMS)
    assert LINE in on.read_text() and LINE not in off.read_text()
    assert f"{unit}/off/ev.hypothesis.json" in off.read_text()
    assert json.loads((unit / "on" / "models.json").read_text()) == {
        "proposer": "external/deepseek-flash",
        "reviewer": "external/claude-haiku-5-5",
    }
    reviews = [c for c in run.calls if "--explanation-scores" in c]
    assert len(reviews) == 2 and all("--wiki-dir" in c for c in reviews)
    asks = [c for c in run.calls if "ask" in c]
    assert sum(str(unit / "on" / "review.check.prompt.md") in c for c in asks) == 1


def test_run_unit_skips_finished_agents(tmp_path):
    run = FakeRun()
    ab.run_unit(tmp_path, 1, 2, Path("c.jsonl"), run)
    again = FakeRun()
    ab.run_unit(tmp_path, 1, 2, Path("c.jsonl"), again)
    assert not [c for c in again.calls if "ask" in c or "--evidence-out" in c]
    assert sum("--explanation-scores" in c for c in again.calls) == 2


def test_run_unit_stops_after_a_scan_that_wrote_no_prompt(tmp_path):
    run = FakeRun(scan_writes=False)
    ab.run_unit(tmp_path, 1, 2, Path("c.jsonl"), run)
    assert len(run.calls) == 1


def test_arm_row_reads_failed_gates_and_scores():
    scores = {"detection": {"balanced_accuracy": 0.7}, "fuzzing": {"balanced_accuracy": 0.6}}
    row = ab.arm_row(_record("NEEDS_REVISION", spec=0.5, scores=scores), EVIDENCE)
    assert row["failed_gates"] == ["specificity"]
    assert (row["detection"], row["fuzzing"]) == (0.7, 0.6)
    assert ab.arm_row(_record("VERIFIED"), EVIDENCE)["detection"] is None


def test_arm_row_counts_cited_token_change_tokens_apart_from_the_lens():
    row = ab.arm_row(_record("VERIFIED", effect="It promotes Ltd and Company."), EVIDENCE)
    assert (row["token_change_cited"], row["token_change_new"]) == (2, 1)
    bare = ab.arm_row(_record("VERIFIED"), {})
    assert (bare["token_change_cited"], bare["token_change_new"]) == (0, 0)


def test_summarise_rows_counts_both_discordant_sides():
    v, r = (
        {"status": "VERIFIED", "specificity": None, "sensitivity": 1.0},
        {"status": "REJECTED", "specificity": 0.5, "sensitivity": 0.5},
    )
    s = ab.summarise_rows([{"on": v, "off": r}, {"on": r, "off": v}, {"on": v, "off": v}])
    assert s["verified"] == {"on": 2, "off": 2}
    assert s["discordant"] == {"on_only": 1, "off_only": 1}
    # Every specificity pair has a None, so it has no mean.
    assert s["mean_difference"]["specificity"] is None
    assert s["mean_difference"]["sensitivity"] == 0.0
    assert s["mean_difference"]["detection"] is None
    assert ab.summarise_rows([])["mean_difference"]["specificity"] is None


def test_summarise_writes_rows_and_stops(tmp_path):
    root = tmp_path / "ab"
    for name, statuses in {"L1-N2": ("VERIFIED", "REJECTED"), "L3-N4": ("VERIFIED", None)}.items():
        (root / name).mkdir(parents=True)
        (root / name / "ev.prompt.md").write_text("p")
        (root / name / "ev.json").write_text(json.dumps(EVIDENCE))
        for arm, status in zip(ab.ARMS, statuses, strict=True):
            (root / name / arm).mkdir()
            if status:
                (root / name / arm / "record.json").write_text(json.dumps(_record(status)))
    (root / "L5-N6").mkdir()
    out = tmp_path / "s.json"
    result = CliRunner().invoke(ab.cli, ["summarise", "--root", str(root), "--out", str(out)])
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text())
    assert [r["unit"] for r in data["rows"]] == ["L1-N2"]
    assert data["summary"]["stops"] == ["L5-N6"]


def test_run_reports_each_unit(tmp_path, monkeypatch):
    seen = []

    def fake_unit(root, layer, neuron, corpus):
        seen.append((layer, neuron))
        if len(seen) == 1:
            raise subprocess.CalledProcessError(1, ["x"], stderr="boom")

    monkeypatch.setattr(ab, "run_unit", fake_unit)
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("")
    args = [
        "run",
        "--root",
        str(tmp_path),
        "--corpus",
        str(corpus),
        "--wiki",
        str(tmp_path),
        "--parallel",
        "1",
    ]
    result = CliRunner().invoke(ab.cli, args)
    assert result.exit_code == 0
    assert len(seen) == ab.UNITS
    assert "failed" in result.output and "done" in result.output
