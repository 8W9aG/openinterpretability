"""The controlled agent-family comparison runner and report (scripts/agent_family_comparison.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location(
    "agent_family_comparison", ROOT / "scripts" / "agent_family_comparison.py"
)
afc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(afc)


def _record(status="VERIFIED", cost=0.1, gates=None, reviewer="external/deepseek-flash"):
    """A minimal audit record with the fields that the reader uses."""
    return {
        "submission": {
            "provenance": {
                "costs": {
                    "llm_calls": [
                        {"agent": "proposer", "cost_usd": cost, "model": "external/deepseek-flash"}
                    ]
                }
            }
        },
        "verdict": {
            "status": status,
            "reviewer_agent_model": reviewer,
            "confidence_score": 0.9,
            "policy": {"protocol_version": "0.13"},
            "metrics": {
                "balanced_accuracy": 0.9,
                "specificity": 0.9,
                "sensitivity": 0.9,
                "gates": gates or {"specificity": True, "sensitivity": True},
            },
            "explanation_scores": {
                "detection": {"balanced_accuracy": 0.7},
                "fuzzing": {"balanced_accuracy": 0.6},
            },
        },
    }


def _unit(model="EleutherAI/pythia-70m", layer=0, neuron=1, pole="positive"):
    """A manifest unit."""
    return {
        "model": model,
        "slug": f"{model.replace('/', '--')}/L{layer}/N{neuron}-{pole}",
        "layer": layer,
        "neuron": neuron,
        "pole": pole,
    }


def test_asked_model_reads_the_model_line_and_refuses_missing_output():
    assert afc.asked_model("x\nmodel: external/deepseek-flash\n") == "external/deepseek-flash"
    with pytest.raises(ValueError, match="no model"):
        afc.asked_model("done\n")


def test_normalize_replaces_only_the_uv_prefix():
    assert afc.normalize(["uv", "run", "open-interpretability", "ask"]) == [
        *afc.CLI,
        "ask",
    ]
    assert afc.normalize(["echo", "hi"]) == ["echo", "hi"]


def test_studied_neurons_reads_experiments_stops_and_draws(tmp_path):
    slug = "EleutherAI--pythia-70m"
    for kind, layer, neuron in (("experiments", 1, 2), ("stops", 3, 4), ("draws", 5, 6)):
        (tmp_path / kind / slug / f"L{layer}" / f"N{neuron}-positive").mkdir(parents=True)
    assert afc.studied_neurons(tmp_path, slug) == {(1, 2), (3, 4), (5, 6)}


def test_sample_units_is_seeded_live_and_unstudied(tmp_path):
    sweeps = tmp_path / "sweeps"
    sweeps.mkdir()
    for model in afc.MODELS:
        slug = model.replace("/", "--")
        rows = [
            {"model": model, "layer": 0, "neuron": i, "pole": "positive",
             "max_activation": 1.0, "active_share": 0.1 if i % 2 == 0 else 0.9}
            for i in range(10)
        ]  # fmt: skip
        (sweeps / f"{slug}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (
        tmp_path / "wiki" / "experiments" / afc.MODELS[0].replace("/", "--") / "L0" / "N0-positive"
    ).mkdir(parents=True)
    units = afc.sample_units(sweeps, tmp_path / "wiki", seed=7, per_model=2)
    assert len(units) == 4
    assert units == afc.sample_units(sweeps, tmp_path / "wiki", seed=7, per_model=2)
    assert all(unit["active_share"] < 0.5 for unit in units)
    assert not any(unit["model"] == afc.MODELS[0] and unit["neuron"] == 0 for unit in units)
    with pytest.raises(ValueError, match="live unstudied"):
        afc.sample_units(sweeps, tmp_path / "wiki", per_model=99)


def test_run_scan_reuses_evidence_or_records_a_stop(tmp_path):
    class Run:
        def __init__(self, writes):
            self.writes, self.calls = writes, []

        def __call__(self, args):
            self.calls.append(args)
            if "--evidence-out" in args and self.writes:
                out = Path(args[args.index("--evidence-out") + 1])
                out.write_text("{}")
                out.with_suffix(".prompt.md").write_text("prompt")
            return ""

    unit = _unit()
    unit_dir = tmp_path / "u"
    run = Run(True)
    assert afc.run_scan(unit_dir, unit, Path("c.jsonl"), run, "cpu")
    assert sum("--evidence-out" in call for call in run.calls) == 1
    again = Run(True)
    assert afc.run_scan(unit_dir, unit, Path("c.jsonl"), again, "cpu")
    assert again.calls == []
    stopped_dir = tmp_path / "s"
    stop = Run(False)
    assert not afc.run_scan(stopped_dir, unit, Path("c.jsonl"), stop, "cpu")
    assert (stopped_dir / "scan.stop").exists()
    assert not afc.run_scan(stopped_dir, unit, Path("c.jsonl"), Run(True), "cpu")


def test_review_submission_runs_each_step_and_skips_finished(tmp_path):
    folder = tmp_path / "r"
    audit = tmp_path / "submission.json"
    audit.write_text("{}")
    calls = []

    def run(args):
        calls.append(args)
        if "--emit-prompt" in args:
            Path(args[args.index("--emit-prompt") + 1]).write_text("prompt")
        if "--check-probes" in args:
            folder.mkdir(exist_ok=True)
            (folder / "review.check.prompt.md").write_text("check")
        if "--explanation-scores" in args:
            (folder / "record.json").write_text("{}")
        return ""

    def ask(args, runner):
        calls.append(args)
        Path(args[-1]).with_name(
            "review.probes.json" if args[-1].endswith("review.prompt.md") else "review.probes.json"
        ).write_text('{"probes": []}')
        return "external/deepseek-flash"

    afc.review_submission(folder, audit, "deepseek", Path("c.jsonl"), run, ask, "cpu")
    assert sum("--check-probes" in call for call in calls) == 1
    assert sum("--explanation-scores" in call for call in calls) == 1
    assert (folder / "check.done").exists()
    later = []
    afc.review_submission(
        folder, audit, "deepseek", Path("c.jsonl"), lambda a: later.append(a), ask, "cpu"
    )
    assert later == []


def test_run_arm_keeps_evidence_models_and_skips_finished(tmp_path, monkeypatch):
    unit_dir = tmp_path / "u"
    unit_dir.mkdir()
    (unit_dir / "ev.json").write_text("{}")
    (unit_dir / "ev.prompt.md").write_text(f"x {unit_dir}/ev.hypothesis.json y\n")
    calls = []

    class Run:
        def __call__(self, args):
            calls.append(args)
            return ""

    def ask(args, run):
        agent = args[args.index("--agent") + 1]
        if agent == "neuron-proposer":
            Path(args[-1]).with_name("ev.hypothesis.json").write_text("{}")
        return "external/deepseek-flash"

    monkeypatch.setattr(afc, "review_submission", lambda *a, **k: None)
    afc.run_arm(unit_dir, "deepseek", Path("c.jsonl"), Run(), ask, "cpu")
    folder = unit_dir / "deepseek"
    assert (folder / "ev.hypothesis.json").exists()
    assert (folder / "models.json").exists()
    assert any("--evidence" in call for call in calls)
    (folder / "record.json").write_text("{}")
    later = []
    afc.run_arm(unit_dir, "deepseek", Path("c.jsonl"), lambda a: later.append(a), ask, "cpu")
    assert later == []


def test_unit_finished_waits_for_independent_review_of_verified_record(tmp_path):
    unit_dir = tmp_path / "u"
    for arm in afc.FAMILIES:
        (unit_dir / arm).mkdir(parents=True)
    (unit_dir / "deepseek" / "record.json").write_text(json.dumps(_record("VERIFIED")))
    (unit_dir / "groq" / "record.json").write_text(json.dumps(_record("NEEDS_REVISION")))
    assert not afc.unit_finished(unit_dir)
    independent = unit_dir / "deepseek" / "independent-groq"
    independent.mkdir()
    (independent / "record.json").write_text(json.dumps(_record("VERIFIED")))
    assert afc.unit_finished(unit_dir)


def test_record_cost_sums_priced_and_counts_unpriced():
    record = _record(cost=0.2)
    calls = record["submission"]["provenance"]["costs"]["llm_calls"]
    calls.append({"agent": "reviewer", "cost_usd": None})
    assert afc.record_cost(record) == (0.2, 1)


def test_spend_counts_primary_and_independent_records_once(tmp_path):
    for path, cost in (
        (tmp_path / "u" / "deepseek" / "record.json", 0.1),
        (tmp_path / "u" / "deepseek" / "independent-groq" / "record.json", 0.2),
        (tmp_path / "u" / "groq" / "record.json", 0.3),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(_record(cost=cost)))
    assert afc.spend(tmp_path) == pytest.approx(0.6)


def test_mcnemar_exact():
    assert afc.mcnemar_exact(0, 0) == 1.0
    assert afc.mcnemar_exact(0, 6) == pytest.approx(0.03125)


def test_summary_paired_and_durability_rows():
    units = [_unit(neuron=i) for i in range(2)]
    rows = [
        afc.arm_row(units[0], "deepseek", _record("VERIFIED"), _record("VERIFIED")),
        afc.arm_row(units[0], "groq", _record("REJECTED"), None),
        afc.arm_row(units[1], "deepseek", _record("REJECTED"), None),
        afc.arm_row(units[1], "groq", _record("NEEDS_REVISION"), None),
    ]
    family = afc.summary_row("deepseek", rows)
    assert (family["attempts"], family["verified"], family["cost_per_verified_usd"]) == (
        2,
        1,
        pytest.approx(0.2),
    )
    assert afc.summary_row("deepseek", rows, "no/model")["attempts"] == 0
    paired = afc.paired_row(rows)
    assert (paired["pairs"], paired["deepseek_only"], paired["groq_only"]) == (2, 1, 0)
    durability = afc.durability_row(rows)
    assert (durability["primary_verified"], durability["durable"]) == (1, 1)
    assert durability["independent_statuses"] == {"VERIFIED": 1}
    role_rows = afc.role_rows(rows)
    assert {row["role"] for row in role_rows} == {"proposer"}


def test_report_rows_reads_records_and_stops(tmp_path):
    manifest = {"units": [_unit(), _unit(layer=1, neuron=2)], "models": [afc.MODELS[0]]}
    root = tmp_path / "root"
    unit_dir = afc.unit_folder(root, manifest["units"][0])
    unit_dir.mkdir(parents=True)
    (unit_dir / "ev.prompt.md").write_text("prompt")
    for arm, status in (("deepseek", "VERIFIED"), ("groq", "REJECTED")):
        folder = unit_dir / arm
        folder.mkdir()
        (folder / "record.json").write_text(json.dumps(_record(status)))
    independent = unit_dir / "deepseek" / "independent-groq"
    independent.mkdir()
    (independent / "record.json").write_text(json.dumps(_record("VERIFIED")))
    rows = afc.report_rows(manifest, root)
    tables = [row["table"] for row in rows]
    assert tables[0] == "design" and "paired" in tables and "durability" in tables
    design = rows[0]
    assert design["complete_units"] == 1 and design["stops"] == [manifest["units"][1]["slug"]]


def test_cli_sample_and_report_roundtrip(tmp_path):
    sweeps = tmp_path / "sweeps"
    sweeps.mkdir()
    for model in afc.MODELS:
        path = sweeps / f"{model.replace('/', '--')}.jsonl"
        path.write_text(
            "".join(
                json.dumps({"model": model, "layer": 0, "neuron": i, "pole": "positive",
                            "max_activation": 1.0, "active_share": 0.1}) + "\n"
                for i in range(20)
            )
        )  # fmt: skip
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    out = tmp_path / "sample.json"
    result = CliRunner().invoke(
        afc.cli,
        ["sample", "--out", str(out), "--sweeps", str(sweeps), "--wiki", str(wiki)],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads(out.read_text())
    assert len(manifest["units"]) == 2 * afc.UNITS_PER_MODEL
    root = tmp_path / "root"
    root.mkdir()
    report = tmp_path / "results.jsonl"
    result = CliRunner().invoke(
        afc.cli,
        ["report", "--manifest", str(out), "--root", str(root), "--out", str(report)],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text().splitlines()[0])["table"] == "design"


def test_cli_run_reports_failure_and_stops_at_budget(tmp_path, monkeypatch):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"units": [_unit(), _unit(layer=1, neuron=2)]}))
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("")
    seen = []

    def fake_unit(root, unit, corpus, device="auto"):
        seen.append(unit["slug"])
        if len(seen) == 1:
            raise RuntimeError("boom")

    monkeypatch.setattr(afc, "run_unit", fake_unit)
    monkeypatch.setattr(afc, "spend", lambda root: 0.0)
    result = CliRunner().invoke(
        afc.cli,
        [
            "run",
            "--manifest",
            str(manifest),
            "--root",
            str(tmp_path / "r"),
            "--corpus",
            str(corpus),
            "--parallel",
            "1",
        ],
    )
    assert result.exit_code == 0
    assert len(seen) == 2 and "failed" in result.output and "done" in result.output
    monkeypatch.setattr(afc, "spend", lambda root: 99.0)
    seen.clear()
    result = CliRunner().invoke(
        afc.cli,
        [
            "run",
            "--manifest",
            str(manifest),
            "--root",
            str(tmp_path / "r"),
            "--corpus",
            str(corpus),
        ],
    )
    assert result.exit_code == 0 and "budget reached" in result.output and not seen
