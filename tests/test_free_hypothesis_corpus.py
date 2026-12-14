"""Fresh readings of records on two corpora (scripts/free_hypothesis_corpus.py, #3682)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).parents[1]
_SCRIPTS = ROOT / "scripts"
_SPEC = importlib.util.spec_from_file_location(
    "free_hypothesis_corpus", _SCRIPTS / "free_hypothesis_corpus.py"
)
fh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fh)

RECORD = "wiki/experiments/openai-community--gpt2/L6/N76-positive/20261102T015533Z.json"
# RECORD without the fields that these tests don't read. It is a fixture, because mutation
# testing doesn't copy wiki/experiments (mutation_skip).
FIXTURE = ROOT / "tests" / "fixtures" / "gpt2-L6-N76-record.json"


def _invoke(*args):
    result = CliRunner().invoke(fh.cli, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result


def _work(tmp_path, monkeypatch, n=1):
    record = tmp_path / RECORD  # the scripts read the record at its path in the wiki
    record.parent.mkdir(parents=True)
    record.write_bytes(FIXTURE.read_bytes())
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "units.json").write_text(json.dumps({f"u{i:02d}": RECORD for i in range(n)}))
    return work


def _fake_run(monkeypatch, fail=()):
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        code = 1 if any(word in command for word in fail) else 0
        return subprocess.CompletedProcess(command, code, "", "boom")

    monkeypatch.setattr(fh.subprocess, "run", run)
    return calls


def test_first_of_each_cell_keeps_the_sample_order_and_caps_each_cell():
    rows = [
        {"record": "a", "model": "m", "stored": "VERIFIED"},
        {"record": "b", "model": "m", "stored": "VERIFIED"},
        {"record": "c", "model": "n", "stored": "REJECTED"},
        {"record": "d", "model": "m", "stored": "NEEDS_REVISION"},
    ]
    assert fh.first_of_each_cell(rows, 1) == ["a", "c", "d"]
    assert fh.first_of_each_cell(rows, 2) == ["a", "b", "c", "d"]


def test_select_names_the_units_in_order(tmp_path):
    rows = [{"record": f"r{i}", "model": "m", "stored": "VERIFIED"} for i in range(3)]
    sample = tmp_path / "rows.jsonl"
    sample.write_text("".join(json.dumps(r) + "\n" for r in rows))
    work = tmp_path / "work"
    _invoke("select", "--sample", sample, "--work", work, "--per-cell", 2)
    assert json.loads((work / "units.json").read_text()) == {"u00": "r0", "u01": "r1"}


def test_scan_copies_the_records_scan_and_skips_a_done_unit(tmp_path, monkeypatch):
    work = _work(tmp_path, monkeypatch, n=2)
    (work / "u01" / "pile").mkdir(parents=True)
    (work / "u01" / "pile" / "ev.json").write_text("{}")
    calls = _fake_run(monkeypatch)
    _invoke("scan", "--work", work, "--arm", "pile", "--corpus", work / "units.json")
    (command,) = calls
    assert command[command.index("--neuron") + 1] == "76"
    assert command[-2:] == ["--evidence-out", str(work / "u00" / "pile" / "ev.json")]


def test_scan_reports_a_failed_audit(tmp_path, monkeypatch):
    work = _work(tmp_path, monkeypatch)
    _fake_run(monkeypatch, fail=("audit",))
    result = _invoke("scan", "--work", work, "--arm", "fineweb", "--corpus", work / "units.json")
    assert "u00/fineweb: failed: boom" in result.output


def _hypothesis(d: Path, text="fires on X"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "ev.hypothesis.json").write_text(json.dumps({"explanation": text}))


def _submit(work, reviews):
    return _invoke("submit", "--work", work, "--arm", "pile", "--reviews", reviews,
                   "--agent-model", "external/p")  # fmt: skip


def test_submit_audits_then_writes_the_review_prompt_in_the_reviews_directory(
    tmp_path, monkeypatch
):
    work, reviews = _work(tmp_path, monkeypatch, n=3), tmp_path / "exchange"
    _hypothesis(work / "u00" / "pile")
    _hypothesis(work / "u01" / "pile")
    (reviews / "u01-pile").mkdir(parents=True)
    (reviews / "u01-pile" / "review.prompt.md").write_text("done")  # u01 is done
    calls = _fake_run(monkeypatch)  # u02 has no hypothesis yet
    _submit(work, reviews)
    audit, review = calls
    assert audit[audit.index("--agent-model") + 1] == "external/p"
    assert audit[audit.index("--out") + 1] == str(work / "u00" / "pile" / "submission.json")
    assert review[review.index("--n-probes") + 1] == str(fh.N_PROBES)
    assert review[-1] == str(reviews / "u00-pile" / "review.prompt.md")
    assert (reviews / "u00-pile").is_dir()


def test_submit_keeps_an_earlier_submission(tmp_path, monkeypatch):
    work, reviews = _work(tmp_path, monkeypatch), tmp_path / "exchange"
    _hypothesis(work / "u00" / "pile")
    (work / "u00" / "pile" / "submission.json").write_text("{}")
    calls = _fake_run(monkeypatch)
    _submit(work, reviews)
    (review,) = calls
    audit_file = review[review.index("--audit-file") + 1]
    assert audit_file == str(work / "u00" / "pile" / "submission.json")


def test_submit_stops_at_a_failed_audit(tmp_path, monkeypatch):
    work = _work(tmp_path, monkeypatch)
    _hypothesis(work / "u00" / "pile")
    calls = _fake_run(monkeypatch, fail=("audit",))
    result = _submit(work, tmp_path / "exchange")
    assert len(calls) == 1
    assert "u00/pile: failed" in result.output


def _probes(d: Path, review: Path):
    from openinterpretability.agents.reviewer import ProbeSet, probes_from_verdict
    from openinterpretability.core.schemas import AuditRecord

    record = AuditRecord.model_validate_json(FIXTURE.read_bytes())
    d.mkdir(parents=True, exist_ok=True)
    (d / "submission.json").write_text(record.model_dump_json())
    review.mkdir(parents=True, exist_ok=True)
    probes = ProbeSet(probes=probes_from_verdict(record.verdict))
    (review / "review.probes.json").write_text(probes.model_dump_json())
    return record


def test_measure_writes_each_result_once_with_one_runner_per_model(tmp_path, monkeypatch):
    import null_calibration

    import openinterpretability.cli as oi_cli

    work, reviews = _work(tmp_path, monkeypatch, n=3), tmp_path / "exchange"
    record = _probes(work / "u00" / "pile", reviews / "u00-pile")
    _probes(work / "u01" / "pile", reviews / "u01-pile")
    (work / "u01" / "pile" / "result.json").write_text("{}")  # u01 is done; u02 has no probes
    loads, seen = [], []
    monkeypatch.setattr(oi_cli, "_load_runner", lambda m, *_: loads.append(m) or "runner")

    def review_probes(sub, runner, probes, reviewer):
        seen.append((sub.identifier.slug, runner, len(probes), reviewer))
        return {"outcome": "VERIFIED", "gates": {"specificity": True}, "balanced_accuracy": 0.9}

    monkeypatch.setattr(null_calibration, "review_probes", review_probes)
    _invoke("measure", "--work", work, "--arm", "pile", "--reviews", reviews,
            "--agent-model", "external/r")  # fmt: skip
    assert loads == ["openai-community/gpt2"]
    ((slug, runner, n_probes, reviewer),) = seen
    assert (slug, runner, reviewer) == (record.submission.identifier.slug, "runner", "external/r")
    assert n_probes > 0
    result = json.loads((work / "u00" / "pile" / "result.json").read_text())
    assert result["reviewer"] == "external/r"
    assert result["proposer"] == record.submission.submitting_agent_model
    assert json.loads((work / "u01" / "pile" / "result.json").read_text()) == {}


def test_submission_reads_a_bare_submission_and_a_record(tmp_path):
    from openinterpretability.core.schemas import AuditRecord, NeuronAuditSubmission

    record = AuditRecord.model_validate_json(FIXTURE.read_bytes())
    for data in (record.model_dump_json(), record.submission.model_dump_json()):
        path = tmp_path / "submission.json"
        path.write_text(data)
        sub = fh._submission(NeuronAuditSubmission, path)
        assert sub.identifier == record.submission.identifier


def test_disagreement_counts_pairs_that_differ_and_handles_no_pairs():
    result = fh.disagreement([(True, False), (False, False), (True, True), (False, True)])
    assert (result["k"], result["n"], result["rate"]) == (2, 4, 0.5)
    assert 0 < result["ci95"][0] < 0.5 < result["ci95"][1] < 1
    assert fh.disagreement([]) == {"k": 0, "n": 0, "rate": None, "ci95": [0.0, 1.0]}


def test_paired_difference_resamples_units():
    result = fh.paired_difference([True, False, True, False], [False, False, True, False], n=2000)
    assert result["difference"] == 0.25
    low, high = result["ci95"]
    assert low == 0.0 and high == pytest.approx(0.75)


def _row(stored, own, other):
    return {"stored": stored, "pile": {"outcome": own}, "fineweb": {"outcome": other}}


def test_summary_separates_the_corpus_effect_from_a_fresh_readings_noise():
    rows = [
        _row("VERIFIED", "VERIFIED", "NEEDS_REVISION"),  # the corpus changes it
        _row("VERIFIED", "REJECTED", "REJECTED"),  # a fresh reading changes it
        _row("REJECTED", "REJECTED", "REJECTED"),
        _row("NEEDS_REVISION", "REJECTED", "REJECTED"),  # not VERIFIED either way
    ]
    s = fh.summary(rows)
    assert s["units"] == 4
    assert (s["own_vs_other"]["k"], s["own_vs_stored"]["k"], s["other_vs_stored"]["k"]) == (1, 1, 2)
    assert s["corpus_effect"]["difference"] == 0.0
    assert s["verified"] == {"stored": 2, "pile": 1, "fineweb": 0}


def _arm(d: Path, outcome, scale):
    _hypothesis(d, f"{d.name} reading")
    (d / "ev.json").write_text(json.dumps({"top_examples": [{"max_activation": scale}]}))
    gates = {"specificity": outcome == "VERIFIED", "sensitivity": True}
    result = {"outcome": outcome, "gates": gates, "balanced_accuracy": 0.81234,
              "proposer": "external/p", "reviewer": "external/r"}  # fmt: skip
    (d / "result.json").write_text(json.dumps(result))


def test_report_writes_a_row_per_unit_with_both_arms(tmp_path, monkeypatch):
    work = _work(tmp_path, monkeypatch, n=2)
    _arm(work / "u00" / "pile", "VERIFIED", 3.0)
    _arm(work / "u00" / "fineweb", "NEEDS_REVISION", 2.5)
    _arm(work / "u01" / "pile", "VERIFIED", 3.0)  # u01 has no fineweb result yet
    out = tmp_path / "rows.jsonl"
    result = _invoke("report", "--work", work, "--out", out)
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["unit"] == "u00" and row["record"] == RECORD
    assert row["pile"] == {"outcome": "VERIFIED", "failed_gates": [], "balanced_accuracy": 0.8123,
                           "scale": 3.0, "hypothesis": "pile reading",
                           "proposer": "external/p", "reviewer": "external/r"}  # fmt: skip
    assert row["fineweb"]["failed_gates"] == ["specificity"]
    assert row["stored_hypothesis"]
    assert json.loads(result.output)["units"] == 1
