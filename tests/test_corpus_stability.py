"""The sample seed of the corpus rescans (scripts/corpus_stability.py, #3682)."""

import importlib.util
import json
import subprocess
from pathlib import Path

from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
_SPEC = importlib.util.spec_from_file_location("corpus_stability", _SCRIPTS / "corpus_stability.py")
cs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cs)

ROOT = Path(__file__).parents[1]
RECORD = "wiki/experiments/openai-community--gpt2/L6/N76-positive/20261102T015533Z.json"


def test_scan_path_names_the_seed_only_when_given():
    assert cs._scan_path(Path("s"), "wiki/a.json") == Path("s/wiki--a.json.ev.json")
    assert cs._scan_path(Path("s"), "wiki/a.json", 0) == Path("s/wiki--a.json.seed0.ev.json")


def _rescan(tmp_path, monkeypatch, *seed):
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(cs.subprocess, "run", run)
    monkeypatch.chdir(ROOT)
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps([RECORD]))
    args = ["rescan", "--sample", str(sample), "--corpus", str(sample)]
    result = CliRunner().invoke(cs.cli, [*args, "--scans", str(tmp_path / "scans"), *seed])
    assert result.exit_code == 0, result.output
    (command,) = calls
    return command


def test_rescan_passes_the_sample_seed_and_writes_a_file_per_seed(tmp_path, monkeypatch):
    command = _rescan(tmp_path, monkeypatch, "--sample-seed", "3")
    i = command.index("--sample-seed")
    assert command[i + 1] == "3"
    assert command[-1] == str(cs._scan_path(tmp_path / "scans", RECORD, 3))


def test_rescan_without_a_seed_keeps_audits_default(tmp_path, monkeypatch):
    command = _rescan(tmp_path, monkeypatch)
    assert "--sample-seed" not in command
    assert command[-1] == str(cs._scan_path(tmp_path / "scans", RECORD))


def test_judge_reads_the_seeds_scan_and_records_the_seed(tmp_path, monkeypatch):
    import transformers

    import openinterpretability.evidence as evidence

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(evidence, "read_corpus", lambda path: ([], "", "sha", None))
    scales = []

    def judge_with(record, scale, histogram, confounds, tokenizer):
        scales.append(scale)
        return {"status": record.verdict.status, "failed_gates": [], "balanced_accuracy": 1.0}

    monkeypatch.setattr(cs, "judge_with", judge_with)
    record = json.loads((ROOT / RECORD).read_text())["submission"]
    scans = tmp_path / "scans"
    scans.mkdir()
    scan = {"top_examples": [{"max_activation": 2.5}, {"max_activation": 7.0}],
            "activation_histogram": record["activation_histogram"]}  # fmt: skip
    cs._scan_path(scans, RECORD, 2).write_text(json.dumps(scan))
    sample, out = tmp_path / "sample.json", tmp_path / "rows.jsonl"
    sample.write_text(json.dumps([RECORD, "wiki/no-scan.json"]))
    args = ["judge", "--sample", str(sample), "--scans", str(scans), "--corpus", str(sample)]
    result = CliRunner().invoke(cs.cli, [*args, "--out", str(out), "--sample-seed", "2"])
    assert result.exit_code == 0, result.output
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["sample_seed"] == 2 and row["other_scale"] == 7.0 and row["control_ok"]
    assert scales == [record["max_activation"], 7.0]
