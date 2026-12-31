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

# The repository's root, from git. mutmut runs the tests from a copy in mutants/, and the
# copy has no wiki/experiments (#14372). The root holds the record in both runs.
ROOT = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)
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

    import openinterpretability.scans.evidence as evidence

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


def test_pooled_scan_takes_the_largest_scale_and_the_lowest_seed_on_a_tie():
    assert cs.pooled_scan({0: 2.0, 1: 3.0, 2: 3.0}) == 1
    assert cs.pooled_scan({0: 3.0, 1: 3.0}) == 0


def _pooled(tmp_path, monkeypatch, rescan_scales, other_rows=True):
    import transformers

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    calls = []

    def judge_with(record, scale, histogram, confounds, tokenizer):
        calls.append((scale, histogram, confounds))
        return {"status": "VERIFIED", "failed_gates": [], "balanced_accuracy": 1.0}

    monkeypatch.setattr(cs, "judge_with", judge_with)
    record = json.loads((ROOT / RECORD).read_text())["submission"]
    scans = tmp_path / "scans"
    scans.mkdir()
    hist = {"bin_edges": [0.0, 1.0, 2.0], "counts": [5, 1]}
    for seed, scale in rescan_scales.items():
        scan = {"top_examples": [{"max_activation": scale}], "activation_histogram": hist}
        if seed == 1:
            scan["confounds"] = {**record["confounds"], "token_r2": 0.5}
        cs._scan_path(scans, RECORD, seed).write_text(json.dumps(scan))
    sample, other, out = tmp_path / "s.json", tmp_path / "o.jsonl", tmp_path / "rows.jsonl"
    sample.write_text(json.dumps([RECORD, "wiki/no-scan.json"]))
    fine = {"status": "NEEDS_REVISION", "failed_gates": ["sensitivity"], "balanced_accuracy": 0.7}
    rows = [{"record": RECORD, "other_scale": 9.0, "other_corpus": fine}] if other_rows else []
    other.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = ["pooled", "--sample", str(sample), "--scans", str(scans), "--other", str(other)]
    seeds = [a for seed in rescan_scales for a in ("--seeds", str(seed))]
    result = CliRunner().invoke(cs.cli, [*args, *seeds, "--out", str(out)])
    assert result.exit_code == 0, result.output
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    (call,) = calls
    return record, row, call, fine


def test_pooled_judges_with_the_rescan_that_holds_the_maximum(tmp_path, monkeypatch):
    stored = json.loads((ROOT / RECORD).read_text())["submission"]["max_activation"]
    record, row, call, fine = _pooled(tmp_path, monkeypatch, {1: stored * 2, 2: stored})
    assert row["pooled_scale"] > row["scale"]
    assert call[0] == stored * 2 and call[1].counts == [5, 1] and call[2].token_r2 == 0.5
    assert row["pooled_seed"] == 1 and row["seeds"] == [0, 1, 2]
    assert row["pooled_scale"] == round(stored * 2, 6) and row["pooled"]["status"] == "VERIFIED"
    assert row["other_scale"] == 9.0 and row["other_corpus"] == fine


def test_pooled_keeps_the_stored_scan_on_a_tie_and_without_another_corpus(tmp_path, monkeypatch):
    stored = json.loads((ROOT / RECORD).read_text())["submission"]["max_activation"]
    record, row, call, _ = _pooled(tmp_path, monkeypatch, {2: stored}, other_rows=False)
    assert row["pooled_seed"] == 0 and call[0] == stored
    assert call[1].counts == record["activation_histogram"]["counts"]
    assert call[2].token_r2 == record["confounds"]["token_r2"]
    assert "other_scale" not in row and "other_corpus" not in row
