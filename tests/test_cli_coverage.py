"""The coverage command (cli_coverage.py)."""

import json
from types import SimpleNamespace

from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import write_experiment_page
from openinterpretability.cli import cli
from tests.test_circuits import at


def test_coverage_appends_a_row_per_layer(tmp_path, monkeypatch, record, toy_runner):
    toy_runner.model.config = SimpleNamespace()
    loads = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda name, device, dtype: loads.append((name, dtype)) or toy_runner,
    )
    verified = at(record, 1, 2)  # L1/N2, VERIFIED
    ident = verified.submission.identifier.model_copy(update={"model_name": "toy"})
    verified = verified.model_copy(
        update={"submission": verified.submission.model_copy(update={"identifier": ident})}
    )
    wiki = tmp_path / "wiki"
    write_experiment_page(verified, wiki)
    corpus = tmp_path / "corpus.jsonl"
    texts = ["abcdefghijklmnopqrstuvwxyz" * 2 + str(i) for i in range(12)]
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    out = tmp_path / "rows" / "coverage.jsonl"
    args = ["coverage", "--model", "toy", "--corpus", str(corpus), "--windows", "2",
            "--window-tokens", "16", "--batch", "2", "--layers", "0,1", "--out", str(out),
            "--wiki-dir", str(wiki), "--device", "cpu"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert loads == [("toy", "float32")]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["layer"] for r in rows] == [0, 1]
    assert [r["verified_poles"] for r in rows] == [0, 1]
    assert rows[0]["model"] == "toy" and rows[0]["windows"] == 2 and rows[0]["seed"] == 0
    assert "recovered" not in rows[0] and "recovered" in rows[1]
    assert "Clean loss " in result.output
    assert "[1/2] L0: 0 VERIFIED poles, recovered — (random 0.000)" in result.output
    share = rows[1]["recovered"]
    shown = "—" if share is None else f"{share:.3f}"
    assert f"[2/2] L1: 1 VERIFIED poles, recovered {shown}" in result.output


def test_coverage_emits_simulation_prompts_then_reads_the_answers(
    tmp_path, monkeypatch, record, toy_runner
):
    toy_runner.model.config = SimpleNamespace()
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner", lambda name, device, dtype: toy_runner
    )
    verified = at(record, 1, 2)  # L1/N2, VERIFIED
    ident = verified.submission.identifier.model_copy(update={"model_name": "toy"})
    verified = verified.model_copy(
        update={"submission": verified.submission.model_copy(update={"identifier": ident})}
    )
    wiki = tmp_path / "wiki"
    write_experiment_page(verified, wiki)
    corpus = tmp_path / "corpus.jsonl"
    texts = ["abcdefghijklmnopqrstuvwxyz" * 2 + str(i) for i in range(12)]
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    sim = tmp_path / "sim"
    base = ["coverage", "--model", "toy", "--corpus", str(corpus), "--windows", "2",
            "--window-tokens", "16", "--batch", "2", "--layers", "0,1",
            "--wiki-dir", str(wiki), "--device", "cpu"]  # fmt: skip
    result = CliRunner().invoke(cli, [*base, "--emit-simulation", str(sim)])
    assert result.exit_code == 0, result.output
    assert "Wrote 1 simulation prompts to" in result.output
    prompt = (sim / "L1-N2-positive.prompt.md").read_text()
    assert verified.submission.natural_language_explanation in prompt
    assert "Text 1:" in prompt and "Text 2:" not in prompt and "[15]" in prompt
    assert "Clean loss" not in result.output  # it stops before it measures
    (sim / "L1-N2-positive.json").write_text(
        json.dumps({"activations": [{"text": 0, "token": 3, "value": 10}]})
    )
    monkeypatch.chdir(tmp_path)  # the default file is relative
    result = CliRunner().invoke(cli, [*base, "--simulation", str(sim)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "docs/analyses/registry-coverage-simulated.jsonl"
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert "loss_kept_simulated" not in rows[0] and "loss_kept_simulated" in rows[1]
    share = rows[1]["recovered_simulated"]
    if share is not None:
        assert "[2/2] L1: 1 VERIFIED poles, recovered" in result.output
        assert f", simulated {share:.3f}" in result.output
    assert ", simulated" not in result.output.splitlines()[1]
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "L1-N2-positive.json").write_text(
        json.dumps({"activations": [{"text": 0, "token": 4, "value": 5}]})
    )
    arms = tmp_path / "docs/analyses/arms.jsonl"
    result = CliRunner().invoke(cli, [*base, "--simulation", str(sim),
                                     "--simulation-extra", str(extra),
                                     "--simulation-typical", "--out", str(arms)])  # fmt: skip
    assert result.exit_code == 0, result.output
    arm_rows = [json.loads(line) for line in arms.read_text().splitlines()]
    assert "recovered_simulated" not in arm_rows[0]
    assert "recovered_simulated" in arm_rows[1]
    assert "recovered_simulated_mean" in arm_rows[1]
    assert "recovered_simulated_typical" in arm_rows[1]
    result = CliRunner().invoke(cli, [*base, "--simulation-extra", str(extra)])
    assert result.exit_code == 2
    assert "--simulation-extra and --simulation-typical need --simulation" in result.output
    result = CliRunner().invoke(cli, [*base, "--simulation-typical"])
    assert result.exit_code == 2
    assert "--simulation-extra and --simulation-typical need --simulation" in result.output


def test_the_progress_line_shows_each_share_it_has():
    from openinterpretability.cli.archive.cli_coverage import report

    assert report({"verified_poles": 0}) == "0 VERIFIED poles, recovered — (random 0.000)"
    row = {"verified_poles": 3, "recovered": 0.5, "recovered_random": None,
           "recovered_simulated": -0.25}  # fmt: skip
    assert report(row) == "3 VERIFIED poles, recovered 0.500 (random 0.000), simulated -0.250"
