"""Audit option checks: superposition files and the unit the options name."""

import json
from pathlib import Path
from typing import get_args

import click
import pytest

from openinterpretability.core.schemas import SelectionMethod
from openinterpretability.scans.audit_options import (
    CHOSEN,
    check_mock_review,
    mock_review_options,
    read_superposition,
    resolve_unit,
    selection,
    selection_option,
)


def test_mock_review_options_validates_files_and_model_spelling(tmp_path):
    from click.testing import CliRunner

    seen = {}

    @click.command()
    @mock_review_options
    def cmd(mock_probes, mock_reviewer_model):
        seen["probes"] = mock_probes
        seen["model"] = mock_reviewer_model

    probes_file = tmp_path / "round-1.probes.json"
    probes_file.write_text("{}", encoding="utf-8")

    help_res = CliRunner().invoke(cmd, ["--help"])
    assert help_res.exit_code == 0
    help_text = " ".join(help_res.output.split())
    assert "--mock-probes" in help_text
    assert "--mock-reviewer-model" in help_text
    assert "Model of the mock reviewer that wrote" in help_text
    assert "Records usage only; never copied into the submission" in help_text

    ok = CliRunner().invoke(
        cmd,
        ["--mock-probes", str(probes_file), "--mock-reviewer-model", "external/claude-haiku-5-5"],
    )
    assert ok.exit_code == 0, ok.output
    assert seen == {"probes": (probes_file,), "model": "external/claude-haiku-5-5"}

    # Passing a directory to --mock-probes is rejected (dir_okay=False).
    bad_dir = CliRunner().invoke(cmd, ["--mock-probes", str(tmp_path)])
    assert bad_dir.exit_code == 2 and "is a directory" in bad_dir.output

    # Bad external model spelling is rejected by recorded_model_option callback.
    bad_model = CliRunner().invoke(cmd, ["--mock-reviewer-model", "external/claude-haiku-5-5[1m]"])
    assert bad_model.exit_code == 2 and "spell it external/claude-haiku-5-5" in bad_model.output


def test_a_superposition_file_without_a_layer_is_a_bad_parameter(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"model": "m/x"}))
    with pytest.raises(click.BadParameter, match="layer") as caught:
        read_superposition(path, "neuron")
    assert caught.value.param_hint == "--superposition"


def test_head_needs_the_head_unit():
    with pytest.raises(click.UsageError, match="--head needs --unit head"):
        resolve_unit("feature", None, None, 3, None, None)


def test_feature_and_dictionary_need_the_feature_unit():
    with pytest.raises(click.UsageError, match="--feature and --dictionary need --unit feature"):
        resolve_unit("head", None, None, None, 7, None)


def test_options_imply_the_unit_when_none_is_given():
    assert resolve_unit(None, None, None, 2, None, None) == "head"
    assert resolve_unit(None, None, None, None, 4, "d") == "feature"
    assert resolve_unit(None, 5, "positive", None, None, None) == "neuron"


def test_check_mock_review_rejects_mismatched_or_missing_evidence():
    probes = (Path("round-1.probes.json"),)
    with pytest.raises(
        click.UsageError, match=r"^--mock-probes and --mock-reviewer-model go together\.$"
    ):
        check_mock_review(probes, None, Path("ev.json"))
    with pytest.raises(
        click.UsageError,
        match=r"^--mock-probes and --mock-reviewer-model need --evidence and --hypothesis\.$",
    ):
        check_mock_review(probes, "external/test", None)


def test_selection_option_matches_schema_and_accepts_random():
    from click.testing import CliRunner

    assert set(CHOSEN) == set(get_args(SelectionMethod))
    seen = []

    @click.command()
    @selection_option
    def cmd(selection):
        seen.append(selection)

    runner = CliRunner()
    help_res = runner.invoke(cmd, ["--help"])
    assert help_res.exit_code == 0
    help_text = " ".join(help_res.output.split())
    assert "--selection" in help_text
    assert "queued random priority units pass random" in help_text

    for value in ("manual", "attribution", "steered", "random"):
        res = runner.invoke(cmd, ["--selection", value])
        assert res.exit_code == 0, res.output
    assert seen == ["manual", "attribution", "steered", "random"]
    assert selection(False, "random") == "random"

    bad = runner.invoke(cmd, ["--selection", "bogus"])
    assert bad.exit_code == 2 and "'bogus' is not one of" in bad.output


def test_audit_cli_accepts_selection_random_for_queued_priority_unit(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openinterpretability.cli import cli
    from openinterpretability.cli.auditing import cli_evidence

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text": "hello world"}\n', encoding="utf-8")
    seen = []

    def fake_scan_or_record(request, *_args, **_kwargs):
        seen.append(request)
        raise SystemExit(0)

    monkeypatch.setattr(cli_evidence, "scan_or_record", fake_scan_or_record)
    res = CliRunner().invoke(
        cli,
        [
            "audit",
            "--model",
            "stanford-crfm/arwen-gpt2-medium-x21",
            "--layer",
            "4",
            "--neuron",
            "2138",
            "--pole",
            "negative",
            "--selection",
            "random",
            "--corpus",
            str(corpus),
            "--evidence-out",
            str(tmp_path / "ev.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(seen) == 1
    assert seen[0].selection == "random" and seen[0].random_pick is False
    assert selection(seen[0].random_pick, seen[0].selection) == "random"


@pytest.mark.parametrize(
    ("random_pick", "chosen", "expect_draws"),
    [
        (False, "random", True),
        (True, None, True),
        (False, "attribution", False),
        (False, None, False),
    ],
)
def test_scan_or_record_routes_unauditable_draw_by_selection_and_passes_check(
    tmp_path, monkeypatch, random_pick, chosen, expect_draws
):
    from datetime import UTC, datetime

    from openinterpretability import cli
    from openinterpretability.checking.checks import check_registry
    from openinterpretability.cli.auditing import cli_evidence
    from openinterpretability.core.analysis.draws import UnauditableDraw, draw_files, stop_files
    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.core.schemas import ExperimentProvenance
    from openinterpretability.scans.evidence import ScanRequest, Unauditable

    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    ident = NeuronIdentifier(
        model_name="stanford-crfm/arwen-gpt2-medium-x21", layer=11, neuron_idx=1962, pole="negative"
    )
    prov = ExperimentProvenance(
        dtype="float32",
        corpus="c",
        n_snippets=1,
        tokens_scanned=10,
        selection=selection(random_pick, chosen),
        harness_version="0.8.0",
    )
    stop_draw = UnauditableDraw(
        identifier=ident,
        outcome="default_on",
        active_share=0.95,
        provenance=prov,
        timestamp=datetime(2026, 12, 15, 10, 17, 25, tzinfo=UTC),
    )

    load_calls = []
    cache_calls = []

    def fake_load(model_name, device, dtype, revision, attn):
        load_calls.append((model_name, device, dtype, revision, attn))
        return object()

    def fake_cache(enabled):
        cache_calls.append(enabled)

    monkeypatch.setattr(cli, "_load_runner", fake_load)
    monkeypatch.setattr(cli_evidence, "open_scan_cache", fake_cache)

    def fail_scan(_runner, _request, _cache):
        raise Unauditable("default-on", stop_draw)

    monkeypatch.setattr(cli_evidence, "scan_evidence", fail_scan)

    req = ScanRequest(
        model_name=ident.model_name,
        layer=ident.layer,
        neuron=ident.neuron_idx,
        pole=ident.pole,
        random_pick=random_pick,
        selection=chosen,
        dtype="float32",
        corpus=None,
    )
    with pytest.raises(Unauditable, match="default-on"):
        cli_evidence.scan_or_record(req, True, wiki_dir, "cpu")

    assert load_calls == [(ident.model_name, "cpu", "float32", None, None)]
    assert cache_calls == [True]

    draws = list(draw_files(wiki_dir))
    stops = list(stop_files(wiki_dir))
    if expect_draws:
        assert len(draws) == 1 and stops == []
    else:
        assert draws == [] and len(stops) == 1 and stops[0].with_suffix(".md").exists()

    report = check_registry(wiki_dir)
    assert report.ok, report.errors


def test_scan_or_record_loads_head_with_eager_attention(tmp_path, monkeypatch):
    from openinterpretability import cli
    from openinterpretability.cli.auditing import cli_evidence
    from openinterpretability.scans import near_misses
    from openinterpretability.scans.evidence import ScanRequest

    load_calls = []
    cache_calls = []

    def fake_load(model_name, device, dtype, revision, attn):
        load_calls.append((model_name, device, dtype, revision, attn))
        return "runner"

    monkeypatch.setattr(cli, "_load_runner", fake_load)
    monkeypatch.setattr(cli_evidence, "open_scan_cache", cache_calls.append)
    monkeypatch.setattr(cli_evidence, "scan_evidence", lambda *_a: "ev")
    monkeypatch.setattr(near_misses, "with_near_misses", lambda _r, _req, ev: ev)

    req = ScanRequest(
        model_name="org/m", unit="head", layer=0, head=1, dtype="float32", corpus=None
    )
    assert cli_evidence.scan_or_record(req, False, tmp_path, "cpu") == ("runner", "ev")
    assert load_calls == [("org/m", "cpu", "float32", None, "eager")]
    assert cache_calls == [False]
