"""Audit option checks: superposition files and the unit the options name."""

import json
from pathlib import Path

import click
import pytest

from openinterpretability.audit_options import (
    check_mock_review,
    mock_review_options,
    read_superposition,
    resolve_unit,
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
