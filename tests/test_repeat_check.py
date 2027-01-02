"""The audit refuses a hypothesis that repeats a REJECTED one on its unit (repeat_check.py)."""

from types import SimpleNamespace

import click
import pytest

import openinterpretability.cli  # noqa: F401  (cli_submission imports from it)
from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.cli.auditing.cli_submission import refuse_repeat
from openinterpretability.harness.explanation_scores import DEFAULT_EMBEDDING_MODEL
from openinterpretability.loops.repeat_check import REPEAT_THRESHOLD, Repeat, find_repeat
from tests.test_revision import _attempt, _wiki

SIMILARITIES = "openinterpretability.loops.repeat_check.embedding_similarities"


def _cosines(table):
    """A stand-in encoder: the cosine of each text is ``table[text]``, else 0."""
    calls = []

    def similarities(model_name, query, texts):
        assert model_name == DEFAULT_EMBEDDING_MODEL
        calls.append((query, list(texts)))
        return [table.get(t, 0.0) for t in texts]

    return similarities, calls


def _unit(record, tmp_path):
    attempts = [
        _attempt(record, "Idea A.", 1, "REJECTED"),
        _attempt(record, "Idea B.", 2, "REJECTED"),
        _attempt(record, "Idea C.", 3, "NEEDS_REVISION"),
        _attempt(record, "Idea D.", 4, "VERIFIED"),
    ]
    return attempts, _wiki(tmp_path / "wiki", attempts)


def test_the_closest_rejected_attempt_at_the_threshold_is_a_repeat(record, tmp_path, monkeypatch):
    attempts, wiki = _unit(record, tmp_path)
    table = {"Idea A.": REPEAT_THRESHOLD, "Idea B.": 0.95, "Idea C.": 1.0, "Idea D.": 1.0}
    similarities, calls = _cosines(table)
    monkeypatch.setattr(SIMILARITIES, similarities)
    slug = record.submission.identifier.slug
    repeat = find_repeat("New idea.", slug, wiki)
    assert repeat == Repeat(experiment_id(attempts[1]), 0.95)
    # Only the REJECTED attempts are compared, newest first.
    assert calls == [("New idea.", ["Idea B.", "Idea A."])]
    table["Idea B."] = 0.0
    assert find_repeat("New idea.", slug, wiki) == Repeat(experiment_id(attempts[0]), 0.9)


def test_a_cosine_below_the_threshold_is_not_a_repeat(record, tmp_path, monkeypatch):
    _, wiki = _unit(record, tmp_path)
    similarities, _ = _cosines({"Idea A.": REPEAT_THRESHOLD - 1e-6, "Idea C.": 1.0})
    monkeypatch.setattr(SIMILARITIES, similarities)
    assert find_repeat("New idea.", record.submission.identifier.slug, wiki) is None


def test_a_unit_with_no_rejected_attempt_loads_no_encoder(record, tmp_path, monkeypatch):
    wiki = _wiki(tmp_path / "wiki", [_attempt(record, "Idea C.", 1, "NEEDS_REVISION")])
    similarities, calls = _cosines({})
    monkeypatch.setattr(SIMILARITIES, similarities)
    assert find_repeat("Idea C.", record.submission.identifier.slug, wiki) is None
    assert find_repeat("Idea C.", "no/such/unit", tmp_path / "empty") is None
    assert calls == []


def test_a_revision_of_a_needs_revision_record_is_not_checked(record, tmp_path, monkeypatch):
    attempts, wiki = _unit(record, tmp_path)
    similarities, calls = _cosines({"Idea A.": 1.0})
    monkeypatch.setattr(SIMILARITIES, similarities)
    slug = record.submission.identifier.slug
    assert find_repeat("Idea A.", slug, wiki, superseded=attempts[2]) is None
    assert calls == []
    # A revision of a REJECTED record is checked.
    assert find_repeat("Idea A.", slug, wiki, superseded=attempts[1]).cosine == 1.0


def test_the_audit_refuses_a_repeat_and_names_it(record, tmp_path, monkeypatch):
    attempts, wiki = _unit(record, tmp_path)
    similarities, calls = _cosines({"Idea A.": 0.97})
    monkeypatch.setattr(SIMILARITIES, similarities)
    slug = record.submission.identifier.slug
    with pytest.raises(click.ClickException) as caught:
        refuse_repeat("Idea A, again.", slug, wiki, None)
    assert calls[0][0] == "Idea A, again."
    assert caught.value.message == (
        f"This hypothesis repeats the REJECTED experiment {experiment_id(attempts[0])} on "
        f"{slug} (cosine 0.970). Write a hypothesis that addresses why that one failed, not "
        "the same idea again."
    )
    # A revision of a NEEDS_REVISION record is let through.
    refuse_repeat("Idea A, again.", slug, wiki, attempts[2])


def test_without_a_wiki_or_an_encoder_the_audit_goes_on(record, tmp_path, monkeypatch, capsys):
    _, wiki = _unit(record, tmp_path)
    slug = record.submission.identifier.slug

    def offline(model_name, query, texts):
        raise OSError("no cached encoder")

    monkeypatch.setattr(SIMILARITIES, offline)
    checked = []
    monkeypatch.setattr(
        "openinterpretability.loops.repeat_check.find_repeat", lambda *a: checked.append(a)
    )
    refuse_repeat("Idea A.", slug, "", None)  # the wiki is skipped: no records to compare
    assert checked == [] and capsys.readouterr().err == ""
    monkeypatch.undo()
    monkeypatch.setattr(SIMILARITIES, offline)
    refuse_repeat("Idea A.", slug, wiki, None)
    assert "Skipping the repeat check: no cached encoder" in capsys.readouterr().err


def _audit(tmp_path, monkeypatch, toy_runner, *extra):
    """Run a one-step audit of the toy unit, with a proposer that always gives one draft."""
    from click.testing import CliRunner

    from openinterpretability.agents.proposer import (
        CounterfactualDraft,
        HypothesisDraft,
        ProposerAgent,
    )
    from openinterpretability.cli import cli
    from tests.test_agents import TEXTS

    toy_runner.model.config = SimpleNamespace()
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus.txt").write_text("\n".join(TEXTS))
    draft = HypothesisDraft(
        explanation="Fires on repeated letters.",
        activating_tokens=["a"],
        mechanism="retrospective",
        output_effect="Writes more repeated letters.",
        counterfactuals=[
            CounterfactualDraft(
                base_prompt=b, counterfactual_prompt=c, expected_delta=0.5, rationale="r"
            )
            for b, c in [("aaaa", "abcd"), ("zzzz", "zyxw"), ("bbbb", "bcde")]
        ],
    )
    monkeypatch.setattr(ProposerAgent, "propose", lambda self, *a, **k: draft)
    args = ["audit", "--model", "toy", "--layer", "1", "--neuron", "2", "--corpus", "corpus.txt",
            "--agent-model", "openai/gpt-test", "--out", "sub.json", *extra]  # fmt: skip
    return CliRunner().invoke(cli, args)


def test_the_audit_command_writes_no_submission_for_a_repeat(
    record, tmp_path, monkeypatch, toy_runner
):
    from openinterpretability.core.schemas import NeuronAuditSubmission

    first = _audit(tmp_path, monkeypatch, toy_runner)
    assert first.exit_code == 0, first.output
    ident = NeuronAuditSubmission.model_validate_json((tmp_path / "sub.json").read_text())
    (tmp_path / "sub.json").unlink()
    sub = record.submission.model_copy(update={"identifier": ident.identifier})
    rejected = _attempt(record.model_copy(update={"submission": sub}), "Fires on repeats.", 1)
    _wiki(tmp_path / "wiki", [rejected])
    monkeypatch.setattr(SIMILARITIES, _cosines({"Fires on repeats.": 0.99})[0])
    refused = _audit(tmp_path, monkeypatch, toy_runner, "--wiki-dir", "wiki")
    assert refused.exit_code == 1
    assert f"repeats the REJECTED experiment {experiment_id(rejected)}" in refused.output
    assert not (tmp_path / "sub.json").exists()
