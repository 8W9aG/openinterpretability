"""Tests for pre-submission mock-reviewer prompts, measurement and cost recording (#9212)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet
from openinterpretability.cli import cli
from openinterpretability.core import costs
from openinterpretability.core.costs import ExternalUsage, RequestUsage, usage_path
from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.core.schemas import (
    ActivatingExample,
    ExperimentProvenance,
    NeuronAuditSubmission,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.sessions.mock_review import (
    MAX_MOCK_REVIEW_ROUNDS,
    MOCK_REVIEWER_MODEL,
    MOCK_REVIEWER_ROLE,
    MOCK_SUBDIR,
    draft_submission,
    format_mock_review_report,
    load_draft_submission,
    load_mock_probes,
    measure_probes_report,
    record_mock_review_costs,
)

IDENT = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


def _evidence(scale: float = 4.0, *, floor: bool = False, claim: str = "detector") -> ScanEvidence:
    example = ActivatingExample(
        text="zzzz",
        tokens=["z", "z", "z", "z"],
        activations=[scale, scale, scale, scale],
        max_activation=scale,
        max_token_index=0,
    )
    provenance = ExperimentProvenance(
        dtype="float32",
        corpus="test",
        n_snippets=1,
        tokens_scanned=10,
        selection="manual",
        harness_version="test",
    )
    return ScanEvidence(
        identifier=IDENT,
        top_examples=[example],
        first_token_floor=floor,
        provenance=provenance,
        claim=claim,
    )


def _draft(*, edited: bool = True, explanation: str = "Fires on z.") -> HypothesisDraft:
    cf = CounterfactualDraft(
        base_prompt="zzzz",
        counterfactual_prompt="aaaa" if edited else "zzzz",
        expected_delta=0.8 if edited else 0.0,
        rationale="change z to a",
    )
    return HypothesisDraft(
        explanation=explanation,
        activating_tokens=["z"],
        mechanism="retrospective",
        output_effect="Writes more z tokens.",
        counterfactuals=[cf] * 3,
    )


def _probe(text: str, expected_active: bool) -> AdversarialProbe:
    return AdversarialProbe(text=text, rationale="tests claim", expected_active=expected_active)


def _write_probes(path, probes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ProbeSet(probes=probes).model_dump_json(), encoding="utf-8")
    return path


def test_draft_submission_preserves_claim_and_rejects_unedited_pairs():
    from openinterpretability.core.analysis.manifold import ManifoldCheck, ManifoldPole
    from openinterpretability.core.identifiers import HeadIdentifier
    from openinterpretability.core.profiles import HeadProfile

    manifold = ManifoldCheck(
        poles=[ManifoldPole(neuron_idx=2, pole="positive")],
        activating_examples=10,
        activating_explained_variance=[0.8, 0.2],
        participation_ratio=1.5,
        families=[],
    )
    ev = _evidence(claim="inverse", floor=True).model_copy(update={"manifold": manifold})
    sub = draft_submission(ev, _draft())
    assert sub.natural_language_explanation == "Fires on z."
    assert sub.claim == "inverse"
    assert sub.max_activation == 4.0
    assert sub.first_token_floor is True
    assert sub.provenance == ev.provenance
    assert sub.manifold == manifold
    assert sub.submitting_agent_model == "mock"
    assert sub.self_check is None

    head_id = HeadIdentifier(model_name="toy", layer=0, head_idx=1)
    head_profile = HeadProfile(
        mean_output=[0.0, 0.0],
        mean_tokens=10,
        previous_token_score=0.1,
        duplicate_token_score=0.2,
        induction_score=0.3,
        pattern_sequences=2,
        pattern_length=4,
        pattern_seed=0,
    )
    head_ev = ScanEvidence(identifier=head_id, top_examples=[], head_profile=head_profile)
    head_sub = draft_submission(head_ev, _draft())
    assert head_sub.head_profile == head_profile

    with pytest.raises(click.ClickException, match=r"^Draft has no edited counterfactual pairs\.$"):
        draft_submission(ev, _draft(edited=False))


def test_load_draft_submission_reads_files_from_disk(tmp_path):
    ev_path = tmp_path / "ev.json"
    hyp_path = tmp_path / "ev.hypothesis.json"
    ev_path.write_text(_evidence().model_dump_json(), encoding="utf-8")
    hyp_path.write_text(
        _draft(explanation="Fires on repeated z.").model_dump_json(), encoding="utf-8"
    )
    sub = load_draft_submission(ev_path, hyp_path)
    assert sub.natural_language_explanation == "Fires on repeated z."
    assert sub.identifier == IDENT


def test_an_answer_path_that_the_reviewer_hook_denies_gives_a_warning(
    tmp_path, monkeypatch, capsys
):
    from openinterpretability.cli.auditing.cli_review_checks import warn_unwritable_answer

    root, scratch = tmp_path / "repo", tmp_path / "sp"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.delenv("OPENINTERPRETABILITY_EXCHANGE_DIR", raising=False)
    warn_unwritable_answer(Path("exchange/k/review.probes.json"))
    warn_unwritable_answer(root / "exchange" / "k" / "review.probes.json")
    assert capsys.readouterr() == ("", "")

    answer = scratch / "L20-neg" / "review.probes.json"
    warn_unwritable_answer(answer)
    assert capsys.readouterr() == (
        "",
        f"warning: a reviewer subagent cannot write {answer}. Its isolation hook allows probe "
        "sets only in exchange/ or $OPENINTERPRETABILITY_EXCHANGE_DIR (docs/PROTOCOL.md §2). "
        "Write the prompt again with a path there, for example --emit-prompt "
        "exchange/<key>/review.prompt.md.\n",
    )

    monkeypatch.setenv("OPENINTERPRETABILITY_EXCHANGE_DIR", str(scratch))
    warn_unwritable_answer(answer)
    assert capsys.readouterr() == ("", "")


def test_review_emit_prompt_from_evidence_and_hypothesis(tmp_path):
    ev_path = tmp_path / "ev.json"
    hyp_path = tmp_path / "ev.hypothesis.json"
    prompt_path = tmp_path / MOCK_SUBDIR / "round-1.prompt.md"
    ev_path.write_text(_evidence().model_dump_json(), encoding="utf-8")
    hyp_path.write_text(_draft().model_dump_json(), encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        [
            "review",
            "--evidence",
            str(ev_path),
            "--hypothesis",
            str(hyp_path),
            "--emit-prompt",
            str(prompt_path),
            "--wiki-dir",
            "",
            "--no-sisters",
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"Reviewer prompt: {prompt_path}" in result.output
    answer = prompt_path.with_name("round-1.probes.json")
    assert f"warning: a reviewer subagent cannot write {answer}." in result.stderr
    assert prompt_path.is_file()
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "Fires on z." in prompt_text
    assert "Write 30 probes: 20 hard negatives and 10 positive holdouts." in prompt_text
    assert "round-1.probes.json" in prompt_text


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--evidence", "ev.json", "--hypothesis", "hyp.json"],
            "Error: --evidence and --hypothesis are only for --emit-prompt.",
        ),
        (
            ["--evidence", "ev.json", "--emit-prompt", "p.md"],
            "Error: Give --audit-file, or give --evidence and --hypothesis with --emit-prompt.",
        ),
        (
            ["--hypothesis", "hyp.json", "--emit-prompt", "p.md"],
            "Error: Give --audit-file, or give --evidence and --hypothesis with --emit-prompt.",
        ),
        (
            [],
            "Error: Give --audit-file, or give --evidence and --hypothesis with --emit-prompt.",
        ),
        (
            ["--audit-file", "sub.json", "--evidence", "ev.json", "--emit-prompt", "p.md"],
            "Error: Use --audit-file alone, or --evidence with --hypothesis, not both.",
        ),
        (
            ["--audit-file", "sub.json", "--hypothesis", "hyp.json", "--emit-prompt", "p.md"],
            "Error: Use --audit-file alone, or --evidence with --hypothesis, not both.",
        ),
    ],
)
def test_review_draft_option_errors(tmp_path, extra, message):
    ev_path = tmp_path / "ev.json"
    hyp_path = tmp_path / "hyp.json"
    sub_path = tmp_path / "sub.json"
    ev = _evidence()
    ev_path.write_text(ev.model_dump_json(), encoding="utf-8")
    hyp_path.write_text(_draft().model_dump_json(), encoding="utf-8")
    sub_path.write_text(draft_submission(ev, _draft()).model_dump_json(), encoding="utf-8")

    mapped = [
        str(tmp_path / arg) if arg in {"ev.json", "hyp.json", "sub.json", "p.md"} else arg
        for arg in extra
    ]
    result = CliRunner().invoke(cli, ["review", *mapped])
    assert result.exit_code == 2
    assert message in result.output.splitlines()


def test_measure_probes_report_passing_and_failing_gates(monkeypatch):
    peaks = {
        "n1 alpha": (0.1234567, "alpha", 1),
        "n2 beta": (0.1, "beta", 1),
        "n3 gamma": (0.3, "gamma", 1),
        "n4 delta": (0.4, "delta", 1),
        "n5 epsilon": (0.5, "epsilon", 1),
        "n6 zeta": (0.6, "zeta", 1),
        "n7 eta": (1.0, "eta", 1),  # exact threshold 1.0 / 4.0 == 0.25 -> active (FAIL)
        "n8 theta": (0.2, "theta", 1),
        "n9 iota": (0.2, "iota", 1),
        "n10 kappa": (0.2, "kappa", 1),
        "n11 lambda": (1.2, "lambda", 1),
        "p1 one": (2.0, "one", 1),
        "p2 two": (3.0, "two", 1),
        "p3 three": (1.5, "three", 1),
        "p4 four": (0.1, "four", 1),
        "p5 five": (0.1, "five", 1),
        "u": None,
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: peaks[text],
    )
    monkeypatch.setattr("openinterpretability.harness.units.submission_unit", lambda _ev: "unit")
    policy = ReviewPolicy()
    passing_probes = [
        _probe("u", False),
        *[
            _probe(t, False)
            for t in ("n1 alpha", "n2 beta", "n3 gamma", "n4 delta", "n5 epsilon", "n6 zeta")
        ],
        *[_probe(t, True) for t in ("p1 one", "p2 two", "p3 three")],
    ]
    report = measure_probes_report(None, _evidence(4.0, floor=True), passing_probes, policy)
    assert report["passed"] is True
    assert report["failed_gates"] == []
    assert report["specificity"] == 1.0
    assert report["sensitivity"] == 1.0
    assert report["balanced_accuracy"] == 1.0
    assert report["effective_hard_negatives"] == 6
    assert report["effective_holdouts"] == 3
    assert report["first_token_floor"] is True
    assert report["claim"] == "detector"
    assert report["probes"][0] == {
        "text": "u",
        "kind": "hard_negative",
        "expected_active": False,
        "measured": False,
    }
    assert report["probes"][1]["strength"] == 0.123457
    assert report["probes"][1]["fraction"] == 0.0309

    text_lines = format_mock_review_report(report).splitlines()
    assert text_lines[1] == "The first token is not measured."
    assert text_lines[3] == "  -    unmeasured  exp inactive        'u'"
    assert text_lines[4] == "0.031  inactive    exp inactive  PASS  'alpha'@1  'n1 alpha'"
    assert text_lines[10] == "0.500  active      exp active    PASS  'one'@1  'p1 one'"
    assert text_lines[-1] == (
        "Mock review: balanced accuracy 1.00, specificity 1.00 (6/6, 6 clusters), "
        "sensitivity 1.00 (3/3, 3 clusters) — PASS."
    )

    # Exact gate boundaries (specificity == 0.80, sensitivity == 0.60) pass.
    boundary_probes = [
        *[
            _probe(t, False)
            for t in (
                "n1 alpha",
                "n2 beta",
                "n3 gamma",
                "n4 delta",
                "n5 epsilon",
                "n6 zeta",
                "n8 theta",
                "n9 iota",
                "n7 eta",
                "n11 lambda",
            )
        ],
        *[_probe(t, True) for t in ("p1 one", "p2 two", "p3 three", "p4 four", "p5 five")],
    ]
    boundary = measure_probes_report(None, _evidence(4.0), boundary_probes, policy)
    assert boundary["specificity"] == 0.8
    assert boundary["sensitivity"] == 0.6
    assert boundary["passed"] is True

    # Repeating decimals round to 6 decimal places (specificity 6/7, sensitivity 2/3).
    no_claim_ev = SimpleNamespace(
        identifier=IDENT,
        top_examples=[SimpleNamespace(max_activation=4.0)],
        first_token_floor=False,
    )
    frac_probes = [
        *[
            _probe(t, False)
            for t in (
                "n1 alpha",
                "n2 beta",
                "n3 gamma",
                "n4 delta",
                "n5 epsilon",
                "n6 zeta",
                "n7 eta",
            )
        ],
        *[_probe(t, True) for t in ("p1 one", "p2 two", "p4 four")],
    ]
    frac = measure_probes_report(None, no_claim_ev, frac_probes, policy)
    assert frac["claim"] == "detector"
    assert frac["specificity"] == round(6 / 7, 6)
    assert frac["sensitivity"] == round(2 / 3, 6)
    assert frac["balanced_accuracy"] == round(((6 / 7) + (2 / 3)) / 2, 6)
    assert frac["passed"] is True

    # Boundary peak at 0.25 fails specificity and drops specificity below 0.80 when enough fail.
    failing_probes = [
        _probe("n1 alpha", False),
        _probe("n2 beta", False),
        _probe("n7 eta", False),
        _probe("p1 one", True),
        _probe("p2 two", True),
    ]
    fail_report = measure_probes_report(None, _evidence(4.0), failing_probes, policy)
    assert fail_report["passed"] is False
    assert fail_report["gates"] == {
        "enough_hard_negatives": False,
        "enough_holdouts": False,
        "specificity": False,
        "sensitivity": True,
    }
    assert fail_report["failed_gates"] == [
        "enough_hard_negatives",
        "enough_holdouts",
        "specificity",
    ]
    assert fail_report["probes"][2]["active"] is True
    assert fail_report["probes"][2]["passed"] is False
    fail_text = format_mock_review_report(fail_report)
    assert "The first token is not measured." not in fail_text
    assert "FAIL (failed gates: enough_hard_negatives, enough_holdouts, specificity)." in fail_text


def test_measure_probes_report_inverse_claim_and_empty_groups(monkeypatch):
    peaks = {
        "neg1 alpha": (2.0, "alpha", 1),
        "neg2 beta": (2.0, "beta", 1),
        "neg3 gamma": (2.0, "gamma", 1),
        "neg4 delta": (2.0, "delta", 1),
        "neg5 epsilon": (2.0, "epsilon", 1),
        "neg6 zeta": (2.0, "zeta", 1),
        "hold1 one": (0.1, "one", 1),
        "hold2 two": (0.1, "two", 1),
        "hold3 three": (0.1, "three", 1),
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: peaks[text],
    )
    monkeypatch.setattr("openinterpretability.harness.units.submission_unit", lambda _ev: "unit")
    probes = [
        *[
            _probe(t, True)
            for t in (
                "neg1 alpha",
                "neg2 beta",
                "neg3 gamma",
                "neg4 delta",
                "neg5 epsilon",
                "neg6 zeta",
            )
        ],
        *[_probe(t, False) for t in ("hold1 one", "hold2 two", "hold3 three")],
    ]
    report = measure_probes_report(None, _evidence(4.0, claim="inverse"), probes, ReviewPolicy())
    assert report["claim"] == "inverse"
    assert report["passed"] is True
    assert report["specificity"] == 1.0
    assert report["sensitivity"] == 1.0

    # Empty probes report None rates and fail every gate.
    empty = measure_probes_report(None, _evidence(4.0), [], ReviewPolicy())
    assert empty["specificity"] is None
    assert empty["sensitivity"] is None
    assert empty["passed"] is False
    assert empty["failed_gates"] == [
        "enough_hard_negatives",
        "enough_holdouts",
        "specificity",
        "sensitivity",
    ]
    assert (
        "specificity n/a (0/0, 0 clusters), sensitivity n/a (0/0, 0 clusters)"
        in format_mock_review_report(empty)
    )


@pytest.mark.parametrize("examples", [[], [SimpleNamespace(max_activation=0.0)]])
def test_measure_probes_report_rejects_nonpositive_scale(examples):
    ev = SimpleNamespace(top_examples=examples)
    with pytest.raises(
        click.ClickException, match=r"^The evidence has no positive max activation\.$"
    ):
        measure_probes_report(None, ev, [], ReviewPolicy())


def test_load_mock_probes_refuses_unisolated_mock_reviewer(tmp_path):
    probes_path = _write_probes(
        tmp_path / "round-1.probes.json", [_probe(f"p{i} x", False) for i in range(10)]
    )
    usage = ExternalUsage(forbidden_reads=["wiki/experiments/a.json"])
    usage_path(probes_path).write_text(usage.model_dump_json(), encoding="utf-8")
    with pytest.raises(click.ClickException, match="read blocked paths"):
        load_mock_probes(probes_path)


def test_record_mock_review_costs_records_usage_and_checks_isolation(tmp_path):
    costs.reset()
    prompt_1 = tmp_path / "round-1.prompt.md"
    probes_1 = _write_probes(
        tmp_path / "round-1.probes.json", [_probe(f"p{i} x", False) for i in range(10)]
    )
    prompt_1.write_text("mock prompt 1", encoding="utf-8")
    usage_1 = ExternalUsage.of(
        [RequestUsage(input_tokens=100, output_tokens=40)],
        model="claude-haiku-5-5",
    )
    usage_path(probes_1).write_text(usage_1.model_dump_json(), encoding="utf-8")

    with pytest.raises(
        click.UsageError, match="--mock-reviewer-model is required with --mock-probes"
    ):
        record_mock_review_costs([probes_1], None)

    record_mock_review_costs([probes_1], "external/claude-haiku-5-5")
    measured = costs.measured()
    assert len(measured.llm_calls) == 1
    call = measured.llm_calls[0]
    assert call.agent == MOCK_REVIEWER_ROLE
    assert call.model == "external/claude-haiku-5-5"
    assert call.external is True
    assert call.prompt_chars == len("mock prompt 1")
    assert call.prompt_tokens == 100
    assert call.completion_tokens == 40
    assert [s.stage for s in measured.stages] == [MOCK_REVIEWER_ROLE]

    # Unisolated probes are refused.
    bad_probes = _write_probes(
        tmp_path / "round-2.probes.json", [_probe(f"q{i} y", False) for i in range(10)]
    )
    usage_path(bad_probes).write_text(
        ExternalUsage(forbidden_reads=["submissions/x.json"]).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(click.ClickException, match="read blocked paths"):
        record_mock_review_costs([bad_probes], "external/claude-haiku-5-5")
    costs.reset()


def test_audit_cli_records_mock_review_costs_without_leaking_mock_probes(
    tmp_path, monkeypatch, toy_runner
):
    toy_runner.model.config = SimpleNamespace()
    load_calls = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda *a, **k: load_calls.append(a) or toy_runner,
    )
    monkeypatch.chdir(tmp_path)

    ev_path = tmp_path / "ev.json"
    prompt_path = tmp_path / "ev.prompt.md"
    hyp_path = tmp_path / "ev.hypothesis.json"
    ev_path.write_text(_evidence().model_dump_json(), encoding="utf-8")
    prompt_path.write_text("proposer prompt", encoding="utf-8")
    hyp_path.write_text(_draft().model_dump_json(), encoding="utf-8")

    mock_dir = tmp_path / MOCK_SUBDIR
    mock_prompt_1 = mock_dir / "round-1.prompt.md"
    mock_probes_1 = _write_probes(
        mock_dir / "round-1.probes.json",
        [_probe(f"secret-mock-probe-{i}", False) for i in range(10)],
    )
    mock_prompt_1.write_text("mock prompt round 1", encoding="utf-8")
    usage_path(mock_probes_1).write_text(
        ExternalUsage.of(
            [RequestUsage(input_tokens=120, output_tokens=50)], model="claude-haiku-5-5"
        ).model_dump_json(),
        encoding="utf-8",
    )

    mock_prompt_2 = mock_dir / "round-2.prompt.md"
    mock_probes_2 = _write_probes(
        mock_dir / "round-2.probes.json",
        [_probe(f"secret-mock-two-{i}", False) for i in range(10)],
    )
    mock_prompt_2.write_text("mock prompt round 2", encoding="utf-8")
    usage_path(mock_probes_2).write_text(
        ExternalUsage.of(
            [RequestUsage(input_tokens=150, output_tokens=60)], model="claude-haiku-5-5"
        ).model_dump_json(),
        encoding="utf-8",
    )

    out_path = tmp_path / "sub.json"
    result = CliRunner().invoke(
        cli,
        [
            "audit",
            "--evidence",
            str(ev_path),
            "--hypothesis",
            str(hyp_path),
            "--agent-model",
            "external/claude-opus-5-5",
            "--mock-probes",
            str(mock_probes_1),
            "--mock-probes",
            str(mock_probes_2),
            "--mock-reviewer-model",
            "external/claude-haiku-5-5",
            "--out",
            str(out_path),
            "--wiki-dir",
            "",
        ],
    )
    assert result.exit_code == 0, result.output
    assert load_calls == [("toy", "auto", "float32", None, None)]
    raw = out_path.read_text(encoding="utf-8")
    assert "secret-mock-probe-0" not in raw
    assert "secret-mock-two-0" not in raw

    sub = NeuronAuditSubmission.model_validate_json(raw)
    assert sub.provenance is not None and sub.provenance.costs is not None
    mock_calls = [c for c in sub.provenance.costs.llm_calls if c.agent == MOCK_REVIEWER_ROLE]
    assert len(mock_calls) == MAX_MOCK_REVIEW_ROUNDS == 2
    assert [c.model for c in mock_calls] == [
        "external/claude-haiku-5-5",
        "external/claude-haiku-5-5",
    ]
    assert [c.prompt_tokens for c in mock_calls] == [120, 150]
    assert [c.completion_tokens for c in mock_calls] == [50, 60]
    assert MOCK_REVIEWER_MODEL == "haiku"

    # Real review prompt built from the submission contains no mock probes.
    real_prompt = tmp_path / "review.prompt.md"
    rev = CliRunner().invoke(
        cli,
        [
            "review",
            "--audit-file",
            str(out_path),
            "--emit-prompt",
            str(real_prompt),
            "--wiki-dir",
            "",
            "--no-sisters",
        ],
    )
    assert rev.exit_code == 0, rev.output
    real_text = real_prompt.read_text(encoding="utf-8")
    assert "secret-mock-probe-0" not in real_text
    assert "secret-mock-two-0" not in real_text


def test_measure_cli_probes_text_json_and_conflicts(tmp_path, monkeypatch, toy_runner):
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    ev_path = tmp_path / "ev.json"
    ev_path.write_text(_evidence(4.0).model_dump_json(), encoding="utf-8")
    probes_path = _write_probes(
        tmp_path / "round-1.probes.json",
        [
            *[_probe(f"aaaa{i} q", False) for i in range(6)],
            *[_probe(f"zzzz{i} p", True) for i in range(4)],
        ],
    )
    res_text = CliRunner().invoke(cli, ["measure", str(ev_path), "--probes", str(probes_path)])
    assert res_text.exit_code == 0, res_text.output
    assert "Mock review: balanced accuracy" in res_text.output

    res_json = CliRunner().invoke(
        cli, ["measure", str(ev_path), "--probes", str(probes_path), "--json"]
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["unit"] == str(IDENT)
    assert len(data["probes"]) == 10
    assert set(data["gates"]) == {
        "enough_hard_negatives",
        "enough_holdouts",
        "specificity",
        "sensitivity",
    }

    # Mixing --probes with --text fails.
    conflict = CliRunner().invoke(
        cli, ["measure", str(ev_path), "--probes", str(probes_path), "--text", "hi"]
    )
    assert conflict.exit_code == 2
    assert (
        "Use --simulate, --hypothesis, --probes, --pair, or --text / --file alone"
        in conflict.output
    )
