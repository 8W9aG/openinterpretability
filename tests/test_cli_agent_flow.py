"""The two-step CLI flow: agents answer prompt files, so no API key or waiting process."""

import json
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.agents.judge import ScoringTask
from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet
from openinterpretability.cli import cli
from openinterpretability.cli.cli_costs import read_ledger
from openinterpretability.core.contributors import CONTRIBUTOR_ENV
from openinterpretability.core.costs import LEDGER_ENV
from openinterpretability.core.schemas import AuditRecord, NeuronAuditSubmission, ScanEvidence
from tests.test_agents import TEXTS


@pytest.fixture
def flow(tmp_path, monkeypatch, toy_runner):
    toy_runner.model.config = SimpleNamespace()
    loads = []

    def load(model_name, device, dtype, *_args, **_kwargs):
        loads.append(model_name)
        return toy_runner

    monkeypatch.setattr("openinterpretability.cli._load_runner", load)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(CONTRIBUTOR_ENV, raising=False)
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
    return SimpleNamespace(path=tmp_path, loads=loads, draft=draft)


def run(*args):
    result = CliRunner().invoke(cli, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result


def test_audit_warns_about_a_corpus_without_a_matching_sidecar(flow):
    from openinterpretability.corpora.corpus import write_corpus

    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "ev.json"]
    assert "has no corpus.source.json" in run(*args, "--corpus", "corpus.txt").output
    source = write_corpus(TEXTS, flow.path / "built.jsonl", dataset="d/x", files="*",
                          seed=0, max_chars=99, docs_per_row_group=1)  # fmt: skip
    assert "warning" not in run(*args, "--corpus", "built.jsonl").output
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    assert evidence.provenance.corpus_source == source


def test_audit_without_corpus_scans_corpus_jsonl_or_fails(flow):
    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "ev.json"]
    result = CliRunner().invoke(cli, [str(a) for a in args])
    assert result.exit_code != 0 and "No --corpus given" in result.output
    assert not (flow.path / "ev.json").exists()  # never the built-in sample

    (flow.path / "corpus.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    assert "Scanning corpus.jsonl" in run(*args).output
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    assert evidence.provenance.corpus == "corpus.jsonl"


def test_audit_scans_windows_and_records_them(flow):
    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--window-tokens", 4, "--evidence-out", "ev.json")  # fmt: skip
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    prov = evidence.provenance
    assert (prov.snippet_tokens, prov.snippet_stride) == (4, 2)  # stride defaults to half
    assert prov.tokens_scanned == sum(len(t) for t in TEXTS)
    assert all(len(ex.tokens) <= 4 for ex in evidence.top_examples)

    args = ["audit", "--model", "toy", "--random", "--stride", "2", "--evidence-out", "ev.json"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0 and "--stride needs --window-tokens" in result.output


def test_audit_scans_a_seeded_token_sample(flow):
    def scan(*args):
        run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
            *args, "--evidence-out", "ev.json")  # fmt: skip
        return ScanEvidence.model_validate_json((flow.path / "ev.json").read_text()).provenance

    prov = scan("--max-tokens", 30, "--sample-seed", 5)
    sample = prov.corpus_sample
    assert (sample.max_tokens, sample.seed, sample.corpus_documents) == (30, 5, len(TEXTS))
    assert prov.n_snippets == sample.documents < len(TEXTS)
    assert prov.tokens_scanned == sample.tokens <= 30  # one token per character
    assert scan("--max-tokens", 30, "--sample-seed", 5).corpus_sample == sample
    assert scan().corpus_sample.documents == len(TEXTS)  # the default budget fits it all
    assert scan("--max-tokens", 0).corpus_sample is None  # the whole corpus


def test_proposer_and_reviewer_answer_files(flow, monkeypatch):
    monkeypatch.setenv(LEDGER_ENV, str(flow.path / "costs.jsonl"))
    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--evidence-out", "ev.json")  # fmt: skip
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    prompt = (flow.path / "ev.prompt.md").read_text()
    assert "ev.hypothesis.json" in prompt and '"counterfactuals"' in prompt  # schema included
    # The toy model has no attention: every peak comes from its own token.
    assert evidence.input_attribution.current_token_share == pytest.approx(1.0)
    assert "Input attribution" in prompt and "100% of it is on the peak token" in prompt
    assert not (flow.path / "submissions").exists()  # scan only

    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    run("audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
        "--agent-model", "external/proposer", "--contributor", "alice",
        "--out", "sub.json")  # fmt: skip
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert sub.submitting_agent_model == "external/proposer" and sub.contributor == "alice"
    assert sub.identifier == evidence.identifier and sub.top_examples == evidence.top_examples
    assert all(cf.observed_delta is not None for cf in sub.counterfactuals)  # measured
    assert sub.input_attribution == evidence.input_attribution
    assert sub.manifold == evidence.manifold and evidence.manifold is not None
    assert evidence.manifold.poles[0].neuron_idx == sub.identifier.neuron_idx
    # The scan read the other pole too, for the neuron page.
    assert sub.opposite_pole == evidence.opposite_pole and sub.opposite_pole.pole == "negative"
    # The Patchscope reads the direction only after the proposer answered.
    assert sub.patchscope is not None and sub.patchscope.readings
    assert "patchscope" not in (flow.path / "ev.json").read_text()
    # So are the steering samples, from neutral prompts no agent sees.
    assert sub.steering is not None and len(sub.steering.samples) == 5
    assert "steering" not in (flow.path / "ev.json").read_text()
    # And the wiring from the weights (the toy model has no attention, so no heads).
    assert sub.wiring.method == "weights" and sub.wiring.upstream_heads is None
    assert "wiring" not in (flow.path / "ev.json").read_text()

    loads = len(flow.loads)
    run("review", "--audit-file", "sub.json", "--emit-prompt", "review.prompt.md")
    assert len(flow.loads) == loads  # the reviewer's prompt never touches the model
    assert "review.probes.json" in (flow.path / "review.prompt.md").read_text()
    assert "review.prompt.probes.json" not in (flow.path / "review.prompt.md").read_text()
    assert "Probes are measured on their own" in (flow.path / "review.prompt.md").read_text()
    assert sub.patchscope.readings[0].text not in (flow.path / "review.prompt.md").read_text()
    assert sub.steering.samples[0].prompt not in (flow.path / "review.prompt.md").read_text()

    probes = ProbeSet(
        probes=[
            AdversarialProbe(text=t, expected_active=i % 3 == 0, rationale="r")
            for i, t in enumerate(TEXTS * 2)
        ]
    )
    (flow.path / "review.probes.json").write_text(probes.model_dump_json())
    (flow.path / "heldout.txt").write_text("\n".join(t[::-1] + " abc" for t in TEXTS))
    run("score", "--audit-file", "sub.json", "--corpus", "heldout.txt", "--window-tokens", 4,
        "--emit-task", "score.task.json")  # fmt: skip
    task = ScoringTask.model_validate_json((flow.path / "score.task.json").read_text())
    (flow.path / "score.detection.json").write_text('{"active": [1]}')
    (flow.path / "score.fuzzing.json").write_text('{"correct": []}')
    run("score", "--task", "score.task.json", "--judge-model", "external/judge",
        "--embedding-model", "")  # fmt: skip
    monkeypatch.setenv(CONTRIBUTOR_ENV, "bob")
    run("review", "--audit-file", "sub.json", "--probes", "review.probes.json",
        "--agent-model", "external/reviewer", "--explanation-scores", "score.scores.json",
        "--wiki-dir", "wiki")  # fmt: skip
    (record_path,) = (flow.path / "wiki" / "experiments").rglob("*.json")
    record = AuditRecord.model_validate_json(record_path.read_text())
    assert record.verdict.reviewer_agent_model == "external/reviewer"
    assert (record.submission.contributor, record.verdict.contributor) == ("alice", "bob")
    page = record_path.with_suffix(".md").read_text()
    assert 'reviewer_contributor: "bob"' in page and "`external/proposer`, run by alice" in page
    scores = record.verdict.explanation_scores
    assert scores.judge_model == "external/judge" and len(scores.detection_windows) == len(
        task.detection
    )
    assert [r.prompt for r in record.verdict.adversarial_test_results][: len(probes.probes)] == [
        p.text for p in probes.probes
    ]

    # Every step's costs reach the record: the scan's through the evidence file, the
    # scores' through the scores file, and the review's own.
    costs = record.submission.provenance.costs
    stages = [s.stage for s in costs.stages]
    judged = ["judge", "judge"] if task.fuzzing else ["judge"]
    assert stages == ["scan", "lenses", "input_attribution", "manifold", "near_misses",
                      "proposer", "counterfactuals", "patchscope", "steering", "wiring",
                      "heldout_windows", *judged, "remeasure", "scrubbing", "reviewer",
                      "probe_measurement", "gates", "causal_metrics", "wiring"]  # fmt: skip
    assert [c.agent for c in costs.llm_calls] == ["proposer", *judged, "reviewer"]
    assert all(c.external and c.prompt_chars for c in costs.llm_calls)
    assert scores.costs is None  # moved into the provenance
    ledger = read_ledger([flow.path / "costs.jsonl"])
    assert [e["command"] for e in ledger] == [
        "audit",
        "audit",
        "review",
        "score",
        "score",
        "review",
    ]
    summary = run("costs", flow.path / "costs.jsonl").output
    assert (
        "probe_measurement" in summary
        and "external without a usage file: no token counts" in summary
    )


def test_rereviewing_a_record_keeps_only_the_new_review_costs(flow, toy_runner):
    from openinterpretability.agents.reviewer import evaluate_submission

    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--evidence-out", "ev.json")  # fmt: skip
    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    run("audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
        "--agent-model", "external/proposer", "--out", "sub.json")  # fmt: skip
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert "scan" in [s.stage for s in sub.provenance.costs.stages]
    probes = ProbeSet(
        probes=[
            AdversarialProbe(text=t, expected_active=i % 3 == 0, rationale="r")
            for i, t in enumerate(TEXTS * 2)
        ]  # fmt: skip
    )
    old = AuditRecord(
        submission=sub, verdict=evaluate_submission(sub, toy_runner, probes.probes, "external/r")
    )
    (flow.path / "old.json").write_text(old.model_dump_json())
    (flow.path / "review.probes.json").write_text(probes.model_dump_json())
    (flow.path / "heldout.txt").write_text("\n".join(t[::-1] + " abc" for t in TEXTS))
    run("score", "--audit-file", "old.json", "--corpus", "heldout.txt", "--window-tokens", 4,
        "--emit-task", "score.task.json")  # fmt: skip
    (flow.path / "score.detection.json").write_text('{"active": [1]}')
    (flow.path / "score.fuzzing.json").write_text('{"correct": []}')
    run("score", "--task", "score.task.json", "--judge-model", "external/judge",
        "--embedding-model", "")  # fmt: skip
    run("review", "--audit-file", "old.json", "--probes", "review.probes.json",
        "--agent-model", "external/reviewer2", "--explanation-scores", "score.scores.json",
        "--wiki-dir", "", "--out", "new.json")  # fmt: skip
    new = AuditRecord.model_validate_json((flow.path / "new.json").read_text())
    stages = [s.stage for s in new.submission.provenance.costs.stages]
    assert stages[0] == "heldout_windows" and "probe_measurement" in stages
    assert not {"scan", "proposer"} & set(stages)  # the audit was another experiment's


def test_contributor_is_optional_and_never_an_email(flow, monkeypatch):
    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--evidence-out", "ev.json")  # fmt: skip
    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    step = ["audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
            "--agent-model", "external/proposer", "--out", "sub.json"]  # fmt: skip
    run(*step)
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert sub.contributor is None  # nothing given: nobody recorded, git config unread
    monkeypatch.setenv(CONTRIBUTOR_ENV, "someone@example.com")
    result = CliRunner().invoke(cli, step)
    assert result.exit_code != 0 and "never an email" in result.output


def test_model_aliases_rename_the_recorded_answerer(flow, monkeypatch):
    # Claude Code proxied to Grok, say: the subagent reports the Claude model it was asked for.
    monkeypatch.setenv("OPENINTERPRETABILITY_MODEL_ALIASES", "claude-opus-5-5=grok-4")
    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--evidence-out", "ev.json")  # fmt: skip
    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    run("audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
        "--agent-model", "external/claude-opus-5-5", "--out", "sub.json")  # fmt: skip
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert sub.submitting_agent_model == "external/grok-4"

    monkeypatch.setenv("OPENINTERPRETABILITY_MODEL_ALIASES", "claude-opus-5-5")
    result = CliRunner().invoke(cli, ["review", "--audit-file", "sub.json", "--agent-model",
                                      "external/r", "--emit-prompt", "x.md"])  # fmt: skip
    assert result.exit_code == 0  # a bare name is a default, not malformed
    monkeypatch.setenv("OPENINTERPRETABILITY_MODEL_ALIASES", "=grok-4")
    result = CliRunner().invoke(cli, ["review", "--audit-file", "sub.json", "--agent-model",
                                      "external/r", "--emit-prompt", "x.md"])  # fmt: skip
    assert result.exit_code != 0 and "malformed entry" in result.output


def test_audit_records_the_experiment_it_supersedes(flow, record):
    from openinterpretability.builder.archive.wiki import archive_record

    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--evidence-out", "ev.json")  # fmt: skip
    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    same = record.model_copy(
        update={
            "submission": record.submission.model_copy(update={"identifier": evidence.identifier})
        }
    )
    old = archive_record(same, flow.path / "wiki")
    step = ["audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
            "--agent-model", "external/proposer", "--out", "sub.json"]  # fmt: skip
    result = run(*step, "--supersedes", old)
    assert "Supersedes: 20261001T120000Z (VERIFIED)" in result.output
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert sub.supersedes == "20261001T120000Z"

    other = archive_record(record, flow.path / "other")  # another unit
    result = CliRunner().invoke(cli, [*step, "--supersedes", str(other)])
    assert result.exit_code != 0 and "names an experiment on" in result.output
    result = CliRunner().invoke(cli, ["audit", "--model", "toy", "--random", "--evidence-out",
                                      "ev.json", "--supersedes", str(old)])  # fmt: skip
    assert result.exit_code != 0 and "--supersedes goes on the step" in result.output


def _scanned_record(flow, record, *scan_args):
    """Scan the toy unit, submit a hypothesis on it, and archive it as a reviewed record."""
    from openinterpretability.builder.archive.wiki import archive_record

    run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        *scan_args, "--evidence-out", "ev.json")  # fmt: skip
    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    run("audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
        "--agent-model", "external/proposer", "--out", "sub.json")  # fmt: skip
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    return archive_record(record.model_copy(update={"submission": sub}), flow.path / "wiki")


SAMPLE = ("--max-tokens", 60)  # a reused scan must name its corpus sample (#7729)


@pytest.fixture
def trusted(tmp_path, monkeypatch):
    """A signing key that main's allowed signers list, for records that may be reused."""
    from openinterpretability.scans import scan_reuse
    from tests.test_signing import keypair, signer_line

    key = keypair(tmp_path, "maintainer")
    monkeypatch.setattr(scan_reuse, "_trusted_signers", lambda: signer_line("will", key))
    return key


def test_audit_reuses_the_scan_of_an_unchanged_unit(flow, record, toy_runner, monkeypatch,
                                                    trusted):  # fmt: skip
    from openinterpretability.checking.signing import sign_record

    toy_runner.model_revision = "rev-1"
    old = _scanned_record(flow, record, *SAMPLE)
    reuse = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
             *SAMPLE, "--reuse-scan", old, "--evidence-out", "again.json"]  # fmt: skip
    unsigned = run(*reuse)
    assert "Scanning again: the record is not signed by an allowed signer" in unsigned.output
    sign_record(old, trusted)
    before = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())

    def no_scan(*_args, **_kwargs):
        raise AssertionError("scanned again")

    with monkeypatch.context() as m:
        m.setattr("openinterpretability.cli.auditing.cli_evidence.scan_evidence", no_scan)
        result = run(*reuse)
    assert f"Reused the scan of {old}" in result.output
    again = ScanEvidence.model_validate_json((flow.path / "again.json").read_text())
    # The same evidence and provenance, without the earlier experiment's costs.
    assert before.provenance.costs.stages
    # Only the near misses, which a record does not keep, are mined again (#9208).
    assert [s.stage for s in again.provenance.costs.stages] == ["near_misses"]
    assert not again.provenance.costs.llm_calls
    assert again.near_misses == before.near_misses is not None
    assert again.provenance.model_copy(update={"costs": None}) == before.provenance.model_copy(
        update={"costs": None}
    )
    assert again.model_copy(update={"provenance": before.provenance}) == before
    assert (flow.path / "again.prompt.md").exists()
    assert again.provenance.corpus_sample is not None


@pytest.mark.parametrize(
    "change, reason",
    [
        (["--corpus", "other.txt"], "the corpus differs"),
        (["--neuron", 3], "the record is on toy/L1/N2-positive, not toy/L1/N3-positive"),
        (["--max-tokens", 30], "the corpus sample differs"),
        (["--window-tokens", 4], "the windows differ"),
        (["--top-k", 5], "top examples, not 5"),
    ],
)
def test_audit_scans_again_when_the_scan_would_differ(flow, record, toy_runner, change, reason):
    toy_runner.model_revision = "rev-1"
    old = _scanned_record(flow, record, *SAMPLE)
    (flow.path / "other.txt").write_text("\n".join(reversed(TEXTS)))
    args = {"--model": "toy", "--layer": 1, "--neuron": 2, "--corpus": "corpus.txt",
            SAMPLE[0]: SAMPLE[1]}  # fmt: skip
    args.update(dict(zip(change[::2], change[1::2], strict=True)))
    flat = [x for pair in args.items() for x in pair]
    result = run("audit", *flat, "--reuse-scan", old, "--evidence-out", "again.json")
    assert "Scanning again: " in result.output and reason in result.output.replace(
        "differ (", "differs ("
    )
    assert "Reused" not in result.output


def test_audit_scans_again_for_another_model_revision_or_none(flow, record, toy_runner):
    old = _scanned_record(flow, record, *SAMPLE)  # the toy model has no revision
    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
            *SAMPLE, "--reuse-scan", old, "--evidence-out", "again.json"]  # fmt: skip
    assert "Scanning again: the record does not pin the model revision" in run(*args).output
    toy_runner.model_revision = "rev-2"
    assert "Scanning again: the model revision differs" in run(*args).output


def test_audit_scans_again_for_a_record_without_provenance(flow, record, toy_runner):
    from openinterpretability.builder.archive.wiki import archive_record

    toy_runner.model_revision = "rev-1"
    sub = record.submission.model_copy(update={"provenance": None})
    old = archive_record(record.model_copy(update={"submission": sub}), flow.path / "bare")
    result = run("audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus",
                 "corpus.txt", "--reuse-scan", old, "--evidence-out", "again.json")  # fmt: skip
    assert "Scanning again: the record has no provenance" in result.output


@pytest.mark.parametrize(
    "args, message",
    [
        (
            ["--model", "toy", "--random", "--evidence-out", "e.json"],
            "--reuse-scan needs a chosen unit",
        ),
        (
            ["--evidence", "x.json", "--hypothesis", "x.json", "--agent-model", "p"],
            "--evidence already skips it",
        ),
        (
            ["--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "e.json"],
            "not an audit record",
        ),
    ],
)
def test_audit_reuse_scan_usage(flow, args, message):
    (flow.path / "x.json").write_text("{}")
    result = CliRunner().invoke(cli, ["audit", *map(str, args), "--corpus", "corpus.txt",
                                      "--reuse-scan", "x.json"])  # fmt: skip
    assert result.exit_code != 0 and message in result.output


@pytest.mark.parametrize(
    "args, message",
    [
        (["audit", "--evidence", "x.json"], "go together"),
        (["audit", "--evidence", "x.json", "--hypothesis", "x.json"], "--agent-model is required"),
        (["review", "--audit-file", "x.json", "--probes", "x.json"], "--agent-model is required"),
        (
            ["review", "--audit-file", "x.json", "--probes", "x.json", "--agent-model", "r"],
            "--explanation-scores is required",
        ),
    ],
)
def test_answer_files_need_a_recorded_model(flow, args, message):
    (flow.path / "x.json").write_text(json.dumps({"identifier": {}}))
    if args[0] == "review":
        submission = {
            "identifier": {"model_name": "toy", "layer": 1, "neuron_idx": 2, "pole": "positive"},
            "natural_language_explanation": "x",
            "activating_tokens": [],
            "counterfactuals": [
                {"base_prompt": "a", "counterfactual_prompt": "b", "expected_delta": 0.0}
            ],
            "lookahead": {"is_lookahead": False, "kl_divergence": 0.0},
            "submitting_agent_model": "external/proposer",
        }
        (flow.path / "x.json").write_text(json.dumps(submission))
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0 and message in result.output


def test_a_random_draw_the_scan_stops_on_is_recorded(flow):
    from openinterpretability.checking.checks import check_registry
    from openinterpretability.core.analysis.draws import load_draws

    # The toy pole is active on most tokens: default-on.
    args = ["audit", "--model", "toy", "--layer", "1", "--neuron", "7", "--pole", "positive",
            "--corpus", "corpus.txt", "--evidence-out", "ev.json"]  # fmt: skip
    manual = CliRunner().invoke(cli, args)
    assert manual.exit_code != 0 and "default-on" in manual.output
    assert not (flow.path / "wiki" / "draws").exists()  # only random draws are kept here

    result = CliRunner().invoke(cli, [*args, "--random", "--seed", "4"])
    assert result.exit_code != 0 and "Recorded the default-on draw" in result.output
    (draw,) = load_draws(flow.path / "wiki")
    assert (draw.outcome, draw.identifier.pole, draw.provenance.seed) == (
        "default_on",
        "positive",
        4,
    )
    assert draw.provenance.selection == "random" and draw.active_share >= 0.5
    report = check_registry(flow.path / "wiki")
    assert report.ok and report.draws == 1


def test_a_chosen_unit_the_scan_stops_on_gets_a_stop_record_and_page(flow, record):
    from openinterpretability.builder.archive.wiki import experiment_id, write_experiment_page
    from openinterpretability.checking.checks import check_registry
    from openinterpretability.core.analysis.draws import load_draws, load_stops
    from openinterpretability.core.identifiers import NeuronIdentifier

    wiki = flow.path / "wiki"
    unit = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=7, pole="positive")
    studied = record.model_copy(
        update={"submission": record.submission.model_copy(update={"identifier": unit})}
    )
    newest = experiment_id(studied)
    write_experiment_page(studied, wiki)
    args = ["audit", "--model", "toy", "--layer", "1", "--neuron", "7", "--pole", "positive",
            "--corpus", "corpus.txt", "--evidence-out", "ev.json"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0 and "Recorded the default-on stop" in result.output
    (stop,) = load_stops(wiki)
    assert stop.outcome == "default_on" and stop.provenance.selection == "manual"
    assert stop.latest_record == newest and stop.active_share >= 0.5
    assert load_draws(wiki) == []  # random-selection statistics don't read it

    stamp = stop.timestamp.strftime("%Y%m%dT%H%M%SZ")
    written = wiki / "stops" / stop.identifier.slug / f"{stamp}.md"
    text = written.read_text()
    assert "scan stopped (default-on)" in text and "can't be audited as a detector" in text
    assert f"experiments/{unit.slug}/{newest}.md" in text
    index = (wiki / "experiments" / unit.slug / "README.md").read_text()
    assert f"stops/{unit.slug}/{stamp}.md" in index and "default-on" in index

    report = check_registry(wiki)
    assert report.stops == 1 and not [p for p in report.problems if "stops" in str(p.path)]
    written.unlink()
    assert any("no page" in str(p) for p in check_registry(wiki).problems)


def test_a_stop_on_a_chosen_unit_is_skipped_without_a_wiki(flow):
    args = ["audit", "--model", "toy", "--layer", "1", "--neuron", "7", "--pole", "positive",
            "--corpus", "corpus.txt", "--evidence-out", "ev.json", "--wiki-dir", ""]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0 and "Recorded" not in result.output
    assert not (flow.path / "wiki" / "stops").exists()


def test_a_sister_study_tests_the_verified_explanation_unchanged(flow, record, monkeypatch):
    from openinterpretability.builder.archive.wiki import archive_record

    def no_repeat_check(*args, **kwargs):
        raise AssertionError("a sister study's explanation is the sister's, by design (#8912)")

    monkeypatch.setattr("openinterpretability.loops.repeat_check.find_repeat", no_repeat_check)

    source = archive_record(record, flow.path / "wiki")  # Qwen, VERIFIED
    scan = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
            "--evidence-out", "ev.json", "--sister-of", source]  # fmt: skip
    run(*scan)
    prompt = (flow.path / "ev.prompt.md").read_text()
    explanation = record.submission.natural_language_explanation
    assert "sister-neuron study" in prompt and f"> {explanation}" in prompt

    (flow.path / "ev.hypothesis.json").write_text(flow.draft.model_dump_json())
    result = run("audit", "--evidence", "ev.json", "--hypothesis", "ev.hypothesis.json",
                 "--agent-model", "external/proposer", "--out", "sub.json",
                 "--sister-of", source)  # fmt: skip
    sub = NeuronAuditSubmission.model_validate_json((flow.path / "sub.json").read_text())
    assert sub.natural_language_explanation == explanation  # not the draft's
    assert sub.sister_of == "Qwen--Qwen2.5-0.5B/L3/N117-positive/20261001T120000Z"
    assert f"Sister study of: {sub.sister_of}" in result.output

    rejected = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"status": "REJECTED"})}
    )
    bad = archive_record(rejected, flow.path / "bad")
    result = CliRunner().invoke(cli, [str(a) for a in scan[:-1]] + [str(bad)])
    assert result.exit_code != 0 and "not a VERIFIED experiment" in result.output


def test_the_written_prompt_states_the_line_and_the_active_share(flow):
    from openinterpretability.core.schemas import ReviewPolicy

    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "ev.json"]
    run(*args, "--corpus", "corpus.txt")
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    scale = max(e.max_activation for e in evidence.top_examples)
    line = ReviewPolicy().activation_threshold
    share = evidence.activation_histogram.share_at_least(line * scale)
    prompt = (flow.path / "ev.prompt.md").read_text()
    assert f"at least {line:g} × this unit's max ({line * scale:.4g} of {scale:.4g})" in prompt
    assert f"The unit is at or above the line on {share:.1%} of the scan's tokens." in prompt
    assert "Weak-band snippets" in prompt


def test_the_evidence_holds_the_scans_weak_band_sample_and_the_prompt_shows_it(flow, monkeypatch):
    from openinterpretability.core.schemas import ActivatingExample
    from openinterpretability.harness import scan

    sample = ActivatingExample(text="dog", tokens=["d", "og"], activations=[0.0, 0.1],
                               max_activation=0.1, max_token_index=1)  # fmt: skip
    seen = []

    def weak_band_sample(top, tokenizer, examples, skip_first):
        seen.append((top, examples, skip_first))
        return [sample]

    monkeypatch.setattr(scan, "weak_band_sample", weak_band_sample)
    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "ev.json"]
    run(*args, "--corpus", "corpus.txt")
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    assert evidence.weak_band_examples == [sample]
    ((_, examples, skip_first),) = seen
    assert examples == evidence.top_examples
    assert skip_first is bool(evidence.first_token_floor)
    prompt = (flow.path / "ev.prompt.md").read_text()
    assert "Weak-band sample (windows whose peak is from" in prompt
    assert "d[[og]]" in prompt


def test_the_evidence_holds_the_near_misses_and_the_prompt_shows_them(flow, monkeypatch):
    from openinterpretability.core.analysis.examples import NearMiss, NearMisses
    from openinterpretability.core.schemas import ActivatingExample
    from openinterpretability.scans import near_misses

    example = ActivatingExample(text="dog", tokens=["d", "og"], activations=[0.0, 0.1],
                                max_activation=0.1, max_token_index=1)  # fmt: skip
    found = NearMisses(weak=[NearMiss(example=example, similarity=0.5)])
    seen = []
    monkeypatch.setattr(near_misses, "mine", lambda *args: seen.append(args) or found)
    args = ["audit", "--model", "toy", "--layer", 1, "--neuron", 2, "--evidence-out", "ev.json"]
    run(*args, "--corpus", "corpus.txt")
    evidence = ScanEvidence.model_validate_json((flow.path / "ev.json").read_text())
    assert evidence.near_misses == found
    ((_, _, examples, texts),) = seen
    assert examples == evidence.top_examples and texts == TEXTS
    prompt = (flow.path / "ev.prompt.md").read_text()
    assert "Near and weakly active" in prompt and "d[[og]]" in prompt
