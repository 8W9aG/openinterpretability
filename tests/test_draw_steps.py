import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from openinterpretability import draw_steps
from openinterpretability.builder.wiki import write_experiment_page
from openinterpretability.core.schemas import (
    BUILTIN_CORPUS,
    ExperimentProvenance,
    ReviewMetrics,
    ReviewPolicy,
)
from openinterpretability.draw_steps import draw_slug, random_neuron, render, steps
from openinterpretability.evidence import ScanRequest, pick_unit
from openinterpretability.planner import plan_next

NOW = datetime(2026, 10, 20, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize("seed", [0, 1, 953380901, 3280387012])
@pytest.mark.parametrize("pole", [None, "positive"])
def test_random_neuron_matches_the_audits_draw(seed, pole):
    runner = SimpleNamespace(n_layers=24, mlp_width=lambda layer: 4864)
    request = ScanRequest(model_name="Qwen/Qwen2.5-0.5B", random_pick=True, seed=seed, pole=pole)
    ident, _ = pick_unit(runner, request, None)
    assert random_neuron("Qwen/Qwen2.5-0.5B", seed, (24, 4864), pole) == ident.slug


def _registry(tmp_path, record, status):
    gates = {"sensitivity": False} if status == "NEEDS_REVISION" else {}
    metrics = ReviewMetrics(
        specificity=1.0,
        sensitivity=0.5,
        balanced_accuracy=0.75,
        counterfactual_reproduction=1.0,
        lookahead_consistent=True,
        independent_review=True,
        gates=gates,
    )
    verdict = record.verdict.model_copy(
        update={"status": status, "metrics": metrics, "policy": ReviewPolicy()}
    )
    wiki = tmp_path / "wiki"
    write_experiment_page(record.model_copy(update={"verdict": verdict}), wiki)
    return wiki


def _text(plan, **kwargs) -> str:
    return render(steps(plan, **kwargs))


def test_explore_steps_claim_the_unit_the_seed_picks(tmp_path, monkeypatch):
    monkeypatch.setattr(draw_steps, "model_dims", lambda model: (24, 4864))
    plan = plan_next(tmp_path / "wiki", seed=1, now=NOW)  # empty registry: explore
    seed = int(plan.choice.audit.split("--seed ")[1].split()[0])
    key = random_neuron(plan.choice.model, seed, (24, 4864)).replace("/", "-")
    text = _text(plan)
    assert text.startswith("1. Claim it before any other work")
    assert f"git switch -c experiment/{key}-" in text
    assert f"--evidence-out exchange/{key}/ev.json" in text
    assert f"--out submissions/{key}.json" in text
    assert "open-interpretability show" not in text  # nothing to read for a new unit
    assert "wiki/draws/" in text  # a random draw the scan stops on is a result


def test_explore_steps_without_the_models_config(tmp_path, monkeypatch):
    monkeypatch.setattr(draw_steps, "model_dims", lambda model: None)
    text = _text(plan_next(tmp_path / "wiki", seed=1, now=NOW))
    assert re.search(r"experiment/<KEY>-\d{10}\b", text) and "`Unit:` line" in text
    assert "Keep the time" in text  # the slug replaces <KEY>, not the time (#5206)


def test_revise_steps_read_the_history_and_supersede(tmp_path, record):
    wiki = _registry(tmp_path, record, "NEEDS_REVISION")
    plan = next(
        p
        for p in (plan_next(wiki, seed=s, epsilon=0.0, now=NOW) for s in range(50))
        if p.choice.kind == "revise"
    )
    text = _text(plan, corpus="c.jsonl")
    key = "Qwen--Qwen2.5-0.5B-L3-N117-positive"
    assert f"experiment/{key}-revise" in text
    assert (
        f"open-interpretability show {wiki}/experiments/Qwen--Qwen2.5-0.5B/L3/N117-positive\n"
        in text
    )
    scan, submit = [line for line in text.splitlines() if "open-interpretability audit" in line]
    assert "--supersedes" not in scan and "--corpus c.jsonl" in scan
    assert f"--reuse-scan {plan.choice.record}" in scan  # the same unit and corpus (#7392)
    assert "--reuse-scan" not in submit
    assert "--supersedes" in submit  # with the hypothesis, not the scan
    assert "--explanation-scores" in text


def test_rescan_steps_scan_the_corpus_and_supersede(tmp_path, record):
    wiki = tmp_path / "wiki"
    provenance = ExperimentProvenance(
        dtype="float32",
        corpus=BUILTIN_CORPUS,
        n_snippets=1,
        tokens_scanned=552,
        selection="random",
        harness_version="t",
    )
    sub = record.submission.model_copy(update={"provenance": provenance})
    write_experiment_page(record.model_copy(update={"submission": sub}), wiki)
    plan = next(
        p
        for p in (plan_next(wiki, seed=s, epsilon=0.0, now=NOW) for s in range(50))
        if p.choice.kind == "rescan"
    )
    text = _text(plan, corpus="c.jsonl")
    assert "experiment/Qwen--Qwen2.5-0.5B-L3-N117-positive-rescan" in text
    assert "open-interpretability show " in text
    scan, submit = [line for line in text.splitlines() if "open-interpretability audit" in line]
    assert "--supersedes" not in scan and "--corpus c.jsonl" in scan
    assert "--reuse-scan" not in scan  # a rescan exists to change the corpus
    assert f"--supersedes {plan.choice.record}" in submit
    assert 'git commit -m "Rescan ' in text


def test_review_steps_with_api_models(tmp_path, record):
    wiki = _registry(tmp_path, record, "VERIFIED")
    plan = next(
        p
        for p in (plan_next(wiki, seed=s, epsilon=0.0, now=NOW) for s in range(50))
        if p.choice.kind == "confirm"  # one probe set passed under 0.12 (#10730)
    )
    text = _text(plan, reviewer="openai/gpt-test")
    assert f"open-interpretability verify --audit-file {plan.choice.record}" in text
    assert "--agent-model openai/gpt-test" in text
    assert "neuron-reviewer" not in text and "open-interpretability audit" not in text
    assert "must differ from the record's proposer" in text
    assert f"--same-as {plan.choice.record} --out {_scanned(plan)}" in text
    assert f"--corpus {_scanned(plan)} --agent-model" in text


def _scanned(plan):
    return f"exchange/{plan.choice.slug.replace('/', '-')}/scan-corpus.jsonl"


def test_a_review_reads_the_records_corpus_even_with_a_fresh_one(tmp_path, record):
    wiki = _registry(tmp_path, record, "VERIFIED")
    plan = next(
        p
        for p in (plan_next(wiki, seed=s, epsilon=0.0, now=NOW) for s in range(50))
        if p.choice.kind == "confirm"  # one probe set passed under 0.12 (#10730)
    )
    text = _text(plan, corpus="c.jsonl", fresh_corpus=True)
    assert (
        f"open-interpretability score --audit-file {plan.choice.record} --corpus {_scanned(plan)}"
        in text
    )
    assert "exchange/fresh" not in text and "c.jsonl" not in text


def test_a_fresh_corpus_is_built_from_the_draws_seed_before_the_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(draw_steps, "model_dims", lambda model: (24, 4864))
    plan = plan_next(tmp_path / "wiki", seed=1, now=NOW)  # empty registry: explore
    fresh = f"exchange/fresh/corpus-{plan.seed}.jsonl"
    text = _text(plan, fresh_corpus=True)
    assert text.index(
        f"open-interpretability corpus --seed {plan.seed} --out {fresh}"
    ) < text.index(f"--corpus {fresh} --evidence-out")
    assert "--corpus corpus.jsonl" not in text
    assert "open-interpretability corpus --" not in _text(plan)  # only when asked


def test_cli_next_refuses_two_corpora(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openinterpretability.cli import cli

    monkeypatch.setattr(draw_steps, "model_dims", lambda model: (24, 4864))
    args = ["next", "--wiki-dir", str(tmp_path), "--no-claims", "--steps"]
    both = CliRunner().invoke(cli, [*args, "--fresh-corpus", "--corpus", "c.jsonl"])
    assert both.exit_code != 0 and "both set" in both.output
    assert (
        "open-interpretability corpus --seed"
        in CliRunner().invoke(cli, [*args, "--fresh-corpus"]).output
    )


def test_cli_next_steps(tmp_path, record):
    from click.testing import CliRunner

    from openinterpretability.cli import cli

    wiki = _registry(tmp_path, record, "NEEDS_REVISION")
    args = ["next", "--wiki-dir", str(wiki), "--no-claims", "--epsilon", "0", "--steps"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "Steps:\n1. Claim it before any other work" in result.output
    assert "Post the result, whatever it is" in result.output


def _candidate(**kwargs):
    from openinterpretability.planner import Candidate

    return Candidate(model="Qwen/Qwen2.5-0.5B", weight=1.0, rationale="", commands=[], **kwargs)


def test_a_random_draw_without_a_seed_has_no_known_unit():
    choice = _candidate(kind="explore", audit="--random --pole positive")
    assert draw_slug(choice) is None


def test_reevaluate_steps_rerun_the_record_without_llm_calls():
    from openinterpretability.planner import Plan

    record = "wiki/experiments/Qwen--Qwen2.5-0.5B/L3/N5-positive/20261020T120000Z.json"
    choice = _candidate(kind="reevaluate", slug="Qwen--Qwen2.5-0.5B/L3/N5-positive", record=record)
    text = _text(Plan(seed=1, choice=choice, explored=False, candidates=[choice]))
    assert "Re-evaluate (no LLM calls)" in text
    assert f"uv run open-interpretability reevaluate --record {record}" in text


def _scan_draw(kind, audit="--model m --layer 1 --neuron 2 --pole positive"):
    return SimpleNamespace(kind=kind, model="m", audit=audit, record="wiki/r.json")


@pytest.mark.parametrize(
    "kind, once",
    [("revise", " --supersedes wiki/r.json"), ("sister", ""), ("explore", "")],
)
def test_scan_with_an_api_proposer_is_one_step(kind, once):
    (step,) = draw_steps._scan(_scan_draw(kind), "x", "c.jsonl", "p", "s.json")
    assert step.title == f"Scan and propose ({draw_steps._SLOW})"
    (command,) = step.commands
    assert command.endswith(f"--agent-model p{once} --out s.json")
    assert step.note == draw_steps._STOPPED_CHOSEN


@pytest.mark.parametrize(
    "audit, note",
    [(None, draw_steps._STOPPED_CHOSEN), ("--model m --random", draw_steps._STOPPED)],
)
def test_scan_with_an_external_proposer_includes_mock_review_step(audit, note):
    scan, agent, mock, submit = draw_steps._scan(
        _scan_draw("revise", audit), "x", "c", None, "s.json"
    )
    assert (scan.title, scan.note) == (f"Scan ({draw_steps._SLOW})", note)
    assert scan.commands[0].endswith("--evidence-out x/ev.json")
    assert agent.title == "Ask `neuron-proposer` to answer x/ev.prompt.md, then record its cost"
    assert "--answer x/ev.hypothesis.json" in agent.commands[0]
    assert mock.title == "Mock-review the draft before submitting (at most 2 rounds)"
    assert mock.commands == [
        "uv run open-interpretability review --evidence x/ev.json "
        "--hypothesis x/ev.hypothesis.json --emit-prompt x/mock/round-1.prompt.md",
        "uv run open-interpretability usage <mock reviewer agent ID> "
        "--answer x/mock/round-1.probes.json",
        "uv run open-interpretability measure x/ev.json --probes x/mock/round-1.probes.json",
    ]
    assert mock.note == (
        "Start `neuron-reviewer` with `model: haiku` on x/mock/round-1.prompt.md only "
        "(it sees no activations). Measure its probes above. If specificity or sensitivity "
        "misses its gate, send the failed probes to `neuron-proposer` with SendMessage to "
        "revise x/ev.hypothesis.json, then run round 2 (at most 2 rounds). Never give the "
        "mock probes to the real reviewer."
    )
    assert submit.title == "Submit the hypothesis"
    assert submit.commands[0].startswith("uv run open-interpretability audit --evidence x/ev.json")
    assert "--supersedes wiki/r.json --out s.json" in submit.commands[0]
    assert submit.note == (
        "If the mock reviewer ran, add --mock-probes <path> (repeat per round) and "
        "--mock-reviewer-model external/<mock reviewer model ID> so provenance.costs records it."
    )


def test_sister_study_skips_mock_review_step():
    scan, agent, submit = draw_steps._scan(_scan_draw("sister"), "x", "c", None, "s.json")
    assert scan.title.startswith("Scan")
    assert agent.title.startswith("Ask `neuron-proposer`")
    assert submit.title == "Submit the hypothesis"
    assert submit.note == ""


def test_steps_passes_judge_model_to_verify_for_scan_and_independent_review():
    from openinterpretability.planner import Candidate

    scan_plan = SimpleNamespace(
        seed=1,
        choice=Candidate(
            kind="explore",
            model="m/a",
            slug="m/a/L0/N1-positive",
            weight=1.0,
            rationale="r",
            audit="--model m/a --layer 0 --neuron 1 --pole positive",
            commands=[],
        ),
    )
    out = steps(scan_plan, "c.jsonl", "p/m", "r/m", judge="typesafe/jev-latest")
    verify_cmd = [s.commands[0] for s in out if s.title == "Review"][0]
    assert verify_cmd.endswith("--agent-model r/m --judge-model typesafe/jev-latest")

    # External judge names are stripped just like external proposer/reviewer names.
    ext = steps(scan_plan, "c.jsonl", "p/m", "r/m", judge="external/claude")
    assert "--judge-model" not in [s.commands[0] for s in ext if s.title == "Review"][0]

    rev_plan = SimpleNamespace(
        seed=2,
        choice=Candidate(
            kind="independent_review",
            model="m/a",
            slug="m/a/L0/N1-positive",
            weight=1.0,
            rationale="r",
            record="wiki/experiments/m--a/L0/N1-positive/1.json",
            commands=[],
        ),
    )
    rev_out = steps(rev_plan, "c.jsonl", "p/m", "r/m", judge="typesafe/jev-latest")
    rev_cmd = [s.commands[0] for s in rev_out if s.title == "Review"][0]
    assert rev_cmd.endswith("--agent-model r/m --judge-model typesafe/jev-latest")
