"""Tests for parallel judge and reviewer execution (#8211, Part of #8062)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from click.testing import CliRunner

from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer, TaskWindow
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet, ReviewerAgent
from openinterpretability.cli import cli
from openinterpretability.cli.auditing import cli_review, cli_score
from openinterpretability.core import costs
from openinterpretability.core.analysis.explanation import ExplanationScores
from openinterpretability.core.costs import LLMCall
from openinterpretability.loops import draw_steps
from openinterpretability.planning.planner import Candidate, Plan


def _win(text: str) -> TaskWindow:
    return TaskWindow(text=text, tokens=[text], highlighted=[0])


def test_judge_windows_runs_detection_and_fuzzing_concurrently():
    """Barrier proves detect and fuzz execute in parallel, forwarding exact arguments."""
    barrier = threading.Barrier(2, timeout=5.0)
    calls = []

    class FakeJudge:
        def detect(self, explanation, windows, noun):
            calls.append(("detect", explanation, windows, noun))
            barrier.wait()
            return DetectionAnswer(active=[1])

        def fuzz(self, explanation, windows, noun):
            calls.append(("fuzz", explanation, windows, noun))
            barrier.wait()
            return FuzzingAnswer(correct=[1])

    det_ws, fuz_ws = [_win("a")], [_win("b")]
    task = SimpleNamespace(explanation="exp", detection=det_ws, fuzzing=fuz_ws)
    det, fuz = cli_score._judge_windows(FakeJudge(), task, "neuron")
    assert det == DetectionAnswer(active=[1])
    assert fuz == FuzzingAnswer(correct=[1])
    assert ("detect", "exp", det_ws, "neuron") in calls
    assert ("fuzz", "exp", fuz_ws, "neuron") in calls


def test_judge_windows_skips_fuzz_when_empty():
    """Empty fuzzing windows call only detect and return an empty FuzzingAnswer."""
    calls = []

    class FakeJudge:
        def detect(self, explanation, windows, noun):
            calls.append((explanation, windows, noun))
            return DetectionAnswer(active=[1])

        def fuzz(self, *_a):
            raise AssertionError("fuzz must not run when task.fuzzing is empty")

    det_ws = [_win("a")]
    task = SimpleNamespace(explanation="exp", detection=det_ws, fuzzing=[])
    det, fuz = cli_score._judge_windows(FakeJudge(), task, "head")
    assert det == DetectionAnswer(active=[1])
    assert fuz == FuzzingAnswer(correct=[])
    assert calls == [("exp", det_ws, "head")]


def test_verify_runs_reviewer_probes_in_parallel_with_scoring(
    tmp_path, monkeypatch, submission, record
):
    """One-step verify overlaps review_probes with _load_unit_runner and score_submission."""
    barrier = threading.Barrier(2, timeout=5.0)
    sub_path = tmp_path / "sub.json"
    corpus_path = tmp_path / "corpus.jsonl"
    out_path = tmp_path / "out.json"
    sub_path.write_text(submission.model_dump_json())
    corpus_path.write_text('{"text": "hello"}\n')

    seen = {}
    fake_runner = SimpleNamespace(tokenizer=None)
    fake_probes = [
        AdversarialProbe(text=f"hi {i}", expected_active=i % 2 == 0, rationale="r")
        for i in range(10)
    ]
    fake_scores = ExplanationScores(
        slug=submission.identifier.slug,
        explanation=submission.natural_language_explanation,
        threshold=cli_score._threshold(submission),
        window_tokens=8,
        quantiles=1,
        quantile_edges=[],
        seed=1,
        corpus="c",
        candidate_windows=1,
        active_windows=0,
    )

    def fake_review_probes(reviewer, sub, probes_file, n_probes, full_snippets, latents):
        seen["probes_args"] = (
            reviewer.model,
            sub.identifier.slug,
            probes_file,
            n_probes,
            full_snippets,
            latents,
        )
        seen["probes_thread"] = threading.get_ident()
        seen["probes_index"] = barrier.wait()
        return fake_probes

    def fake_load_unit_runner(ident, device, dtype):
        seen["load_args"] = (ident.slug, device, dtype)
        return fake_runner

    def fake_score_submission(runner, sub, corpus, judge_model):
        seen["score_args"] = (runner, sub.identifier.slug, corpus, judge_model)
        seen["score_thread"] = threading.get_ident()
        seen["score_index"] = barrier.wait()
        return fake_scores

    monkeypatch.setattr(cli_review, "review_probes", fake_review_probes)
    monkeypatch.setattr("openinterpretability.cli._load_unit_runner", fake_load_unit_runner)
    monkeypatch.setattr(cli_score, "score_submission", fake_score_submission)
    monkeypatch.setattr(
        ReviewerAgent,
        "review",
        lambda self, sub, runner, probes=None: (
            seen.update({"review_probes": probes}) or record.verdict
        ),
    )
    monkeypatch.setattr(cli_review, "sisters_text", lambda *_a: "SISTER")

    res = CliRunner().invoke(
        cli,
        [
            "verify",
            "--audit-file",
            str(sub_path),
            "--corpus",
            str(corpus_path),
            "--agent-model",
            "openai/reviewer",
            "--judge-model",
            "openai/judge",
            "--n-probes",
            "12",
            "--full-snippets",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--wiki-dir",
            "",
            "--out",
            str(out_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["probes_args"] == (
        "openai/reviewer",
        submission.identifier.slug,
        None,
        12,
        True,
        "SISTER",
    )
    assert seen["load_args"] == (submission.identifier.slug, "cpu", "float32")
    assert seen["score_args"] == (
        fake_runner,
        submission.identifier.slug,
        corpus_path,
        "openai/judge",
    )
    assert seen["review_probes"] == fake_probes
    # Both calls passed the barrier together on two threads, so they overlapped.
    # A serial run breaks the barrier at its timeout. No wall-clock limit (#13614).
    assert seen["probes_thread"] != seen["score_thread"]
    assert {seen["probes_index"], seen["score_index"]} == {0, 1}
    assert not barrier.broken

    # Two-step (--probes + --explanation-scores) stays sequential without calling score_submission.
    probes_path = tmp_path / "p.probes.json"
    scores_path = tmp_path / "s.scores.json"
    probes_path.write_text(ProbeSet(probes=fake_probes).model_dump_json())
    scores_path.write_text(fake_scores.model_dump_json())
    seq_seen = {}

    def seq_review_probes(reviewer, sub, probes_file, n_probes, full_snippets, latents):
        seq_seen["probes_file"] = probes_file
        return fake_probes

    monkeypatch.setattr(cli_review, "review_probes", seq_review_probes)
    monkeypatch.setattr(
        cli_score,
        "score_submission",
        lambda *_a: (_ for _ in ()).throw(AssertionError("must not score in two-step mode")),
    )
    res_seq = CliRunner().invoke(
        cli,
        [
            "verify",
            "--audit-file",
            str(sub_path),
            "--probes",
            str(probes_path),
            "--explanation-scores",
            str(scores_path),
            "--agent-model",
            "external/reviewer",
            "--wiki-dir",
            "",
            "--out",
            str(tmp_path / "out2.json"),
        ],
    )
    assert res_seq.exit_code == 0, res_seq.output
    assert seq_seen["probes_file"] == probes_path


def test_costs_recording_is_thread_safe():
    """Concurrent add_stage and add_call calls keep every entry without races."""
    costs.reset()

    def worker(i: int) -> None:
        costs.add_stage(f"s{i}", 0.1)
        costs.add_call(LLMCall(agent="judge", model="m"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(20)))
    got = costs.measured()
    assert len(got.stages) == 20 and len(got.llm_calls) == 20
    costs.reset()
    assert costs.measured().stages == [] and costs.measured().llm_calls == []


def test_draw_steps_places_both_prompts_before_parallel_subagent_launch():
    """Subagent steps emit review and judge prompts first, then launch all three in parallel."""
    cand = Candidate(
        kind="independent_review",
        model="m/a",
        slug="m/a/L0/N1-positive",
        weight=1.0,
        rationale="r",
        commands=[],
        record="wiki/experiments/m--a/L0/N1-positive/1.json",
    )
    plan = Plan(seed=7, choice=cand, candidates=[cand], explored=False)
    rendered = draw_steps.render(draw_steps.steps(plan, corpus="c.jsonl"))
    i_rev_prompt = rendered.index("--emit-prompt")
    i_score_task = rendered.index("--emit-task")
    i_parallel = rendered.index("in parallel")
    i_check = rendered.index("--check-probes")
    i_score = rendered.index("--task exchange/")
    assert i_rev_prompt < i_score_task < i_parallel < i_check < i_score
