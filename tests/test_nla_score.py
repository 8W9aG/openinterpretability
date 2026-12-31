"""Tests for NLA judge scoring helpers and CLI (scripts/nla_score.py, #8917)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import archive_record
from openinterpretability.core.analysis.explanation import ExplanationScores, ScoredWindow
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.explanation_scores import finalize_scores

_SCRIPTS = Path(__file__).parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


score_lib = _load("nla_score_lib")
score_cli = _load("nla_score")


def _make_scores(
    slug: str, judge_model: str | None = "external/claude-haiku-5-5"
) -> ExplanationScores:
    return finalize_scores(
        ExplanationScores(
            slug=slug,
            explanation="Fires on cats.",
            threshold=1.0,
            window_tokens=6,
            quantiles=1,
            quantile_edges=[1.0, 5.0],
            seed=0,
            corpus="pile",
            candidate_windows=10,
            active_windows=2,
            judge_model=judge_model,
            detection_windows=[
                ScoredWindow(
                    text="The cat sat",
                    tokens=["The", " cat", " sat"],
                    activations=[0.0, 4.0, 0.1],
                    quantile=0,
                    label=True,
                    judged=True,
                ),
                ScoredWindow(
                    text="A red car",
                    tokens=["A", " red", " car"],
                    activations=[0.0, 0.0, 0.0],
                    label=False,
                    judged=False,
                ),
            ],
            fuzzing_windows=[
                ScoredWindow(
                    text="The cat sat",
                    tokens=["The", " cat", " sat"],
                    activations=[0.0, 4.0, 0.1],
                    highlighted=[1],
                    label=True,
                    judged=True,
                ),
                ScoredWindow(
                    text="The cat sat",
                    tokens=["The", " cat", " sat"],
                    activations=[0.0, 4.0, 0.1],
                    highlighted=[2],
                    label=False,
                    judged=False,
                ),
            ],
        )
    )


def _make_record(
    base_record,
    *,
    layer: int = 4,
    neuron_idx: int = 10,
    pole: str = "positive",
    status: str = "VERIFIED",
    model_name: str = score_lib.BASE_MODEL,
    judge_model: str | None = "external/claude-haiku-5-5",
    with_scores: bool = True,
    with_examples: bool = True,
    hours: int = 0,
):
    ident = NeuronIdentifier(model_name=model_name, layer=layer, neuron_idx=neuron_idx, pole=pole)
    examples = base_record.submission.top_examples if with_examples else []
    sub = base_record.submission.model_copy(update={"identifier": ident, "top_examples": examples})
    verdict = base_record.verdict.model_copy(
        update={
            "status": status,
            "explanation_scores": _make_scores(ident.slug, judge_model) if with_scores else None,
            "timestamp": base_record.verdict.timestamp + timedelta(hours=hours),
        }
    )
    return base_record.model_copy(update={"submission": sub, "verdict": verdict})


def test_judge_matches_handles_none_exact_and_provider_prefix():
    assert not score_lib.judge_matches(None, "anthropic/claude-haiku-5-5")
    assert score_lib.judge_matches("external/claude-haiku-5-5", "external/claude-haiku-5-5")
    assert not score_lib.judge_matches("anthropic/claude-haiku-5-5", "external/claude-haiku-5-5")
    assert score_lib.judge_matches("external/claude-haiku-5-5", "anthropic/claude-haiku-5-5")
    assert not score_lib.judge_matches("external/deepseek-flash", "anthropic/claude-haiku-5-5")


def test_eligible_records_filters_deduplicates_and_counts_judges(tmp_path, record):
    old_rec = _make_record(record, layer=2, neuron_idx=1, hours=0)
    new_rec = _make_record(record, layer=2, neuron_idx=1, hours=2)
    neg_rec = _make_record(
        record, layer=5, neuron_idx=2, pole="negative", judge_model="external/deepseek-flash"
    )
    deep_rec = _make_record(record, layer=16, neuron_idx=3)
    falsified = _make_record(record, layer=3, neuron_idx=4, status="FALSIFIED")
    wrong_model = _make_record(record, layer=3, neuron_idx=5, model_name="gpt2")
    no_scores = _make_record(record, layer=3, neuron_idx=6, with_scores=False)
    no_examples = _make_record(record, layer=3, neuron_idx=7, with_examples=False)
    archive = [
        (tmp_path / "new.json", new_rec),
        (tmp_path / "old.json", old_rec),
        (tmp_path / "neg.json", neg_rec),
        (tmp_path / "deep.json", deep_rec),
        (tmp_path / "fal.json", falsified),
        (tmp_path / "wm.json", wrong_model),
        (tmp_path / "ns.json", no_scores),
        (tmp_path / "ne.json", no_examples),
    ]
    all_entries, counts = score_lib.eligible_records(archive)
    assert len(all_entries) == 2
    assert all_entries[0]["record_path"] == str(tmp_path / "new.json")
    assert counts["external/claude-haiku-5-5"] == 1
    assert counts["external/deepseek-flash"] == 1

    haiku_only, _ = score_lib.eligible_records(archive, judge_model="anthropic/claude-haiku-5-5")
    assert [e["slug"] for e in haiku_only] == [all_entries[0]["slug"]]


def test_stratified_sample_spreads_across_layers_and_handles_empty():
    assert score_lib.stratified_sample([], 5) == []
    one = [{"layer": 0, "neuron_idx": 0, "pole": "positive", "slug": "a"}]
    assert score_lib.stratified_sample(one, 0) == []
    entries = [
        {"layer": 0, "neuron_idx": idx, "pole": "positive", "slug": f"L0-N{idx}"}
        for idx in range(3)
    ] + [{"layer": 1, "neuron_idx": 0, "pole": "positive", "slug": "L1-N0"}]
    picked = score_lib.stratified_sample(entries, 3, seed=7)
    assert len(picked) == 3
    assert [e["layer"] for e in picked] == [0, 0, 1]
    assert picked == score_lib.stratified_sample(entries, 3, seed=7)


def test_signed_direction_and_matched_random_direction():
    weight = torch.tensor([[1.0, 2.0], [3.0, -4.0]])
    pos = score_lib.signed_direction(weight, 1, "positive")
    neg = score_lib.signed_direction(weight, 1, "negative")
    assert torch.allclose(pos, torch.tensor([2.0, -4.0]))
    assert torch.allclose(neg, torch.tensor([-2.0, 4.0]))
    with pytest.raises(ValueError, match="unknown pole"):
        score_lib.signed_direction(weight, 0, "both")

    r1 = score_lib.matched_random_direction(pos, "slug-a", seed=0)
    r2 = score_lib.matched_random_direction(pos, "slug-a", seed=0)
    r3 = score_lib.matched_random_direction(pos, "slug-b", seed=0)
    assert torch.allclose(r1, r2)
    assert not torch.allclose(r1, r3)
    assert pytest.approx(r1.norm().item(), rel=1e-5) == pos.norm().item()


def test_estimate_cost_skips_done_and_prices_known_model(record):
    rec = _make_record(record)
    entry = {"slug": rec.submission.identifier.slug}
    est_all = score_lib.estimate_cost([(entry, rec)], {}, "anthropic/claude-haiku-5-5", set())
    assert est_all["calls"] == 8
    assert est_all["input_tokens"] > 0
    assert est_all["output_tokens"] == 8 * score_lib.ESTIMATED_OUTPUT_TOKENS
    assert est_all["cost_usd"] is not None and est_all["cost_usd"] > 0

    est_partial = score_lib.estimate_cost(
        [(entry, rec)],
        {entry["slug"]: {"w_out": "short"}},
        "unknown/model",
        {(entry["slug"], "random_dir"), (entry["slug"], "random_token")},
    )
    assert est_partial["calls"] == 4
    assert est_partial["cost_usd"] is None


def test_score_arm_answers_summaries_and_report(tmp_path, record):
    rec = _make_record(record)
    entry = {
        "slug": rec.submission.identifier.slug,
        "experiment_id": "20261220T000000Z",
        "layer": 4,
        "neuron_idx": 10,
        "pole": "positive",
    }
    row_sig = score_lib.score_arm_answers(
        entry, rec, "w_out", "Fires on cats.", [1], [1], "anthropic/claude-haiku-5-5", cost=0.01
    )
    row_null = score_lib.score_arm_answers(
        entry,
        rec,
        "random_dir",
        "Fires on cars.",
        [2],
        [2],
        "anthropic/claude-haiku-5-5",
        cost=0.01,
    )
    assert row_sig["detection"] == 1.0
    assert row_sig["fuzzing"] == 1.0
    assert row_sig["same_judge"] is True
    assert row_null["detection"] == 0.0
    assert row_null["fuzzing"] == 0.0

    with pytest.raises(ValueError, match="only 2"):
        score_lib.score_arm_answers(
            entry, rec, "w_out", "bad", [99], [1], "anthropic/claude-haiku-5-5"
        )

    assert score_lib.read_scores(tmp_path / "missing.jsonl") == []
    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(json.dumps(row_sig) + "\n\n" + json.dumps(row_null) + "\n")
    rows = score_lib.read_scores(scores_path)
    assert len(rows) == 2

    arm_summary = score_lib.summarise_arm(rows, "w_out", "detection")
    assert arm_summary == {"n": 1, "mean": 1.0, "std": 0.0}
    assert score_lib.summarise_arm(rows, "top_token", "detection") is None

    pair = score_lib.summarise_pair(rows, "w_out", "random_dir", "detection")
    assert pair["n"] == 1 and pair["diff"] == 1.0 and pair["wins_a"] == 1
    assert score_lib.summarise_pair(rows, "top_token", "random_token", "detection") is None

    vs_agent = score_lib.summarise_vs_agent(rows, "w_out", "detection", same_judge_only=True)
    assert vs_agent["n"] == 1 and vs_agent["diff"] == 0.0 and vs_agent["sign_test_p"] is None
    assert score_lib.summarise_vs_agent(rows, "top_token", "detection") is None

    md = score_lib.render_report(rows)
    assert "# NLA detection and fuzzing scores" in md
    assert "`w_out` vs `random_dir`" in md
    assert "Measured cost: $0.0200." in md
    assert "—" in md


def test_cli_select_dry_run_emit_tasks_and_report(tmp_path, record):
    wiki_dir = tmp_path / "wiki"
    archive_record(_make_record(record), wiki_dir)
    out = tmp_path / "out"
    runner = CliRunner()

    missing = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "anthropic/claude-haiku-5-5", "--out", str(out)],
    )
    assert missing.exit_code != 0
    assert "run `select` first" in missing.output

    res = runner.invoke(
        score_cli.cli,
        ["select", "--wiki-dir", str(wiki_dir), "--n", "5", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert "Selected 1 poles" in res.output
    sample = json.loads((out / "sample.json").read_text())
    assert len(sample) == 1
    slug = sample[0]["slug"]

    dry = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "anthropic/claude-haiku-5-5", "--dry-run", "--out", str(out)],
    )
    assert dry.exit_code == 0, dry.output
    est = json.loads(dry.output)
    assert est["calls"] == 8 and est["cost_usd"] > 0

    no_readings = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "anthropic/claude-haiku-5-5", "--emit-tasks", "--out", str(out)],
    )
    assert no_readings.exit_code != 0
    assert "run `verbalize` first" in no_readings.output

    readings = {slug: {arm: f"Reading for {arm}." for arm in score_lib.ARMS}}
    (out / "readings.json").write_text(json.dumps(readings))

    emitted = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "external/claude-haiku-5-5", "--emit-tasks", "--out", str(out)],
    )
    assert emitted.exit_code == 0, emitted.output
    assert "Imported 0 rows; 4 pairs await answers" in emitted.output

    for arm in ("w_out", "random_dir"):
        task_dir = out / "tasks" / slug
        (task_dir / f"{arm}.detection.json").write_text(json.dumps({"active": [1]}))
        (task_dir / f"{arm}.fuzzing.json").write_text(json.dumps({"correct": [1]}))

    imported = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "external/claude-haiku-5-5", "--emit-tasks", "--out", str(out)],
    )
    assert imported.exit_code == 0, imported.output
    assert "Imported 2 rows; 2 pairs await answers" in imported.output

    again = runner.invoke(
        score_cli.cli,
        ["score", "--judge-model", "external/claude-haiku-5-5", "--emit-tasks", "--out", str(out)],
    )
    assert again.exit_code == 0, again.output
    assert "Imported 0 rows; 2 pairs await answers" in again.output

    rep = runner.invoke(score_cli.cli, ["report", "--out", str(out)])
    assert rep.exit_code == 0, rep.output
    assert (out / "report.md").exists()
    assert "`w_out` vs `random_dir`" in rep.output


def test_cli_verbalize_and_live_score_with_budget_cap(tmp_path, record, monkeypatch):
    wiki_dir = tmp_path / "wiki"
    archive_record(_make_record(record, layer=4, neuron_idx=10), wiki_dir)
    archive_record(_make_record(record, layer=5, neuron_idx=11, pole="negative"), wiki_dir)
    out = tmp_path / "out"
    runner = CliRunner()
    assert (
        runner.invoke(
            score_cli.cli, ["select", "--wiki-dir", str(wiki_dir), "--n", "1", "--out", str(out)]
        ).exit_code
        == 0
    )

    # Also test _pole_vectors with 2 poles when held-out corpus has only 1 row (choices fallback).
    sample_two = [
        {
            "slug": "a",
            "layer": 4,
            "neuron_idx": 10,
            "pole": "positive",
            "top_text": "hi",
            "top_token_index": 0,
        },
        {
            "slug": "b",
            "layer": 5,
            "neuron_idx": 11,
            "pole": "negative",
            "top_text": "lo",
            "top_token_index": 0,
        },
    ]

    class _Down:
        weight = torch.ones(4, 16)

    class _Layer:
        mlp = SimpleNamespace(down_proj=_Down())

    fake_base = SimpleNamespace(model=SimpleNamespace(layers=[_Layer() for _ in range(16)]))

    monkeypatch.setattr(score_cli, "load_model", lambda device=None: (None, fake_base))
    monkeypatch.setattr(score_cli, "empty_cache", lambda device: None)
    monkeypatch.setattr(
        score_cli,
        "read_rows",
        lambda sources: {"held": [{"text": "held-out text"}], "av": [], "ar": []},
    )
    monkeypatch.setattr(
        score_cli,
        "residual",
        lambda texts, layer=16, positions=None, device=None: torch.ones(len(texts), 4),
    )
    monkeypatch.setattr(score_cli, "load_av", lambda fraction, out=None, device=None: ("tok", "av"))
    monkeypatch.setattr(
        score_cli,
        "verbalize",
        lambda tok, av, vecs: [f"AV text {i}" for i in range(len(vecs))],
    )

    vecs_two = score_cli._pole_vectors(sample_two, 0, (tmp_path / "x.jsonl",), "cpu")
    assert vecs_two["w_out"].shape == (2, 4)
    assert torch.allclose(vecs_two["w_out"][0], -vecs_two["w_out"][1])
    assert vecs_two["random_token"].shape == (2, 4)

    verb = runner.invoke(
        score_cli.cli,
        ["verbalize", "--pilot-dir", str(tmp_path), "--device", "cpu", "--out", str(out)],
    )
    assert verb.exit_code == 0, verb.output
    readings = json.loads((out / "readings.json").read_text())
    slug = next(iter(readings))
    assert set(readings[slug]) == set(score_lib.ARMS)

    calls = {"n": 0}

    class _FakeJudge:
        def __init__(self, model, reasoning_effort=None):
            self.model = model
            self.reasoning_effort = reasoning_effort

        def detect(self, text, windows):
            calls["n"] += 1
            return SimpleNamespace(active=[1])

        def fuzz(self, text, windows):
            return SimpleNamespace(correct=[1])

    from openinterpretability.core.costs import ExperimentCosts, LLMCall

    monkeypatch.setattr(score_cli, "ensure_api_key", lambda model: "ANTHROPIC_API_KEY")
    monkeypatch.setattr(score_cli, "ExplanationJudge", _FakeJudge)
    monkeypatch.setattr(
        score_cli.cost_tracker,
        "measured",
        lambda: ExperimentCosts(
            llm_calls=[LLMCall(agent="judge", model="anthropic/claude-haiku-5-5", cost_usd=0.6)]
        ),
    )

    fallback_call = LLMCall(
        agent="judge",
        model="deepseek/deepseek-flash",
        prompt_tokens=1000,
        cached_tokens=200,
        completion_tokens=100,
    )
    assert score_lib.measured_pair_cost([fallback_call], "deepseek/deepseek-flash") > 0.0

    live = runner.invoke(
        score_cli.cli,
        [
            "score",
            "--judge-model",
            "anthropic/claude-haiku-5-5",
            "--max-dollars",
            "1.0",
            "--out",
            str(out),
        ],
    )
    assert live.exit_code == 0, live.output
    assert "Scored 2 pairs" in live.output
    assert "stopped at --max-dollars cap" in live.output
    assert calls["n"] == 2

    live2 = runner.invoke(
        score_cli.cli,
        [
            "score",
            "--judge-model",
            "anthropic/claude-haiku-5-5",
            "--max-dollars",
            "5.0",
            "--out",
            str(out),
        ],
    )
    assert live2.exit_code == 0, live2.output
    assert "Scored 2 pairs" in live2.output
    assert "stopped" not in live2.output
    assert len(score_lib.read_scores(out / "scores.jsonl")) == 4
