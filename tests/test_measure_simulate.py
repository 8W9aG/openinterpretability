"""Tests for held-in Jev draft simulation (issue #9220)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import click
import pytest

from openinterpretability.agents import jev
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.schemas import (
    BUILTIN_CORPUS,
    ActivatingExample,
    ExperimentProvenance,
    NeuronIdentifier,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.harness.explanation_scores import Window
from openinterpretability.scans.measure_simulate import (
    _balance_buckets,
    _bucket_recall,
    _fill_corpus_buckets,
    _score_probs,
    _seed_active_windows,
    crop_example,
    format_simulation_report,
    resolve_scan_corpus,
    sample_scan_windows,
    simulate_explanation,
    simulate_windows,
)

IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")


def _evidence(
    scale: float = 4.0,
    *,
    top_texts: list[str] | None = None,
    weak_texts: list[str] | None = None,
    corpus_week: str | None = None,
) -> ScanEvidence:
    top_examples = [
        ActivatingExample(
            text=t,
            tokens=[t],
            activations=[scale],
            max_activation=scale,
            max_token_index=0,
        )
        for t in (top_texts if top_texts is not None else ["top cat"])
    ]
    weak_examples = [
        ActivatingExample(
            text=t,
            tokens=[t],
            activations=[scale * 0.35],
            max_activation=scale * 0.35,
            max_token_index=0,
        )
        for t in (weak_texts or [])
    ]
    prov = (
        ExperimentProvenance(
            dtype="float32",
            corpus="weekly",
            corpus_week=corpus_week,
            n_snippets=1,
            tokens_scanned=10,
            selection="random",
            harness_version="0.7.0",
        )
        if corpus_week is not None
        else None
    )
    return ScanEvidence(
        identifier=IDENT,
        top_examples=top_examples,
        weak_band_examples=weak_examples,
        first_token_floor=False,
        provenance=prov,
    )


def _window(text: str, peak: float) -> Window:
    toks = text.split() or [text]
    return Window(text=text, tokens=toks, activations=[peak] * len(toks))


def test_crop_example_boundaries_and_empty():
    empty = SimpleNamespace(tokens=[], text="fallback text", max_token_index=0)
    assert crop_example(empty, window_tokens=4) == "fallback text"

    toks = [f"t{i} " for i in range(40)]
    ex_start = SimpleNamespace(tokens=toks, text="".join(toks), max_token_index=2)
    assert crop_example(ex_start, window_tokens=10) == "".join(toks[:10])

    ex_end = SimpleNamespace(tokens=toks, text="".join(toks), max_token_index=99)
    assert crop_example(ex_end, window_tokens=10) == "".join(toks[30:40])

    ex_mid = SimpleNamespace(tokens=toks, text="".join(toks), max_token_index=30)
    # WEAK_BEFORE is 24 -> lo = 6, hi = 38 for 32 tokens.
    assert crop_example(ex_mid, window_tokens=32) == "".join(toks[6:38])


def test_resolve_scan_corpus_explicit_weekly_and_builtin(tmp_path, monkeypatch):
    explicit = tmp_path / "custom.txt"
    explicit.write_text("alpha line\nbeta line\n", encoding="utf-8")
    ev = _evidence(corpus_week="2026-W49")
    texts, name = resolve_scan_corpus(ev, explicit)
    assert texts == ["alpha line", "beta line"]
    assert name == "custom.txt"

    # Weekly cache hit takes priority over exchange weekly path.
    cache_file = tmp_path / "cache.jsonl"
    cache_file.write_text(json.dumps({"text": "from cache"}) + "\n", encoding="utf-8")
    weekly_file = tmp_path / "weekly.jsonl"
    weekly_file.write_text(json.dumps({"text": "from weekly"}) + "\n", encoding="utf-8")
    seen_args: list[tuple[str, str]] = []

    def fake_cache(m: str, w: str):
        seen_args.append((m, w))
        return cache_file

    monkeypatch.setattr("openinterpretability.corpora.weekly_corpus.cache_path", fake_cache)
    monkeypatch.setattr(
        "openinterpretability.corpora.weekly_corpus.weekly_path", lambda m, w: weekly_file
    )
    texts, name = resolve_scan_corpus(ev)
    assert texts == ["from cache"]
    assert name == "cache.jsonl"
    assert seen_args == [(IDENT.model_name, "2026-W49")]

    # Missing cache falls through to weekly exchange file.
    missing = tmp_path / "does-not-exist.jsonl"
    monkeypatch.setattr(
        "openinterpretability.corpora.weekly_corpus.cache_path", lambda m, w: missing
    )
    texts, name = resolve_scan_corpus(ev)
    assert texts == ["from weekly"]
    assert name == "weekly.jsonl"

    # Both missing -> built-in corpus fallback.
    monkeypatch.setattr(
        "openinterpretability.corpora.weekly_corpus.weekly_path", lambda m, w: missing
    )
    texts, name = resolve_scan_corpus(ev)
    assert len(texts) > 0
    assert name == BUILTIN_CORPUS

    # No provenance (or missing provenance attribute) -> built-in corpus fallback.
    texts2, name2 = resolve_scan_corpus(_evidence(corpus_week=None))
    assert texts2 == texts
    assert name2 == name
    texts3, name3 = resolve_scan_corpus(SimpleNamespace())
    assert texts3 == texts
    assert name3 == BUILTIN_CORPUS


def test_seed_and_fill_buckets_and_balancing(monkeypatch):
    # Blank/duplicate seeds skip measure_windows completely.
    called: list[list[str]] = []

    def fake_measure(_runner, texts, _unit, batch_size=32):
        called.append(list(texts))
        scores = {
            "top1": 3.5,
            "top2": 3.0,
            "weak1": 1.5,
            "weak2": 1.2,
            "weak3": 1.1,
            "cold_seed": 0.2,
            "inact1": 0.1,
            "inact2": 0.0,
            "inact3": 0.05,
            "inact4": 0.02,
        }
        return [_window(t, scores[t]) for t in texts]

    monkeypatch.setattr(
        "openinterpretability.scans.measure_simulate_windows.measure_windows", fake_measure
    )

    blank_ev = ScanEvidence(
        identifier=IDENT,
        top_examples=[
            ActivatingExample(
                text="   ", tokens=["   "], activations=[4.0], max_activation=4.0, max_token_index=0
            )
        ],
    )
    assert _seed_active_windows(None, None, blank_ev, 2.0, 1.0, 32, set()) == ([], [])
    assert called == []

    ev = _evidence(4.0, top_texts=["top1", "cold_seed", "top1"], weak_texts=["weak1"])
    seen: set[str] = set()
    top_b, weak_b = _seed_active_windows(None, None, ev, 2.0, 1.0, 32, seen)
    assert [w.text for w in top_b] == ["top1"]
    assert [w.text for w in weak_b] == ["weak1"]
    assert seen == {"top1", "cold_seed", "weak1"}

    # Corpus scanning fills buckets, skips duplicates, and breaks early once full.
    monkeypatch.setattr(
        "openinterpretability.scans.measure_simulate_windows.cut_windows",
        lambda _r, texts, _wt: list(texts),
    )
    monkeypatch.setattr("openinterpretability.scans.measure_simulate_windows.SCAN_CHUNK_SIZE", 2)
    called.clear()
    corpus = ["top2", "weak2", "inact1", "inact2", "inact3", "inact4"]
    inact_b = _fill_corpus_buckets(
        None, None, corpus, 2.0, 1.0, (2, 2, 2), top_b, weak_b, 32, 10, seen, random.Random(0)
    )
    assert len(top_b) >= 2
    assert len(weak_b) >= 2
    assert len(inact_b) >= 2
    # Non-overlapping chunks of size 2 measure each corpus window at most once.
    measured_corpus = [t for batch in called for t in batch]
    assert len(measured_corpus) == len(set(measured_corpus))
    assert len(inact_b) <= 4

    # Single-window corpus must include index 0 (kills range(1, ...) start bug).
    one_inact = _fill_corpus_buckets(
        None, None, ["inact1"], 2.0, 1.0, (1, 1, 1), [], [], 32, 10, set(), random.Random(0)
    )
    assert [w.text for w in one_inact] == ["inact1"]

    # Shortfall in top is filled by extra weak; shortfall in weak is filled by extra top.
    rows1, nt1, nw1, ni1 = _balance_buckets(
        [_window("t1", 3.5)],
        [_window("w1", 1.5), _window("w2", 1.4), _window("w3", 1.3)],
        [_window("i1", 0.1), _window("i2", 0.1), _window("i3", 0.1), _window("i4", 0.1)],
        target_active=4,
        threshold=1.0,
        rng=random.Random(0),
    )
    assert (nt1, nw1, ni1) == (1, 3, 4)
    assert len(rows1) == 8

    rows2, nt2, nw2, ni2 = _balance_buckets(
        [_window("t1", 3.5), _window("t2", 3.4), _window("t3", 3.3)],
        [_window("w1", 1.5)],
        [_window("i1", 0.1), _window("i2", 0.1), _window("i3", 0.1), _window("i4", 0.1)],
        target_active=4,
        threshold=1.0,
        rng=random.Random(0),
    )
    assert (nt2, nw2, ni2) == (3, 1, 4)
    assert len(rows2) == 8

    # Zero active windows falls back to up to target_active inactive windows.
    rows3, nt3, nw3, ni3 = _balance_buckets(
        [],
        [],
        [_window("i1", 0.1), _window("i2", 0.1), _window("i3", 0.1)],
        target_active=2,
        threshold=1.0,
        rng=random.Random(0),
    )
    assert (nt3, nw3, ni3) == (0, 0, 2)
    assert all(not r["active"] for r in rows3)


def test_sample_and_simulate_explanation_end_to_end(monkeypatch):
    from openinterpretability.core import costs

    with pytest.raises(click.ClickException, match="no positive max activation"):
        sample_scan_windows(None, _evidence(0.0), ReviewPolicy())
    with pytest.raises(click.ClickException, match="no positive max activation"):
        sample_scan_windows(None, SimpleNamespace(top_examples=[]), ReviewPolicy())

    scores = {
        "top a": 3.6,
        "weak b": 1.4,
        "cold c": 0.2,
        "cold d": 0.1,
        "cold e": 0.05,
        "cold f": 0.04,
    }
    measure_calls: list[list[str]] = []

    def fake_measure(_r, texts, _u, batch_size=32):
        measure_calls.append(list(texts))
        return [_window(t, scores[t]) for t in texts]

    monkeypatch.setattr(
        "openinterpretability.scans.measure_simulate_windows.cut_windows",
        lambda _r, texts, _wt: list(texts),
    )
    monkeypatch.setattr(
        "openinterpretability.scans.measure_simulate_windows.measure_windows", fake_measure
    )
    monkeypatch.setattr("openinterpretability.scans.measure_simulate_windows.SCAN_CHUNK_SIZE", 2)
    ev = _evidence(4.0, top_texts=["top a"], weak_texts=["weak b"])
    sample = sample_scan_windows(
        None,
        ev,
        ReviewPolicy(),
        texts=["cold c", "cold d", "cold e", "cold f"],
        n_windows=4,
        seed=7,
    )
    assert sample["unit"] == str(IDENT)
    assert sample["corpus"] == "provided"
    assert sample["scale"] == 4.0
    assert sample["threshold"] == 1.0
    assert (sample["n_top"], sample["n_weak"], sample["n_inactive"]) == (1, 1, 2)
    assert len(sample["windows"]) == 4
    # Early break stops after 1 seed batch + 1 corpus chunk of 2 inactives (not all 4).
    assert len(measure_calls) == 2

    # n_windows=2 keeps target_active=1 (1 active + 1 inactive).
    tiny = sample_scan_windows(
        None, ev, ReviewPolicy(), texts=["cold c", "cold d"], n_windows=2, seed=7
    )
    assert len(tiny["windows"]) == 2
    assert tiny["n_top"] + tiny["n_weak"] == 1
    assert tiny["n_inactive"] == 1

    seen_payloads: list[dict] = []

    def transport(payload: dict, _key: str) -> dict:
        seen_payloads.append(payload)
        answers = {}
        for idx, row in enumerate(sample["windows"], 1):
            p = 0.9 if row["bucket"] == "top" else (0.5 if row["bucket"] == "weak_band" else 0.1)
            answers[f"t{idx}"] = {"noul": p}
        return {"answers": answers, "usage": {"input_tokens": 120, "output_tokens": 4}}

    monkeypatch.setenv(jev.API_KEY_ENV, "test-key")
    costs.reset()
    report = simulate_windows(ev, "fires on top and weak", sample, transport=transport)
    ledger = costs.measured()
    assert len(seen_payloads) == 1
    assert ledger.llm_calls[0].agent == "proposer"
    assert (
        "Does the neuron fire on at least one token"
        in seen_payloads[0]["questions"]["t1"]["instructions"]
    )
    assert report["n_active"] == 2
    assert report["n_inactive"] == 2
    assert report["auroc"] == 1.0
    assert report["balanced_accuracy"] == 1.0
    assert report["true_positive_rate"] == 1.0
    assert report["specificity"] == 1.0
    assert report["top_recall"] == 1.0
    assert report["weak_band_recall"] == 1.0
    assert report["threshold"] == jev.SIMULATION_THRESHOLD

    # Partial bucket recall distinguishes division from multiplication (1 of 2 = 0.5).
    two_top = [
        {"text": "a", "tokens": ["a"], "peak": 3.5, "active": True, "bucket": "top"},
        {"text": "b", "tokens": ["b"], "peak": 3.0, "active": True, "bucket": "top"},
    ]
    assert _bucket_recall([0.9, 0.1], two_top, "top", 0.45) == 0.5

    # simulate_explanation combines sampling and Jev scoring cleanly.
    report2 = simulate_explanation(
        None,
        ev,
        "fires on top and weak",
        ReviewPolicy(),
        texts=["cold c", "cold d", "cold e", "cold f"],
        n_windows=4,
        seed=7,
        transport=transport,
    )
    assert report2 == report

    # Empty sample returns None scores without calling Jev.
    empty_sample = dict(sample, windows=[], n_top=0, n_weak=0, n_inactive=0)
    empty_rep = simulate_windows(
        ev, "x", empty_sample, transport=lambda _p, _k: pytest.fail("no call")
    )
    assert empty_rep["auroc"] is None
    assert empty_rep["balanced_accuracy"] is None
    assert empty_rep["top_recall"] is None
    assert "AUROC n/a" in format_simulation_report(empty_rep)

    # One-class sample (inactive only) computes specificity and sets AUROC to None.
    # Boundary check: p == threshold counts as predicted active (false positive on inactive).
    inact_only = [
        {"text": "c1", "tokens": ["c1"], "peak": 0.1, "active": False, "bucket": "inactive"},
        {"text": "c2", "tokens": ["c2"], "peak": 0.1, "active": False, "bucket": "inactive"},
    ]
    scored = _score_probs([0.2, 0.45], inact_only, 0.45)
    assert scored["auroc"] is None
    assert scored["true_positive_rate"] is None
    assert scored["specificity"] == 0.5
    assert scored["balanced_accuracy"] == 0.5
    assert _bucket_recall([0.2, 0.8], inact_only, "top", 0.45) is None


def test_format_simulation_report_and_agent_error(monkeypatch):
    text = format_simulation_report(
        {
            "unit": str(IDENT),
            "corpus": "demo",
            "model": jev.MODEL,
            "threshold": jev.SIMULATION_THRESHOLD,
            "n_windows": 100,
            "n_active": 50,
            "n_inactive": 50,
            "n_top": 25,
            "n_weak": 25,
            "auroc": 0.78,
            "balanced_accuracy": 0.70,
            "true_positive_rate": 0.68,
            "specificity": 0.72,
            "top_recall": 0.80,
            "weak_band_recall": 0.56,
        }
    )
    assert "Jev draft simulation (typesafe/jev-latest, threshold 0.45)." in text
    assert "Windows: 100 (25 top, 25 weak band, 50 inactive; corpus demo)." in text
    assert "AUROC 0.78  balanced accuracy 0.70  TPR 0.68  specificity 0.72" in text
    assert "Recall: top 0.80, weak band 0.56" in text

    # Propagates AgentError from Jev transport cleanly.
    ev = _evidence(4.0)
    sample = {
        "unit": str(IDENT),
        "corpus": "demo",
        "scale": 4.0,
        "threshold": 1.0,
        "n_top": 1,
        "n_weak": 0,
        "n_inactive": 1,
        "windows": [
            {"text": "a", "tokens": ["a"], "peak": 4.0, "active": True, "bucket": "top"},
            {"text": "b", "tokens": ["b"], "peak": 0.1, "active": False, "bucket": "inactive"},
        ],
    }
    monkeypatch.setenv(jev.API_KEY_ENV, "k")

    def boom(_p, _k):
        raise AgentError("network down")

    with pytest.raises(AgentError, match="network down"):
        simulate_windows(ev, "exp", sample, transport=boom)
