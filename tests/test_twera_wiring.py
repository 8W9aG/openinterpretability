"""The TWERA and raw-weight wiring rankings of #8852, against the activations reading."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("twera_wiring", ROOT / "scripts" / "twera_wiring.py")
tw = importlib.util.module_from_spec(spec)
sys.modules["twera_wiring"] = tw
spec.loader.exec_module(tw)


def test_top_keys_orders_by_magnitude_then_key():
    scores = {(1, 0): 2.0, (0, 5): -2.0, (0, 1): 1.0}
    assert tw.top_keys(scores, k=2) == [(0, 5), (1, 0)]


def test_overlap_counts_shared_keys_of_the_reference():
    assert tw.overlap([(0, 0), (0, 1)], [(0, 1), (0, 2), (0, 3), (0, 4)]) == 0.25
    assert math.isnan(tw.overlap([(0, 0)], []))


def test_ranks_average_ties():
    assert sys.modules["twera_stats"]._ranks(np.array([2.0, 2.0, 1.0, 5.0])).tolist() == [
        2.5,
        2.5,
        1.0,
        4.0,
    ]


def test_spearman_is_nan_when_too_short_or_constant():
    assert math.isnan(tw.spearman([1, 2], [1, 2]))
    assert math.isnan(tw.spearman([1, 2, 3], [4, 4, 4]))
    assert tw.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_agreement_gives_missing_activations_zero():
    method = {(0, i): float(5 - i) for i in range(5)}
    activations = {(0, 0): 1.0, (0, 1): 0.5, (0, 2): 0.2}
    out = tw.agreement(method, activations, k=3)
    assert out["overlap"] == 1.0
    assert out["spearman"] == pytest.approx(1.0)
    assert out["spearman_all"] > 0.8


def test_twera_upstream_and_downstream_pick_the_stronger_pole():
    raw = {(1, 0): 2.0, (1, 1): -1.0}
    assert tw.twera_upstream(raw, {(1, 0): -1.0, (1, 1): 2.0}) == {(1, 0): -2.0, (1, 1): -2.0}
    down = tw.twera_downstream(raw, {(1, 0): 1.0, (1, 1): 0.0}, {(1, 0): 0.5, (1, 1): 3.0})
    assert down == {(1, 0): 2.0, (1, 1): 3.0}


def test_factors_of_inverts_twera_and_guards_zero_weights():
    assert tw.factors_of({(0, 0): 4.0, (0, 1): 0.0}, {(0, 0): 2.0, (0, 1): 9.0}) == {
        (0, 0): 0.5,
        (0, 1): 0.0,
    }


def test_shuffled_keeps_the_factors_and_moves_them():
    raw = {(0, i): 1.0 for i in range(20)}
    factors = {(0, i): float(i) for i in range(20)}
    out = tw.shuffled(raw, factors, random.Random(1))
    assert sorted(out.values()) == sorted(factors.values())
    assert out != factors


def test_compare_null_is_nan_when_the_reading_is_empty():
    raw = {(0, i): float(i + 1) for i in range(4)}
    out = tw.compare(raw, raw, {}, seed=0, shuffles=3)
    assert math.isnan(out["raw"]["overlap"]) and math.isnan(out["null"]["overlap"])


def test_compare_null_averages_the_shuffles():
    raw = {(0, i): 1.0 for i in range(30)}
    twera = {(0, i): float(i) for i in range(30)}
    act = {(0, i): float(i) for i in range(20, 30)}
    out = tw.compare(raw, twera, act, seed=3, shuffles=5)
    assert out["twera"]["overlap"] == 1.0
    assert 0 <= out["null"]["overlap"] < 1.0


def test_bootstrap_interval_contains_the_mean_and_is_seeded():
    values = [0.1, 0.4, 0.2, 0.9, float("nan")]
    first = tw.bootstrap(values, n=200)
    assert first == tw.bootstrap(values, n=200)
    assert first["n"] == 4 and first["low"] <= first["mean"] <= first["high"]
    assert math.isnan(tw.bootstrap([float("nan")])["mean"])


def _part(raw, twera):
    agree = {m: v for m, v in zip(tw.MEASURES, (raw, raw, raw), strict=True)}
    better = {m: v for m, v in zip(tw.MEASURES, (twera, twera, twera), strict=True)}
    return {"raw": agree, "twera": better, "null": agree}


def test_summarise_groups_by_model_and_skips_missing_directions():
    rows = [
        {"model": "a", "upstream": _part(0.1, 0.3), "downstream": None},
        {"model": "b", "upstream": _part(0.2, 0.2), "downstream": _part(0.5, 0.4)},
    ]
    out = tw.summarise(rows)
    assert out["all"]["units"] == 2 and out["a"]["units"] == 1
    up = out["all"]["upstream"]["overlap"]
    assert up["twera_minus_raw"]["mean"] == pytest.approx(0.1)
    assert up["twera_minus_null"]["n"] == 2
    assert out["all"]["downstream"]["overlap"]["twera"]["n"] == 1
    assert out["a"]["downstream"]["overlap"]["raw"]["n"] == 0


def test_parse_pole_reads_a_neuron_and_refuses_a_head():
    assert tw.parse_pole("L3/N12-positive") == (3, 12, "positive")
    with pytest.raises(ValueError, match="not a neuron pole"):
        tw.parse_pole("L3/H2")


def _record(root: Path, unit: str, time: str, status: str, wiring: bool) -> None:
    path = root / unit / f"{time}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    verdict = {"status": status, "wiring": {"method": "activations"} if wiring else None}
    path.write_text(json.dumps({"verdict": verdict}))


def test_sample_paths_takes_newest_verified_with_a_reading(tmp_path):
    root = tmp_path / "experiments" / "org--m"
    _record(root, "L0/N1-positive", "20260101T000000Z", "VERIFIED", True)
    _record(root, "L0/N1-positive", "20260102T000000Z", "REJECTED", True)  # newest: not taken
    _record(root, "L0/N2-negative", "20260101T000000Z", "VERIFIED", False)  # backfilled
    _record(root, "L1/N3-positive", "20260101T000000Z", "VERIFIED", False)  # no reading
    _record(root, "L1/N4-positive", "20260101T000000Z", "VERIFIED", True)
    picked = tw.sample_paths(tmp_path, {"org--m/L0/N2-negative"}, ["org/m"], 5, seed=0)
    assert [str(p.relative_to(root).parent) for p in picked] == [
        "L0/N2-negative",
        "L1/N4-positive",
    ]
    assert len(tw.sample_paths(tmp_path, {"org--m/L0/N2-negative"}, ["org/m"], 1, 0)) == 1
    assert tw.sample_paths(tmp_path, set(), ["org/other"], 5, seed=0) == []


class _Tokenizer:
    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


def test_windows_cut_whole_windows_and_stop_at_the_budget():
    assert tw.windows(["abcdefg", "hij"], _Tokenizer(), width=3, tokens=100) == [
        [97, 98, 99],
        [100, 101, 102],
        [104, 105, 106],
    ]
    assert tw.windows(["abcdefg"], _Tokenizer(), width=3, tokens=3) == [[97, 98, 99]]


class _Runner:
    """Two layers of two neurons; the activations are the token ids, signed by layer."""

    n_layers = 2

    def layer_activations(self, tokens, layers):
        t = tokens.float().unsqueeze(-1)
        return {0: torch.cat([t, -t], -1), 1: torch.cat([t - 2, 2 * t], -1)}


def test_coactivation_sums_skip_position_zero():
    co = tw.coactivation(_Runner(), [(0, 0, "positive"), (1, 0, "negative")], [[9, 1, 3]])
    # Positions 1 and 2: layer 0 is [1, -1], [3, -3]; layer 1 is [-1, 2], [1, 6].
    assert co["offsets"].tolist() == [0, 2, 4]
    assert co["strength"].tolist() == [4.0, 1.0]
    assert co["signed"][:, 0].tolist() == [10.0, -10.0, 2.0, 20.0]
    assert co["positive"][:, 1].tolist() == [1.0, 0.0, 0.0, 2.0]
    assert co["negative"][:, 1].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert co["positive_sum"].tolist() == [4.0, 0.0, 1.0, 8.0]
    assert co["negative_sum"].tolist() == [0.0, 4.0, 1.0, 0.0]


def test_coactivation_adds_batches():
    one = tw.coactivation(_Runner(), [(0, 0, "positive")], [[0, 1, 2]] * 20)
    assert one["strength"].tolist() == [60.0]


def test_unit_factors_guard_zero_sums():
    co = {
        "strength": np.array([0.0]),
        "signed": np.array([[1.0]]),
        "positive": np.array([[1.0]]),
        "negative": np.array([[1.0]]),
        "positive_sum": np.array([0.0]),
        "negative_sum": np.array([0.0]),
        "offsets": np.array([0, 1]),
    }
    assert tw.unit_factors(co, 0, [(0, 0)]) == ({(0, 0): 0.0}, {(0, 0): 0.0}, {(0, 0): 0.0})


def _wiring(method, up, down):
    from openinterpretability.core.wiring import Wiring, WiringEdge

    def edge(key, w):
        return WiringEdge(kind="mlp_neuron", layer=key[0], index=key[1], weight=w)

    return Wiring(
        method=method,
        upstream_neurons=[edge(k, w) for k, w in up.items()],
        downstream_neurons=[edge(k, w) for k, w in down.items()],
        prompts=3,
    )


def test_edges_reads_one_direction():
    wiring = _wiring("weights", {(0, 1): 0.5}, {(2, 3): -1.0})
    assert tw.edges(wiring, "upstream") == {(0, 1): 0.5}
    assert tw.edges(wiring, "downstream") == {(2, 3): -1.0}


def _fake_record(slug="org--m/L1/N0-positive"):
    from openinterpretability.core.schemas import ReviewPolicy

    sub = SimpleNamespace(
        identifier=SimpleNamespace(model_name="org/m", slug=slug), max_activation=2.0
    )
    verdict = SimpleNamespace(policy=ReviewPolicy())
    return SimpleNamespace(submission=sub, verdict=verdict)


@pytest.fixture
def harness(monkeypatch):
    """Stub the model-facing functions that :func:`unit_row` calls."""
    import openinterpretability.harness.readouts.wiring as wiring
    import openinterpretability.harness.readouts.wiring_activations as wa
    import openinterpretability.harness.units as units
    import openinterpretability.wiring_backfill as wb

    state = {
        "weights": _wiring("weights", {(0, 0): 2.0, (0, 1): 1.0}, {}),
        "act": _wiring("activations", {(0, 1): 1.0}, {}),
        "stored": None,
        "calls": [],
    }
    monkeypatch.setattr(units, "submission_unit", lambda sub: "unit")
    monkeypatch.setattr(wiring, "weight_wiring", lambda runner, unit, k: state["weights"])

    def act(runner, unit, prompts, threshold, k):
        state["calls"].append((prompts, threshold, k))
        return state["act"]

    monkeypatch.setattr(wa, "activation_wiring", act)
    monkeypatch.setattr(wb, "review_prompts", lambda record: ["p"])
    monkeypatch.setattr(wb, "row_key", lambda r: (r.submission.identifier.slug, "e1"))
    monkeypatch.setattr(wb, "record_wiring", lambda record, rows: (None, state["stored"], False))
    return state


CO = {
    "strength": np.array([1.0]),
    "signed": np.array([[0.0], [3.0], [0.0]]),
    "positive": np.zeros((3, 1)),
    "negative": np.zeros((3, 1)),
    "positive_sum": np.ones(3),
    "negative_sum": np.ones(3),
    "offsets": np.array([0, 2, 3]),
}


def test_unit_row_compares_and_records_the_stored_overlap(harness):
    from openinterpretability.core.schemas import ReviewPolicy

    harness["stored"] = _wiring("activations", {(0, 1): 1.0}, {})
    row = tw.unit_row(None, _fake_record(), CO, 0, {})
    assert row["slug"] == "org--m/L1/N0-positive" and row["experiment_id"] == "e1"
    assert row["prompts"] == 3 and row["downstream"] is None
    up = row["upstream"]
    assert up["twera"]["overlap"] == 1.0 and up["stored_overlap"] == 1.0
    assert up["top"]["raw"][0] == [0, 0] and up["top"]["twera"][0] == [0, 1]
    assert up["top"]["activations"] == [[0, 1]]
    prompts, threshold, k = harness["calls"][0]
    fraction = ReviewPolicy().activation_threshold
    assert prompts == ["p"] and threshold == pytest.approx(2.0 * fraction) and k == tw.ALL


def test_unit_row_downstream_and_no_stored_reading(harness):
    harness["weights"] = _wiring("weights", {}, {(0, 0): 1.0, (0, 1): 1.0})
    harness["act"] = _wiring("activations", {}, {(0, 1): 1.0})
    co = dict(CO, positive=np.array([[0.0], [2.0], [0.0]]))
    row = tw.unit_row(None, _fake_record(), co, 0, {})
    assert row["upstream"] is None
    assert row["downstream"]["twera"]["overlap"] == 1.0
    assert "stored_overlap" not in row["downstream"]


def test_unit_row_skips_a_unit_that_never_fires(harness):
    harness["act"] = None
    row = tw.unit_row(None, _fake_record(), CO, 0, {})
    assert "never" not in row and row["skipped"].startswith("the unit reached")


def test_stored_activations_reads_the_record_wiring(harness):
    harness["stored"] = "reading"
    assert tw.stored_activations(_fake_record(), {}) == "reading"


def test_main_writes_rows_and_summary(tmp_path, monkeypatch, harness):
    from click.testing import CliRunner

    import openinterpretability.cli as cli
    import openinterpretability.core.schemas as schemas

    root = tmp_path / "wiki" / "experiments" / "org--m"
    _record(root, "L1/N0-positive", "20260101T000000Z", "VERIFIED", True)
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(json.dumps({"text": "abcdef"}) + "\n\n")
    record = _fake_record()
    record.submission.provenance = SimpleNamespace(dtype=None, model_revision="r")

    class _Model:
        @staticmethod
        def model_validate_json(text):
            return record

    loaded = []

    def load(model, device, dtype, revision):
        loaded.append((model, device, dtype, revision))
        runner = _Runner()
        runner.tokenizer = _Tokenizer()
        return runner

    monkeypatch.setattr(schemas, "AuditRecord", _Model)
    monkeypatch.setattr(cli, "_load_runner", load)
    monkeypatch.setattr(tw, "WINDOW", 3)
    monkeypatch.setattr(tw, "windows", lambda texts, tok: [[1, 2, 3]])
    harness["stored"] = _wiring("activations", {(0, 1): 1.0}, {})
    out, summary = tmp_path / "rows.jsonl", tmp_path / "summary.json"
    result = CliRunner().invoke(
        tw.main,
        [
            "--wiki", str(tmp_path / "wiki"),
            "--corpus", str(corpus),
            "--backfill", str(tmp_path / "none.jsonl"),
            "--out", str(out),
            "--summary", str(summary),
            "--model", "org/m",
            "--model", "org/empty",
            "--device", "cpu",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert loaded == [("org/m", "cpu", "float32", "r")]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["slug"] for r in rows] == ["org--m/L1/N0-positive"]
    report = json.loads(summary.read_text())
    assert report["sampled"] == 1 and report["skipped"] == 0
    assert report["stored_overlap"]["mean"] == 1.0
    assert report["by_model"]["all"]["units"] == 1
