"""The interference report's helpers: studied units and directly edited neurons (#5230)."""

from __future__ import annotations

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.paths import experiments_dir
from openinterpretability.interference import keep, report
from openinterpretability.interference.units import Stats
from openinterpretability.patches.schema import Op

MODEL = "Qwen/Qwen2.5-0.5B"


def test_studied_reads_each_layer_and_neuron_with_an_experiment(tmp_path):
    root = experiments_dir(tmp_path) / model_slug(MODEL)
    for name in ["L3/N117-positive", "L3/N117-negative", "L10/N4-negative",
                 "Lx/N5-positive", "L2/notes"]:  # fmt: skip
        (root / name).mkdir(parents=True)
    assert report.studied(tmp_path, MODEL) == {(3, 117), (10, 4)}


def test_studied_is_empty_when_the_model_has_no_experiments(tmp_path):
    assert report.studied(tmp_path, MODEL) == set()


def test_edited_skips_refs_and_non_mlp_sites_and_reads_each_op_kind():
    def op(op_id, kind, targets, **params):
        return ("p:" + op_id, Op(op_id=op_id, type=kind, targets=targets, params=params))

    ops = [
        op("r", "sparse_add", ["p:g"], axis="col", index=[1], values=[0.0]),  # a ref
        op("e", "replace", ["embed.W_E"], value=0.0),  # no layer
        op("a", "replace", ["blocks.0.attn.W_O"], value=0.0),  # not the MLP
        op("p", "prune", ["blocks.2.mlp.W_out"], unit="neuron", index=7),
        op("c", "clamp", ["blocks.3.mlp.hook_post"], index=4, value=1.0),
        op("s", "scale", ["blocks.4.mlp.W_in"], factor=2.0),
        op("v", "steer", ["blocks.5.mlp.hook_post"], vector=[0.0]),  # no neuron to name
        op("x", "sparse_add", ["blocks.6.mlp.W_out"], axis="col", index=3, values=[0.0]),
        op("rep", "replace", ["blocks.7.mlp.W_out"], value=0.0),
    ]
    assert report.edited(ops) == {(2, 7), (3, 4), (4, None), (7, None)}


def test_say_prints_timestamp_and_message_to_stderr(capsys):
    report.say("checking")
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2} interference: checking\n", capsys.readouterr().err)


def test_keep_passes_each_sides_scale_ratio_to_readings(record, monkeypatch):
    class _Side:
        def __init__(self, label):
            self.label = label

        @contextmanager
        def entered(self):
            yield self.label

    ident = SimpleNamespace(layer=1, neuron_idx=3, pole="positive", slug="m/L1/N3-positive")
    fake = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
    cols_by_side = {"base": torch.tensor([[2.0]]), "changed": torch.tensor([[6.0]])}
    monkeypatch.setattr(keep, "layer_columns", lambda side, batches, layer, ns: cols_by_side[side])
    seen = {}

    def fake_readings(side, rec, scale_factor=1.0):
        seen[side] = scale_factor
        return {"passes": True}

    monkeypatch.setattr(keep, "readings", fake_readings)
    out = report._keep({"base": _Side("base"), "changed": _Side("changed")}, [fake], [])
    assert seen == {"base": pytest.approx(1.0), "changed": pytest.approx(3.0)}
    assert out == {"m/L1/N3-positive": {"base": {"passes": True}, "changed": {"passes": True}}}


def test_moved_requires_strict_margin_above_floor_tolerance():
    class _StubStats:
        def __init__(self, r):
            self._r = torch.tensor(r, dtype=torch.float64)

        def pearson(self, layer):
            return self._r

    stats = {
        "floor:self": _StubStats([0.0, 0.0]),
        "changed": _StubStats([-report.TOL, -2 * report.TOL]),
    }
    cols = {"floor:self": {0: torch.zeros(2)}, "changed": {0: torch.zeros(2)}}
    moved, moved_self = report._moved(stats, cols, 0)
    assert moved.tolist() == [False, True]
    assert moved_self.tolist() == [False, True]


def test_coverage_counts_all_poles_and_rounds_shares():
    stats = Stats(
        n=2,
        sums={
            0: {"pos": torch.tensor([1.0, 2.0, 3.0]), "neg": torch.tensor([0.0, 0.0, 0.0])},
            1: {"pos": torch.tensor([1.0, 0.0, 3.0]), "neg": torch.tensor([0.0, 0.0, 0.0])},
        },
    )
    ident = SimpleNamespace(layer=1, neuron_idx=2, pole="positive")
    neg_ident = SimpleNamespace(layer=0, neuron_idx=1, pole="negative")
    stats.sums[0]["neg"] = torch.tensor([0.0, 2.0, 0.0])
    rec = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
    neg_rec = SimpleNamespace(submission=SimpleNamespace(identifier=neg_ident))
    cov = report.coverage(stats, [rec, neg_rec], n_layers=2)
    assert cov == {
        "verified_poles": 2,
        "poles": 12,
        "pole_share": round(2 / 12, 6),
        "mass_share": round(5 / 12, 6),
    }
    empty = Stats(n=1, sums={0: {"pos": torch.zeros(2), "neg": torch.zeros(2)}})
    assert report.coverage(empty, [], n_layers=1)["mass_share"] == 0.0


def test_footprint_records_exact_drift_above_floors():
    class _StubStats:
        def __init__(self, r):
            self._r = torch.tensor(r, dtype=torch.float64)

        def pearson(self, layer):
            return self._r

    stats = {"floor:self": _StubStats([1.0, 1.0]), "changed": _StubStats([0.25, 1.0])}
    cols = {"floor:self": {0: torch.zeros(2)}, "changed": {0: torch.zeros(2)}}
    (row,) = report.footprint(stats, cols, 1, set(), {(0, 0)})
    assert row["drift"] == 0.75 and row["studied"] is True
