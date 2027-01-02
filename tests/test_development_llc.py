"""Unit tests for scripts/development_llc.py and scripts/figures_development_llc.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import development_llc as dlc
import figures_development_llc as fdlc


class _DummyTokenizer:
    """Minimal tokenizer encoding whitespace-separated integer strings."""

    def encode(self, text: str) -> list[int]:
        """Return token ids parsed from ``text``.

        Args:
            text: Space-separated integer tokens.
        """
        return [int(tok) for tok in text.split()]


def test_cut_token_windows_drops_partial_tail():
    """Fixed-width windowing keeps complete windows and drops remainders."""
    tok = _DummyTokenizer()
    docs = ["0 1 2 3 4 5 6", "10 11 12"]
    out = dlc.cut_token_windows(docs, tok, window=3)
    assert out.shape == (3, 3)
    assert out.tolist() == [[0, 1, 2], [3, 4, 5], [10, 11, 12]]


def test_summarize_trace_stationary_and_diverged():
    """summarize_trace computes post-burnin LLC halves and flags non-finite traces."""
    res = dlc.summarize_trace([1.0, 2.0, 4.0, 4.0, 6.0, 6.0], init_loss=3.0, nbeta=10.0, burnin=2)
    assert not res["diverged"]
    assert res["mean_loss"] == pytest.approx(5.0)
    assert res["llc"] == pytest.approx(20.0)
    assert res["h1_llc"] == pytest.approx(10.0)
    assert res["h2_llc"] == pytest.approx(30.0)

    bad = dlc.summarize_trace([1.0, float("nan")], init_loss=1.0, nbeta=10.0, burnin=0)
    assert bad["diverged"]
    assert bad["llc"] is None

    empty = dlc.summarize_trace([1.0], init_loss=1.0, nbeta=10.0, burnin=2)
    assert empty["diverged"]


def test_summarize_chains_handles_single_multi_and_empty():
    """summarize_chains aggregates valid chains and handles zero or one valid chain."""
    one = dlc.summarize_chains([{"llc": 12.0, "diverged": False}])
    assert one == {"llc_mean": 12.0, "llc_std": 0.0, "llc_min": 12.0, "llc_max": 12.0, "valid": 1}

    two = dlc.summarize_chains(
        [
            {"llc": 10.0, "diverged": False},
            {"llc": 14.0, "diverged": False},
            {"llc": None, "diverged": True},
        ]
    )
    assert two["valid"] == 2
    assert two["llc_mean"] == pytest.approx(12.0)
    assert two["llc_min"] == pytest.approx(10.0)
    assert two["llc_max"] == pytest.approx(14.0)
    assert two["llc_std"] > 0.0

    none = dlc.summarize_chains([{"llc": None, "diverged": True}])
    assert none["valid"] == 0
    assert none["llc_mean"] is None


def test_existing_keys_and_append(tmp_path: Path):
    """_append writes JSONL rows and _existing_keys reads checkpoint (tag, step) pairs."""
    out = tmp_path / "out.jsonl"
    assert dlc._existing_keys(out) == set()
    dlc._append(out, {"table": "config", "tag": "primary"})
    dlc._append(out, {"table": "checkpoint", "tag": "primary", "step": 64000})
    assert dlc._existing_keys(out) == {("primary", 64000)}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2


def test_dataset_loss_weighted_average():
    """dataset_loss weights batch means by batch size."""

    class _FakeOut:
        def __init__(self, val: float):
            self.loss = torch.tensor(val)

    class _FakeModel(torch.nn.Module):
        def forward(self, x, labels=None):
            return _FakeOut(float(x.float().mean()))

    data = torch.cat([torch.full((64, 4), 2.0), torch.full((32, 4), 5.0)]).long()
    assert dlc.dataset_loss(_FakeModel(), data, "cpu") == pytest.approx(3.0)


def test_figures_development_llc_builds_svg():
    """Figure builder produces valid SVG markup from minimal primary, sensitivity, and late rows."""
    llc_rows = [
        {"table": "checkpoint", "tag": "primary", "step": 0, "llc_mean": -5.0},
        {"table": "checkpoint", "tag": "primary", "step": 512, "llc_mean": 70.0},
        {"table": "checkpoint", "tag": "primary", "step": 16000, "llc_mean": 41.0},
        {"table": "checkpoint", "tag": "primary", "step": 64000, "llc_mean": 105.0},
        {"table": "checkpoint", "tag": "primary", "step": 72000, "llc_mean": 126.0},
        {"table": "checkpoint", "tag": "primary", "step": 143000, "llc_mean": 504.0},
        {"table": "checkpoint", "tag": "sensitivity", "step": 16000, "llc_mean": 38.0},
        {"table": "checkpoint", "tag": "sensitivity", "step": 143000, "llc_mean": 465.0},
    ]
    late_rows = [
        {"table": "pole", "slug": "m/N1-positive", "step": 64000, "r_prev": None, "holds": True},
        {"table": "pole", "slug": "m/N1-positive", "step": 72000, "r_prev": 0.92, "holds": False},
        {"table": "pole", "slug": "m/N1-positive", "step": 143000, "r_prev": 0.95, "holds": True},
    ]
    svg = fdlc.figure(llc_rows, late_rows).render()
    assert "<svg" in svg
    assert "The local learning coefficient surges" in svg
    assert "72k" in svg
