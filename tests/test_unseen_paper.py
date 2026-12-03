"""The results and figures of papers/unseen-neuron-types (#3542)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("unseen_paper", ROOT / "scripts" / "unseen_paper.py")
unseen_paper = importlib.util.module_from_spec(spec)
sys.modules["unseen_paper"] = unseen_paper
spec.loader.exec_module(unseen_paper)

import figures_unseen_types as figures  # noqa: E402

CHAO = {"observed": 3, "f1": 1, "f2": 2, "estimate": 3.2, "low": 3.0, "high": 4.0}


def _types():
    sample = {"draws": 10, "coverage": 0.9, "chao1": CHAO, "curve": [[5, 2.0], [10, 3.0]]}
    part = {"all": sample, "verified": sample, "by_group": {"m | early": sample}}
    return {"codebook": "0.1", "orders": 2, "coarse": part, "fine": part}


def test_classic_chao1_uses_the_doubletons_when_there_are_any():
    assert round(unseen_paper.classic_chao1(10, 4, 2, 100), 4) == 13.96
    assert round(unseen_paper.classic_chao1(10, 4, 0, 100), 4) == 15.94


CO = {"k": 1, "clear_at": 0.5, "purity_mean": 0.3, "null": {"purity_mean": 0.2},
      "clusters": [{"cluster": 0, "size": 3, "top": "token", "purity": 0.4}]}  # fmt: skip


def test_a_group_name_loses_its_bar_and_every_table_has_rows():
    clusters = {"k": 1, "clear_at": 0.5, "purity_mean": 0.3, "null": {"purity_mean": 0.2},
                "clusters": [{"cluster": 0, "size": 3, "top": "token", "purity": 0.4}]}  # fmt: skip
    rows = unseen_paper.rows(_types(), clusters, CO)
    tables = [r["table"] for r in rows]
    assert tables.count("estimate") == 6 and tables.count("curve") == 8
    assert tables[-4:] == ["cluster_summary", "cluster", "coactivation_summary", "coactivation"]
    samples = {r["sample"] for r in rows if r["table"] == "estimate"}
    assert samples == {"all", "verified", "m, early"}


def test_the_figures_draw_from_the_rows():
    clusters = {"k": 1, "clear_at": 0.5, "purity_mean": 0.3, "null": {"purity_mean": 0.2},
                "clusters": [{"cluster": 0, "size": 3, "top": "token", "purity": 0.4}]}  # fmt: skip
    rows = unseen_paper.rows(_types(), clusters, CO)
    names = {"accumulation.svg", "coverage.svg", "clusters.svg", "coactivation.svg"}
    assert set(figures.build(rows)) == names
    assert figures.full_at([(0, 0.0), (10, 4.0), (20, 4.999), (30, 5.0)]) == 20
