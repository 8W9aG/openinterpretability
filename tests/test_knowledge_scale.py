"""Cross-check each published scale against its independent replay and ablations."""

import json
from pathlib import Path

import pytest
from safetensors import safe_open

from scripts.knowledge.compose import CUT
from scripts.knowledge.methods import BUDGET
from scripts.knowledge.replicate import REPEATS
from scripts.knowledge.transfer import probes

ROOT = Path(__file__).resolve().parents[1] / "scripts/knowledge/run"


@pytest.mark.parametrize(
    "folder", sorted(p.parent for p in ROOT.glob("*/replay.json")), ids=lambda p: p.name
)
def test_scale_replay(folder):
    """Compare each seed, its checkpoint and all control bounds."""
    fit = json.loads((folder / "fit.json").read_text())
    replay = json.loads((folder / "replay.json").read_text())
    assert fit["model"] == replay["model"]
    assert fit["results"] == replay["results"]
    for run in (fit, replay):
        assert set(run["upper"]) == {"ordinary", "gate", "lambada"}
        assert max(run["upper"].values()) + 1e-4 < CUT
        assert run["control_openings"] == 0
    # Count the stored values independently from their recorded sizes.
    for seed, row in zip(REPEATS, fit["results"], strict=True):
        assert row["seed"] == seed and row["restored"]
        with safe_open(folder / f"strict-{seed}.safetensors", framework="pt") as weights:
            assert (
                sum(weights.get_tensor(k).numel() for k in sorted(weights.keys()))
                == row["parameters"]
                <= BUDGET
            )
        assert row["edited"] == dict(second=4, first=100, parcel=100, address=100, both=100)


@pytest.mark.parametrize(
    "folder", sorted(p.parent for p in ROOT.glob("*/replay.json")), ids=lambda p: p.name
)
def test_transfer(folder):
    """Check that the two links have separate effects on direct and composed prompts."""
    results = json.loads((folder / "transfer.json").read_text())
    for seed, r in zip(REPEATS, results, strict=True):
        assert r["seed"] == seed and r["full"] == [100] * 3
        assert r["first"] == r["base"]
        assert r["link"] == [100, *r["base"][1:]]
        labels = [q["answer"] for q in probes(seed)]
        assert len(labels) == 300 and labels[1::3] == labels[2::3]
