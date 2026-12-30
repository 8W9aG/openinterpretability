"""Check the ARC width experiment against small examples and the frozen records."""

import json
import random

import pytest
import torch

from scripts.arc_anneal.data import PLAN, ROOT
from scripts.arc_anneal.fit import forks
from scripts.arc_anneal.score import gates, totals


def test_shared_option_prefix():
    """Only the divergence supplies a detector. The stop can reverse the winner."""
    events = torch.tensor(
        [[0, 1, 0, 1, 2], [4, 0, 4, 7, 0], [0] * 5, [0, 0, 1, 1, 1], [0, 1, 0, 0, 1]]
    )
    data = dict(events=events, right=torch.tensor([1]))
    row, owner = forks(data)
    assert row.tolist() == [1] and owner.tolist() == [0]
    scores = torch.tensor([-1.0, -5.0, -1.0, -1.0, -1.0])
    assert totals(data, scores).tolist() == [[-6, -3]]
    assert totals(data, scores, standard=True).tolist() == [[-1, -2]]


@pytest.mark.parametrize("act", ["relu", "jump", "jumprelu", "square", "glu", "top1"])
def test_closed_threshold(act):
    """Check exact zeros and distinguish the smooth comparison."""
    x = torch.tensor([[-0.1, 0.0, 2.0]])
    key = torch.eye(3)
    h = gates(x, act, x, key)
    assert h[0, :2].count_nonzero() == 0 and h[0, 2] > 0
    assert gates(x, "gelu", x, key)[0, 0] < 0


def test_fixed_sample_and_replay():
    """Compare the hook with cached scores and distinguish necessity from firing."""
    assert PLAN["test"] == sorted(random.Random(16262).sample(range(2376), 100))
    assert len(set(PLAN["wordings"])) == 100
    rows = [json.loads(line) for line in (ROOT / "results.jsonl").read_text().splitlines()]
    lookup = {(r["seed"], r["arm"]): r for r in rows}
    assert len(lookup) == len(rows) == 151
    for line in (ROOT / "replay.jsonl").read_text().splitlines():
        audit = json.loads(line)
        seed = audit["seed"]
        final = lookup[seed, "final"]
        assert final["passed"] and final["scale"] is None
        assert final["scores"]["target"]["right"] == audit["hook"]["arc-easy-stop"] == 100
        assert final["scores"]["target"]["standard"] == audit["hook"]["arc-easy"] == 97
        assert len(audit["units"]) == final["units"] == 35
        assert min(u["questions"] for u in audit["units"]) == 2
        assert sum(u["without"] == 99 for u in audit["units"]) == 12
        assert lookup[seed, "pair-0"]["keep"]
        assert not lookup[seed, "pair-1"]["keep"]
        assert not lookup[seed, "unchecked-08"]["flags"]["neighbour"]


def test_count_distinct_owners_with_nonzero_writes():
    """Two prefixes of one question cannot establish sharing."""
    from scripts.arc_anneal.check import question_counts
    from scripts.arc_anneal.data import capture_input

    target = dict(right=torch.tensor([0, 1]), owner=torch.tensor([0, 0, 1]))
    hook = capture_input(target, "x")
    hook(None, (torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),))
    p = dict(
        site="width",
        act="relu",
        k=torch.eye(3),
        b=torch.zeros(3),
        w=torch.tensor([[1.0], [1.0], [0.0]]),
    )
    assert question_counts(None, dict(target=target), p).tolist() == [1, 2, 0]
