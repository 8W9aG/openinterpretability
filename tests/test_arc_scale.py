"""Regression checks for strict sharing in the nested ARC experiment."""

import random
from types import SimpleNamespace

import torch
from torch import nn

from scripts.arc_anneal.data import PLAN
from scripts.arc_anneal.pivotal import lost, removals
from scripts.arc_anneal.scale import hook
from scripts.arc_anneal.scale_data import SCALE
from scripts.arc_anneal.scale_fit import balanced, rank


def test_nested_inputs():
    """The new draw retains the first 100 and uses disjoint text ranges."""
    rest = sorted(set(range(2376)) - set(PLAN["test"]))
    assert SCALE["test"] == PLAN["test"] + sorted(random.Random(16274).sample(rest, 400))
    assert SCALE["wordings"][:100] == PLAN["wordings"]
    assert len(SCALE["wordings"]) == 500
    assert SCALE["windows"]["small"] == [96, 160]
    assert SCALE["windows"]["large"] == [160, 224]


def test_gain_cannot_cancel_loss():
    """Swapping two verdicts leaves the total unchanged but loses question zero."""
    data = dict(
        greedy=False,
        right=torch.tensor([0, 1]),
        events=torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]]),
    )
    before = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert lost(data, before, 1 - before) == [0]


def test_redundant_pair():
    """Two overlapping neurons are independently redundant but cannot both go."""
    identity = nn.Identity()
    # Either of two additions alone changes the winning token.
    model = SimpleNamespace(
        device="cpu",
        gpt_neox=SimpleNamespace(final_layer_norm=identity),
        get_output_embeddings=lambda: identity,
    )
    z = torch.tensor([[0.0, 1.0]])
    d = dict(
        x=torch.ones(1, 1),
        z=z,
        events=torch.tensor([[0, 0], [0, 1], [0, 0], [0, 1], [0, 0]]),
        right=torch.tensor([0]),
        values=z.log_softmax(1).flatten(),
        greedy=False,
    )
    p = dict(
        site="width",
        act="relu",
        k=torch.ones(2, 1),
        b=torch.zeros(2),
        w=torch.tensor([[2.0, 0.0], [2.0, 0.0]]),
    )
    assert [a["lost"] for a in removals(model, d, p)[1]] == [[], []]
    kept, steps = removals(model, d, p, True)
    assert kept == [1]
    assert steps[-1] == dict(unit=1, writes=[0], lost=[0])


def test_balanced_anchors():
    """Put the two forks of the same question on different pairs."""
    info = dict(owner=torch.tensor([0, 1, 2, 3, 4, 4]))
    g = balanced(info, torch.eye(6), dict(w=torch.eye(6)), list(range(6)))
    assert g.shape == (6, 2)
    assert g.sum(1).tolist() == [1] * 6
    assert g[:4].sum(0).tolist() == [2, 2]
    assert g[4:].sum(0).tolist() == [1, 1]


def test_selection_and_jump():
    """Feasibility precedes compactness. The jump only adds one above threshold."""
    row = dict(failures=0, right=500, private=0, units=149)
    p = dict(act="jumprelu", k=torch.ones(1, 1), b=torch.zeros(1), w=torch.ones(1, 1))
    assert rank(row, p, "scratch") < rank(dict(row, failures=1, units=104), p, "inherit")
    x = torch.tensor([[-1.0], [0.0], [2.0]])
    assert hook(p, "cpu")(None, [x], torch.zeros_like(x)).flatten().tolist() == [0, 0, 3]
    assert hook(dict(p, act="relu"), "cpu")(None, [x], torch.zeros_like(x)).flatten().tolist() == [
        0,
        0,
        2,
    ]


def test_scale_records():
    """Require per-answer replay, strict sharing and independent held-out measurements."""
    import json

    from scripts.arc_anneal.data import ROOT
    from scripts.arc_anneal.scale import selected

    def rows(name):
        """Load the paper's saved measurements.

        Args:
            name: Evidence file suffix.
        """
        path = ROOT / f"scale-{name}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    results = rows("results")
    assert len({(r["seed"], r["arm"]) for r in results}) == len(results) == 72
    chosen = {r["seed"]: r for r in results if r["chosen"]}
    assert set(chosen) == set(PLAN["fits"] + SCALE["fits"])
    replay = {r["seed"]: r for r in rows("replay")}
    # The frozen names and widths must agree with the independently recorded hook.
    for seed, r in chosen.items():
        name, p = selected(seed)
        assert replay[seed]["arm"] == name == r["arm"]
        assert len(p["w"]) == r["units"]
        assert r["scale"] is None
        assert r["passed"] == (seed in SCALE["fits"])
    for row in rows("wording"):
        seed = row["seed"]
        outcomes = row["scale_target"]
        full = replay[seed]["answers"]
        assert list(map(int, full["arc-easy-stop"])) == outcomes["right"] == [1] * 500
        assert list(map(int, full["arc-easy"])) == outcomes["after_standard"]
        assert sum(outcomes["after_standard"]) == 485
        assert sum(row["scale_word"]["right"]) == 260
        r = chosen[seed]
        assert len(r["development"]["audit"]) == 149
        assert all(len(set(a["lost"])) >= 2 for a in r["development"]["audit"])
        assert r["scores"]["gate"]["kept"] == 244
        assert r["ordinary"]["changed"] == 0


def test_ridge_directions_and_margin():
    """Both margin settings keep the assigned response and reject negatives."""
    from scripts.arc_anneal.scale_fit import rate, ridge_pack, tighten

    info = dict(
        x=torch.eye(3),
        ix=torch.arange(3),
        site="width",
        neg=-torch.eye(3),
        key=torch.eye(3),
        scale=torch.ones(3),
        mean=torch.zeros(3),
    )
    groups = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p = ridge_pack(info, groups)
    for candidate in [p, tighten(p)]:
        assert rate(info, candidate) == 0
        responses = (info["x"] @ candidate["k"].T + candidate["b"]).relu()
        torch.testing.assert_close(responses, groups, atol=0.0001, rtol=0)
