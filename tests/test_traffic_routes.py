"""The helpers of scripts/traffic_routes.py and scripts/traffic_massive.py (#6963)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import traffic_massive as mass  # noqa: E402
import traffic_routes as tr  # noqa: E402

from openinterpretability.explain.explain_batched import KeptSets  # noqa: E402
from openinterpretability.explain.explain_records import Means  # noqa: E402
from openinterpretability.harness.hooks import NeuronHookRunner  # noqa: E402


@pytest.fixture
def runner():
    """A small random GPT-NeoX model with three layers."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=20, hidden_size=16, num_hidden_layers=3,
                           num_attention_heads=4, intermediate_size=32,
                           max_position_embeddings=16)  # fmt: skip
    return NeuronHookRunner(GPTNeoXForCausalLM(config).eval())


@pytest.fixture
def means():
    """Unit means that are not zero."""
    gen = torch.Generator().manual_seed(1)
    return Means({la: torch.randn(32, generator=gen) * 0.1 for la in range(3)},
                 {la: torch.randn(16, generator=gen) * 0.1 for la in range(3)})  # fmt: skip


UNITS = [[(0, 3, "positive"), (1, 2, "head"), (2, 5, "negative")], [(0, 0, "head")]]


def test_a_batch_gives_each_routes_own_coverage(runner, means):
    ids, tokens = torch.tensor([[1, 2, 3], [4, 5, 6]]), [7, 8]
    with torch.no_grad():
        got = tr.RouteBatch(runner, means, ids, tokens, UNITS).coverage().tolist()
    for row in range(2):
        alone = KeptSets(runner, means, ids[row : row + 1], tokens[row], -1, [])
        assert got[row] == pytest.approx(alone.raw([UNITS[row]])[0], abs=1e-3)


def test_the_route_score_is_the_norm_of_the_coverages_gradient(runner, means):
    routes = SimpleNamespace(runner=runner)
    routes.batch = lambda m, members: tr.RouteBatch(
        runner, m, torch.tensor([[1, 2, 3]]), [7], [UNITS[members[0]]])  # fmt: skip
    out = tr.route_scores(routes, means, [0.5, 0.25])
    grads = []
    weight = runner.model.gpt_neox.layers[1].mlp.dense_4h_to_h.weight
    weight.requires_grad_(True)
    for i in range(2):
        weight.grad = None
        with torch.enable_grad():
            routes.batch(means, [i]).coverage().sum().backward()
        grads.append(weight.grad.norm(dim=0).clone())
    assert float(grads[0].sum()) > 0
    assert torch.allclose(out["mlp", 1]["route"], 0.5 * grads[0] + 0.25 * grads[1])
    assert torch.allclose(out["mlp", 1]["route_unweighted"], grads[0] + grads[1])
    # A route reads the logits, so the last layer's writes reach it too, unlike a pole.
    assert float(out["mlp", 2]["route"].sum()) > 0
    assert out["head", 0]["route"].shape == (4,)


def _map_rows():
    site = {"table": "site", "kind": "mlp", "layer": 2, "index": 7, "weight_norm": 0.4}
    head = {"table": "site", "kind": "head", "layer": 1, "index": 3, "weight_norm": 3.0}
    test = {
        "table": "test",
        "site_layer": 2,
        "index": 7,
        "kind": "mlp",
        "draw": "top",
        "norm": 1.0,
        "seed": 108,
    }
    other = {**test, "site_layer": 1, "index": 3, "kind": "head", "draw": "head", "seed": 60}
    return [site, head, test, other]


def test_the_absolute_plan_repeats_the_papers_changes():
    got = tr.plan(_map_rows(), "absolute", draws=3)
    assert [(c["norm"], c["seed"]) for c in got] == [
        (1.0, 5231 + 108),
        (1.0, 5231 + 60),
    ]  # the recorded seeds


def test_the_relative_plan_uses_each_sites_norm_and_covers_the_sites_first():
    got = tr.plan(_map_rows(), "relative", draws=2)
    assert [c["norm"] for c in got] == [0.4, 3.0, 0.4, 3.0]
    assert [c["noise_draw"] for c in got] == [0, 0, 1, 1]
    assert len({c["seed"] for c in got}) == 4
    assert len({tr._key(json.loads(json.dumps(c))) for c in got}) == 4


def test_the_writes_of_the_parts_sum_to_the_hidden_state(runner):
    ids = torch.tensor([[1, 2, 3]])
    got = mass.forward(runner.model, ids)
    parts = mass.writes(runner.model, got, ids, 2, 5)
    assert sum(parts.values()) == pytest.approx(float(got["out"][2][0, 5]), abs=1e-4)
    assert {"embedding", "bias", "L2/N31", "L0/H3"} <= parts.keys()


def test_zeroing_a_neuron_takes_its_write_out_at_the_first_token_only(runner):
    ids = torch.tensor([[1, 2, 3]])
    base, cut = mass.forward(runner.model, ids), mass.forward(runner.model, ids, zero=(4,))
    assert float(cut["mlp"][2][0, 4]) == 0.0 and float(base["mlp"][2][0, 4]) != 0.0
    assert torch.equal(cut["mlp"][2][1:], base["mlp"][2][1:])
    write = base["mlp"][2][0, 4] * runner.model.gpt_neox.layers[2].mlp.dense_4h_to_h.weight[:, 4]
    assert torch.allclose(base["out"][2][0] - cut["out"][2][0], write, atol=1e-5)
    assert base["loss"] > 0


def test_massive_rows_count_the_entries_by_position():
    quiet = torch.full((3, 4), 0.1)
    loud = quiet.clone()
    loud[0, 2] = -300.0
    (row,) = mass.massive_rows([{"out": {0: loud}}, {"out": {0: quiet}}], 1)
    assert (row["entries"], row["at_first_token"], row["texts_with_one"]) == (1, 1, 1)
    assert row["dims"] == [2] and row["top_first"][0]["dim"] == 2
    assert row["largest_later"] == pytest.approx(0.1)


def test_pole_records_reads_only_the_named_folders(tmp_path, monkeypatch):
    for slug in ("m/L0/N1-positive", "m/L0/N2-positive"):
        folder = tmp_path / "experiments" / slug
        folder.mkdir(parents=True)
        (folder / "a.json").write_text("{}")
    (tmp_path / "errata.jsonl").write_text("erratum")
    seen = []

    def fake(wiki, model):
        seen.append((sorted(str(f.relative_to(wiki)) for f in wiki.rglob("*.json*")), model))
        return ["record"]

    monkeypatch.setattr(tr, "verified_records", fake)
    assert tr.pole_records(tmp_path, {"m/L0/N2-positive"}) == ["record"]
    assert seen == [(["errata.jsonl", "experiments/m/L0/N2-positive/a.json"], tr.tm.MODEL)]
