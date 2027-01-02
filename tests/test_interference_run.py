"""The interference report's unit and route rows, on a tiny GPT-2 (#5230)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from openinterpretability import explain as ex
from openinterpretability.core.schemas import AdversarialTestResult, NeuronIdentifier
from openinterpretability.interference import report, routes, traffic
from openinterpretability.interference.floors import Patched, Plain, random_patch
from openinterpretability.interference.run import (
    Inputs,
    _broken,
    _output_side,
    _routes,
    _traffic_map,
    run,
)
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.tensors import put_tensor
from tests.conftest import VOCAB
from tests.test_interference import BASE, _runner

TEXTS = ["abcdefgh ijklmnop", "the cat sat on the mat", "hello there, general"]


@pytest.fixture(autouse=True)
def tensor_store(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)


def _gated_column_edit():
    """A weight edit on column 3 of layer 1's output, gated on the residual stream."""
    reads = {"kind": "threshold", "input": "blocks.0.hook_resid_post", "index": 0}
    gate = Op(op_id="g", type="gate", params={"function": reads})
    params = {"axis": "col", "index": [3], "values": put_tensor(torch.randn(32, 1))}
    edit = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"], gate="g", params=params)
    patch = Patch(base=BASE, ops=[gate, edit]).sealed()
    return replay(patch.id, {patch.id: patch}.__getitem__)


def _token_match_gated_column_edit():
    """A weight edit on column 3 of layer 1's output, gated by a token match."""
    reads = {"kind": "token_match", "tokens": [5]}
    gate = Op(op_id="g", type="gate", params={"function": reads})
    params = {"axis": "col", "index": [3], "values": put_tensor(torch.randn(32, 1))}
    edit = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"], gate="g", params=params)
    patch = Patch(base=BASE, ops=[gate, edit]).sealed()
    return replay(patch.id, {patch.id: patch}.__getitem__)


def _verified(record, neuron=3):
    ident = NeuronIdentifier(model_name="tiny", layer=1, neuron_idx=neuron, pole="positive")
    probes = [AdversarialTestResult(kind=kind, prompt=text, passed=True, expected_active=active)
              for kind, text, active in [("positive_holdout", "abc abc abc", True),
                                         ("hard_negative", "xyz xyz", False)]]  # fmt: skip
    sub = record.submission.model_copy(
        update={"identifier": ident, "max_activation": 1.0, "first_token_floor": False}
    )
    verdict = record.verdict.model_copy(update={"adversarial_test_results": probes})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


def test_a_verified_pole_and_an_explained_prompt_get_rows_on_every_side(record, tmp_path, capsys):
    runner = _runner()
    ops = _gated_column_edit()
    noise, root = random_patch(ops, tmp_path / "noise")
    sides = {"base": Plain(runner, "base"), "floor:self": Plain(runner, "self"),
             "changed": Patched(runner, ops, "patch"),
             "floor:random": Patched(runner, noise, "random", root)}  # fmt: skip
    torch.manual_seed(1)
    batches = [torch.randint(1, VOCAB, (2, 16))]
    inputs = SimpleNamespace(explained=["L1/N3+"], token_id=5)
    explanation = SimpleNamespace(prompt="abcd", position=3, prompt_id="pid", inputs=inputs)
    prompts = [{"prompt": "abcd", "position": -1, "answer": "e", "token_id": 5}]
    given = Inputs([_verified(record)], batches, prompts, 2, set(), report.edited(ops),
                   explanations=[explanation], texts=TEXTS, means_tokens=40,
                   key="tiny")  # fmt: skip
    rows = run(sides, given)
    err = capsys.readouterr().err
    assert "output columns of layer 1/2" in err
    assert "interference: routes: 0 answers, 1 explanations\n" in err
    assert "activations of layers 0–1 of 2, patch" in err
    summary = rows[0]
    (unit,) = [r for r in rows if r["table"] == "unit"]
    assert unit["slug"] == "tiny/L1/N3-positive" and (unit["layer"], unit["neuron"]) == (1, 3)
    assert unit["pole"] == "positive"
    assert set(unit["readings"]) == set(sides)
    assert -1.0 <= unit["logit_cosine"] <= 1.0
    assert unit["output_change"] > 0  # the edit read with its gate forced open moves column 3
    assert summary["poles_tested"] == 1
    assert summary["coverage"]["verified_poles"] == 1
    assert summary["reproduced_on_base"] == int(unit["readings"]["base"]["passes"])
    assert summary["unstudied"] == len(
        [r for r in rows if r["table"] == "footprint" and not r["studied"]]
    )
    assert summary["traffic_map"] == {"map": None, "note": "no traffic map for tiny"}
    (ans,) = [r for r in rows if r["table"] == "answer"]
    assert all(0.0 < ans[name] < 1.0 for name in sides)
    (route,) = [r for r in rows if r["table"] == "route"]
    assert route["kind"] == "explanation" and set(route["coverage"]) == set(sides)
    assert route["drop"]["floor:self"] == pytest.approx(0.0, abs=1e-9)
    assert summary["routes"] == 1


def test_output_side_computes_logit_cosine_for_changed_side_only(record):
    runner = _runner()
    ops = _gated_column_edit()
    sides = {
        "base": Plain(runner, "base"),
        "floor:self": Plain(runner, "self"),
        "changed": Patched(runner, ops, "patch"),
    }
    _, cosine = _output_side(sides, 2, [_verified(record)])
    assert cosine["tiny/L1/N3-positive"] < 1.0 - 1e-4


def test_a_token_match_gated_output_edit_is_read_with_its_gate_forced_open(record):
    runner = _runner()
    ops = _token_match_gated_column_edit()
    sides = {
        "base": Plain(runner, "base"),
        "floor:self": Plain(runner, "self"),
        "changed": Patched(runner, ops, "patch"),
    }
    _, cosine = _output_side(sides, 2, [_verified(record)])
    assert cosine["tiny/L1/N3-positive"] < 1.0 - 1e-4


def test_routes_forwards_cache_key_and_run_lists_broken_explanation_prompts(tmp_path, monkeypatch):
    seen = {}

    def fake_means(sides, key, texts, tokens):
        seen["key"] = key
        return {"base": {}}

    monkeypatch.setattr(routes, "side_means", fake_means)
    monkeypatch.setattr(routes, "answer_routes", lambda sides, recs, means: [])
    monkeypatch.setattr(
        routes,
        "explanation_routes",
        lambda sides, recs, means: [
            {"table": "route", "kind": "explanation", "prompt": "broken?", "counts": True}
        ],
    )
    given = Inputs([], [], [], 2, set(), explanations=[SimpleNamespace()], key="cache-key")
    got = _routes({"base": Plain(_runner(), "base")}, given)
    assert seen["key"] == "cache-key"
    assert got == [{"table": "route", "kind": "explanation", "prompt": "broken?", "counts": True}]

    runner = _runner()
    sides = {"base": Plain(runner, "base"), "floor:self": Plain(runner, "self"),
             "changed": Plain(runner, "changed")}  # fmt: skip
    torch.manual_seed(1)
    full = Inputs([], [torch.randint(1, VOCAB, (2, 16))], [], 2, set(),
                  explanations=[SimpleNamespace()], key="cache-key")  # fmt: skip
    summary = run(sides, full)[0]
    assert summary["routes_broken"] == ["broken?"]
    assert summary["verdict"] == "interference"


def test_unit_rows_round_pearson_and_output_change_to_six_places():
    from openinterpretability.interference.run import unit_rows

    class _StubStats:
        def pearson(self, layer):
            return torch.tensor([0.1234567], dtype=torch.float64)

    ident = SimpleNamespace(slug="m/L0/N0-positive", layer=0, neuron_idx=0, pole="positive")
    rec = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
    rd = {ident.slug: {"base": {"passes": True}, "changed": {"passes": True}}}
    (row,) = unit_rows(
        rd, {"changed": _StubStats()}, {ident.slug: 0.9},
        {"changed": {0: torch.tensor([0.6543219])}}, [rec],
    )  # fmt: skip
    assert row["pearson"] == 0.123457
    assert row["output_change"] == 0.654322
    assert row["pole"] == "positive"


def _tiny_map(path, model="tiny"):
    """A traffic map of every site of the tiny GPT-2: 128 neurons and 2 heads of 16 a layer."""
    rows = [{"table": "base", "model": model}]
    for layer in range(2):
        rows += [{"table": "site", "kind": "mlp", "layer": layer, "start": n, "stop": n + 1,
                  "traffic": 1.0 + n} for n in range(128)]  # fmt: skip
        rows += [{"table": "site", "kind": "head", "layer": layer, "start": 16 * h,
                  "stop": 16 * (h + 1), "traffic": 0.5} for h in range(2)]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_traffic_map_predicts_each_side_and_lists_the_changed_sides_top_sites(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(traffic, "MAP", _tiny_map(tmp_path / "map.jsonl"))
    runner = _runner()
    sides = {"base": Plain(runner, "base"), "floor:self": Plain(runner, "self"),
             "changed": Patched(runner, _gated_column_edit(), "patch")}  # fmt: skip
    out = _traffic_map(sides, 2, "tiny")
    assert "interference: traffic map: output weights of every layer\n" in capsys.readouterr().err
    assert out["map"] == traffic.MAP_NAME
    assert set(out["sides"]) == {"floor:self", "changed"}  # the base is not a side to predict
    assert out["sides"]["floor:self"] == {"predicted": 0.0, "change_norm": 0.0,
                                          "sites_changed": 0}  # fmt: skip
    changed = out["sides"]["changed"]
    (site,) = changed["top"]  # the edit, read with its gate forced open, moves one column
    assert (site["target"], site["start"], site["stop"]) == ("blocks.1.mlp.W_out", 3, 4)
    assert changed["sites_changed"] == 1 and changed["change_norm"] > 0
    assert changed["predicted"] == pytest.approx(4.0 * changed["change_norm"], rel=1e-5)


def test_traffic_map_of_another_model_gives_no_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(traffic, "MAP", _tiny_map(tmp_path / "map.jsonl", model="other"))
    out = _traffic_map({"base": Plain(_runner(), "base")}, 2, "tiny")
    assert out == {"map": None, "note": "no traffic map for tiny"}


def test_broken_names_each_counted_route_by_its_id_else_its_prompt():
    rows = [{"id": "r1", "prompt": "p1", "counts": True},
            {"prompt": "p2", "counts": True},
            {"id": "r3", "prompt": "p3", "counts": False}]  # fmt: skip
    assert _broken(rows) == ["r1", "p2"]
