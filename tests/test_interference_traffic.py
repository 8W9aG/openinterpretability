"""The traffic map's prediction for a change, for the interference report (#13534)."""

from __future__ import annotations

import json

import pytest
import torch

from openinterpretability.interference import traffic

SITES = {(0, "mlp.W_out"): [(slice(0, 1), 1.0), (slice(1, 2), 3.0), (slice(2, 3), 0.0)],
         (0, "attn.W_O"): [(slice(0, 2), 2.0)]}  # fmt: skip


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    return path


def test_the_map_is_the_papers_results():
    assert traffic.MAP.parts[-3:] == ("papers", "traffic-map", "results.jsonl")
    assert traffic.MAP.as_posix().endswith(traffic.MAP_NAME)
    assert traffic.MAP.is_file()


def test_load_reads_the_sites_of_a_map_for_the_model(tmp_path):
    site = {"table": "site", "kind": "mlp", "layer": 1, "start": 2, "stop": 3, "traffic": 0.5}
    path = _write(tmp_path / "m.jsonl", [{"table": "base", "model": "m"}, site])
    assert traffic.load("m", path) == {(1, "mlp.W_out"): [(slice(2, 3), 0.5)]}


def test_load_gives_none_for_another_model_a_mixed_map_or_no_file(tmp_path):
    other = _write(tmp_path / "o.jsonl", [{"table": "base", "model": "o"}])
    mixed = _write(tmp_path / "x.jsonl", [{"table": "base", "model": "m"},
                                          {"table": "base", "model": "o"}])  # fmt: skip
    assert traffic.load("m", other) is None
    assert traffic.load("m", mixed) is None
    assert traffic.load("m", tmp_path / "missing.jsonl") is None


def test_load_reads_the_default_map(tmp_path, monkeypatch):
    path = _write(tmp_path / "m.jsonl", [{"table": "base", "model": "m"}])
    monkeypatch.setattr(traffic, "MAP", path)
    assert traffic.load("m") == {}


def test_the_repository_map_is_for_pythia_70m():
    sites = traffic.load("EleutherAI/pythia-70m")
    assert sites is not None and (0, "mlp.W_out") in sites and (5, "attn.W_O") in sites


def test_contributions_refuse_a_target_with_no_traffic():
    with pytest.raises(ValueError, match="no traffic for target 'blocks.0.attn.W_Q'"):
        traffic.contributions([("blocks.0.attn.W_Q", torch.zeros(1, 1))], SITES)


def test_side_deltas_keep_only_the_targets_that_move():
    base = {"a": torch.zeros(2, 2), "b": torch.ones(2, 2)}
    side = {"a": torch.tensor([[0.0, 1.0], [0.0, 0.0]]), "b": torch.ones(2, 2)}
    ((target, delta),) = traffic.side_deltas(base, side)
    assert target == "a" and delta.tolist() == [[0.0, 1.0], [0.0, 0.0]]


def test_side_summary_ranks_the_moved_sites_by_contribution():
    mlp = torch.zeros(2, 3)
    mlp[:, 0] = torch.tensor([3.0, 4.0])  # change 5, traffic 1
    mlp[:, 1] = torch.tensor([0.0, 1.0])  # change 1, traffic 3
    mlp[:, 2] = torch.tensor([0.0, 2.0])  # change 2, traffic 0
    head = torch.zeros(1, 2)  # the head does not move
    deltas = [("blocks.0.mlp.W_out", mlp), ("blocks.0.attn.W_O", head)]
    out = traffic.side_summary(deltas, SITES, top=2)
    assert (out["predicted"], out["change_norm"], out["sites_changed"]) == (8.0, 8.0, 3)
    assert [(s["start"], s["contribution"]) for s in out["top"]] == [(0, 5.0), (1, 3.0)]
    assert out["top"][0] == {"target": "blocks.0.mlp.W_out", "start": 0, "stop": 1,
                             "traffic": 1.0, "change": 5.0, "contribution": 5.0}  # fmt: skip
    assert "top" not in traffic.side_summary(deltas, SITES)
    assert traffic.predicted(deltas, SITES) == (8.0, 8.0)


def test_side_summary_lists_no_unmoved_site():
    deltas = [("blocks.0.attn.W_O", torch.zeros(1, 2))]
    out = traffic.side_summary(deltas, SITES, top=5)
    assert out == {"predicted": 0.0, "change_norm": 0.0, "sites_changed": 0, "top": []}


def test_side_summary_rounds_to_eight_places():
    mlp = torch.zeros(1, 3)
    mlp[0, 0] = 1.0 / 3.0
    out = traffic.side_summary([("blocks.0.mlp.W_out", mlp)], SITES, top=1)
    assert out["predicted"] == round(float(torch.tensor(1.0 / 3.0)), 8)
    assert out["top"][0]["change"] == out["predicted"] == out["change_norm"]
    assert out["top"][0]["change"] != float(torch.tensor(1.0 / 3.0))
