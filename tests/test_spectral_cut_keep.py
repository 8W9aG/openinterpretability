"""Tests for scripts/spectral_cut_keep.py and scripts/spectral_cut_keep_stats.py."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import spectral_cut_keep as sck
import spectral_cut_keep_stats as scks


def test_mp_cdf_bounds_and_validation():
    assert sck.mp_cdf(1.0, 0.0) == 0.0
    assert sck.mp_cdf(1.0, 4.0) == 1.0
    assert sck.mp_cdf(0.25, 0.24) == 0.0
    assert sck.mp_cdf(0.25, 2.3) == 1.0
    assert sck.mp_cdf(0.5, sck.mp_median(0.5), steps=401) == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(ValueError, match="beta must be in"):
        sck.mp_cdf(0.0, 1.0)
    with pytest.raises(ValueError, match="beta must be in"):
        sck.mp_cdf(1.5, 1.0)
    with pytest.raises(ValueError, match="beta must be in"):
        sck.mp_median(0.0)


def test_gavish_donoho_omega_matches_known_values():
    assert sck.gavish_donoho_omega(1.0) == pytest.approx(2.85836, abs=1e-4)
    assert sck.gavish_donoho_omega(0.5) == pytest.approx(2.17119, abs=1e-4)
    assert sck.gavish_donoho_omega(0.25) == pytest.approx(1.83687, abs=1e-4)
    assert (
        sck.gavish_donoho_omega(0.1) < sck.gavish_donoho_omega(0.5) < sck.gavish_donoho_omega(1.0)
    )


def test_is_matrix_in_scope_and_metadata():
    assert sck.is_matrix_in_scope(torch.zeros(32, 32))
    assert not sck.is_matrix_in_scope(torch.zeros(31, 32))
    assert not sck.is_matrix_in_scope(torch.zeros(2048))
    assert not sck.is_matrix_in_scope(torch.zeros(2, 32, 32))

    assert sck.matrix_metadata("model.layers.14.mlp.up_proj.weight") == (14, "up_proj")
    assert sck.matrix_metadata("model.layers.0.self_attn.q_proj.bias") == (0, "q_proj.bias")
    assert sck.matrix_metadata("model.embed_tokens.weight") == (None, "embed_tokens")
    assert sck.matrix_metadata("scalar") == (None, "scalar")


def test_decompose_and_build_change_conditions():
    gen = torch.Generator().manual_seed(7)
    # 32x32 matrix = 1024 entries (in scope), with 2 clear spikes above the noise bulk
    noise = torch.randn(32, 32, generator=gen) * 0.1
    spikes = torch.zeros(32, 32)
    spikes[0, 0] = 5.0
    spikes[1, 1] = 4.0
    mat = spikes + noise
    zero_mat = torch.zeros(32, 32)
    bias = torch.tensor([0.5, -0.5])
    zero_bias = torch.zeros(2)
    delta = {
        "model.layers.0.mlp.up_proj.weight": mat,
        "model.layers.0.mlp.down_proj.weight": zero_mat,
        "model.layers.0.self_attn.q_proj.bias": bias,
        "model.norm.weight": zero_bias,
    }
    svds, rows = sck.decompose_deltas(delta)
    by_name = {r["name"]: r for r in rows}

    assert set(svds) == {"model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight"}
    up_meta = by_name["model.layers.0.mlp.up_proj.weight"]
    assert up_meta["in_scope"] is True
    assert up_meta["kept_rank"] == 2
    assert up_meta["full_rank"] == 32
    assert 0.5 < up_meta["norm_share"] < 1.0
    assert by_name["model.layers.0.mlp.down_proj.weight"]["kept_rank"] == 0
    assert by_name["model.layers.0.mlp.down_proj.weight"]["norm_share"] == 0.0
    assert by_name["model.layers.0.self_attn.q_proj.bias"]["in_scope"] is False
    assert by_name["model.layers.0.self_attn.q_proj.bias"]["norm_share"] == 1.0
    assert by_name["model.norm.weight"]["norm_share"] == 0.0

    # instruct and weight_average
    inst = sck.build_change(delta, svds, rows, "instruct")
    avg = sck.build_change(delta, svds, rows, "weight_average")
    assert torch.allclose(inst["model.layers.0.mlp.up_proj.weight"], mat)
    assert torch.allclose(avg["model.layers.0.mlp.up_proj.weight"], 0.5 * mat)

    # dg_hard + bulk_only = full delta on 2-D matrices; both keep instruct biases
    dg = sck.build_change(delta, svds, rows, "dg_hard")
    bulk = sck.build_change(delta, svds, rows, "bulk_only")
    assert torch.allclose(
        dg["model.layers.0.mlp.up_proj.weight"] + bulk["model.layers.0.mlp.up_proj.weight"],
        mat,
        atol=1e-4,
    )
    assert torch.allclose(dg["model.layers.0.mlp.down_proj.weight"], zero_mat)
    assert torch.allclose(dg["model.layers.0.self_attn.q_proj.bias"], bias)
    assert torch.allclose(bulk["model.layers.0.self_attn.q_proj.bias"], bias)

    # random_cut and random_cut_matched_norm
    rc0 = sck.build_change(delta, svds, rows, "random_cut", seed=0)
    rc0_again = sck.build_change(delta, svds, rows, "random_cut", seed=0)
    rcm0 = sck.build_change(delta, svds, rows, "random_cut_matched_norm", seed=0)
    assert torch.allclose(
        rc0["model.layers.0.mlp.up_proj.weight"], rc0_again["model.layers.0.mlp.up_proj.weight"]
    )
    assert float(rcm0["model.layers.0.mlp.up_proj.weight"].norm()) == pytest.approx(
        float(dg["model.layers.0.mlp.up_proj.weight"].norm()), rel=1e-4
    )
    assert torch.allclose(rc0["model.layers.0.self_attn.q_proj.bias"], bias)

    # reconstruct_subset with zero singular values and target_norm
    u, s_zero, vh = svds["model.layers.0.mlp.down_proj.weight"]
    out_zero = sck.reconstruct_subset(
        u, s_zero, vh, torch.tensor([0, 1], dtype=torch.long), target_norm=1.0
    )
    assert float(out_zero.norm()) == 0.0

    with pytest.raises(ValueError, match="unknown condition"):
        sck.build_change(delta, svds, rows, "bogus")
    with pytest.raises(ValueError, match="requires a seed"):
        sck.build_change(delta, svds, rows, "random_cut")


def test_kl_metrics_median_pearson_plan_and_write(tmp_path):
    base_lp = torch.log_softmax(torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0]]), dim=-1)
    inst_lp = torch.log_softmax(torch.tensor([[1.0, 3.0, 0.0], [0.0, 2.0, 1.0]]), dim=-1)
    metrics = sck.kl_metrics(base_lp, inst_lp, inst_lp)
    assert metrics["kl_from_instruct"] == 0.0
    assert metrics["kl_from_base"] > 0.0
    assert metrics["top1_agree_instruct"] == 1.0
    assert metrics["top1_agree_base"] == 0.5

    rows = [
        {"table": "summary"},
        {"table": "pole", "base_passes": True, "pearson": 0.90},
        {"table": "pole", "base_passes": True, "pearson": 0.98},
        {"table": "pole", "base_passes": False, "pearson": 0.10},
        {"table": "pole", "base_passes": True, "pearson": None},
    ]
    assert sck.median_pearson(rows) == 0.94
    assert sck.median_pearson([{"table": "summary"}]) is None

    plan = sck.condition_plan((0, 1))
    assert plan == [
        ("instruct", None),
        ("weight_average", None),
        ("dg_hard", None),
        ("bulk_only", None),
        ("random_cut", 0),
        ("random_cut", 1),
        ("random_cut_matched_norm", 0),
        ("random_cut_matched_norm", 1),
    ]

    out = tmp_path / "sub" / "out.jsonl"
    sck._write_jsonl(out, [{"a": 1}, {"b": 2}])
    assert [json.loads(line) for line in out.read_text().splitlines()] == [{"a": 1}, {"b": 2}]


def test_load_model_verified_records(monkeypatch, tmp_path):
    rec_ok = SimpleNamespace(tag="ok")
    rec_bad = SimpleNamespace(tag="bad")
    neuron_ok = SimpleNamespace(
        is_neuron=True,
        standings={
            "pos": SimpleNamespace(verified=True, lead=SimpleNamespace(record=rec_ok)),
            "neg": SimpleNamespace(verified=False, lead=SimpleNamespace(record=rec_bad)),
        },
    )
    head = SimpleNamespace(
        is_neuron=False,
        standings={"pos": SimpleNamespace(verified=True, lead=SimpleNamespace(record=rec_bad))},
    )
    nodes = [
        SimpleNamespace(name="other/model", layers=[]),
        SimpleNamespace(
            name="Qwen/Qwen2.5-1.5B", layers=[SimpleNamespace(units=[neuron_ok, head])]
        ),
    ]
    monkeypatch.setattr(
        "openinterpretability.builder.wiki.load_archive_paths", lambda _w, model=None: []
    )
    monkeypatch.setattr("openinterpretability.core.errata.load_errata", lambda _w: [])
    monkeypatch.setattr("openinterpretability.builder.tree.build_tree", lambda _r, _e: nodes)
    assert sck.load_model_verified_records(tmp_path, "Qwen/Qwen2.5-1.5B") == [rec_ok]


def test_stats_aggregations_paired_and_overlap(tmp_path):
    rows = [
        {
            "table": "matrix",
            "name": "model.embed_tokens.weight",
            "layer": None,
            "matrix_type": "embed_tokens",
            "in_scope": True,
            "kept_rank": 10,
            "full_rank": 100,
            "rank_share": 0.1,
            "delta_norm": 3.0,
            "kept_norm": 1.5,
            "norm_share": 0.5,
        },
        {
            "table": "matrix",
            "name": "model.layers.0.self_attn.q_proj.weight",
            "layer": 0,
            "matrix_type": "q_proj",
            "in_scope": True,
            "kept_rank": 4,
            "full_rank": 20,
            "rank_share": 0.2,
            "delta_norm": 4.0,
            "kept_norm": 3.0,
            "norm_share": 0.75,
        },
        {
            "table": "matrix",
            "name": "model.layers.0.mlp.up_proj.weight",
            "layer": 0,
            "matrix_type": "up_proj",
            "in_scope": True,
            "kept_rank": 2,
            "full_rank": 20,
            "rank_share": 0.1,
            "delta_norm": 0.0,
            "kept_norm": 0.0,
            "norm_share": 0.0,
        },
        {
            "table": "matrix",
            "name": "model.norm.weight",
            "layer": None,
            "matrix_type": "norm",
            "in_scope": False,
            "delta_norm": 0.5,
            "kept_norm": 0.5,
        },
    ]
    for cond, seed, fails in [
        ("instruct", None, {"p1", "p2"}),
        ("dg_hard", None, {"p1"}),
        ("random_cut", 0, {"p2", "p3"}),
    ]:
        rows.append(
            {
                "table": "summary",
                "condition": cond,
                "seed": seed,
                "change_norm": 1.0,
                "kl_from_base": 0.01,
                "kl_from_instruct": 0.02,
                "top1_agree_base": 0.95,
                "top1_agree_instruct": 0.96,
                "median_pearson": 0.99,
            }
        )
        for slug in ("p1", "p2", "p3", "p4"):
            rows.append(
                {
                    "table": "pole",
                    "condition": cond,
                    "seed": seed,
                    "slug": slug,
                    "base_passes": True,
                    "keeps": slug not in fails,
                }
            )

    types = scks.by_type(rows)
    assert [r["matrix_type"] for r in types] == ["embed_tokens", "q_proj", "up_proj"]
    assert types[2]["norm_share"] == 0.0

    layers = scks.by_layer(rows)
    assert [r["layer"] for r in layers] == [None, 0]
    assert layers[1]["attn_kept_rank"] == 4
    assert layers[1]["mlp_kept_rank"] == 2
    assert layers[1]["norm_share"] == pytest.approx(3.0 / 4.0)

    cstats = scks.condition_stats(rows)
    dg_row = next(r for r in cstats if r["condition"] == "dg_hard")
    assert dg_row["keeps"] == 3
    assert dg_row["recovered_from_instruct"] == 1
    assert dg_row["newly_broken"] == 0
    assert dg_row["shared_with_instruct"] == 1

    # Empty subset edge case
    empty_stats = scks.condition_stats(rows, slugs={"nonexistent"})
    assert empty_stats[0]["reproduced"] == 0
    assert empty_stats[0]["keep_share"] == 0.0
    assert empty_stats[0]["overlap_p"] == 1.0

    paired = scks.paired_tests(rows)
    dg_vs_inst = next(
        r for r in paired if r["first"] == ["dg_hard", None] and r["second"] == ["instruct", None]
    )
    assert dg_vs_inst["only_first"] == 0
    assert dg_vs_inst["only_second"] == 1
    assert dg_vs_inst["both"] == 1
    assert dg_vs_inst["p"] == 1.0

    # Overlap helper
    prev = tmp_path / "prev.jsonl"
    prev.write_text(
        json.dumps({"table": "base", "slug": "p1"})
        + "\n"
        + json.dumps({"table": "base", "slug": "p2"})
        + "\n"
        + json.dumps({"table": "summary"})
        + "\n",
        encoding="utf-8",
    )
    slugs = scks.overlap_slugs(prev)
    assert slugs == {"p1", "p2"}
    ov = scks.condition_stats(rows, slugs=slugs, table_name="overlap_stats")
    assert next(r for r in ov if r["condition"] == "dg_hard")["keeps"] == 1
    assert math.isclose(scks._frobenius_share([]), 0.0)


def test_single_pass_collectors_and_run_fast_condition(monkeypatch):
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

        def forward(self, input_ids):
            scale = self.w[0]
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 3)
            logits[..., 0] = scale
            return SimpleNamespace(logits=logits)

    class FakeRunner:
        device = "cpu"

        def __init__(self):
            self.model = FakeModel()
            self.calls: list[list[int]] = []

        def layer_activations(self, inputs, layers):
            self.calls.append(list(layers))
            scale = float(self.model.w[0].detach())
            b, t = inputs["input_ids"].shape
            base = torch.arange(b * t * 4, dtype=torch.float32).reshape(b, t, 4)
            return {lay: (base + lay) * scale for lay in layers}

    def make_rec(slug, layer, neuron, pole, floor, max_act=1.0):
        ident = SimpleNamespace(slug=slug, layer=layer, neuron_idx=neuron, pole=pole)
        sub = SimpleNamespace(identifier=ident, first_token_floor=floor, max_activation=max_act)
        return SimpleNamespace(submission=sub)

    r1 = make_rec("L0-N1-pos", 0, 1, "positive", False)
    r2 = make_rec("L1-N2-neg", 1, 2, "negative", True)
    r3 = make_rec("L0-N3-pos", 0, 3, "positive", None)
    assert not sck.needs_first_position([r1, r2])
    assert sck.needs_first_position([r1, r3])
    assert sck.collect_layer_columns(FakeRunner(), [], {}) == {}

    runner = FakeRunner()
    batches = [torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long)]
    base = sck.fast_base_columns(runner, batches, [r1, r2])
    assert runner.calls == [[0, 1], [0, 1]]
    assert base[0][0] == [1]
    assert base[1][0] == [2]
    assert base[0][1].shape == (4, 1)

    called_firsts = {"count": 0}
    monkeypatch.setattr(sck, "probe_activations", lambda _r, _recs: {"ok": True})

    def fake_firsts(_r, _recs):
        called_firsts["count"] += 1
        return {"firsts": True}

    monkeypatch.setattr(sck, "first_position_activations", fake_firsts)
    monkeypatch.setattr(
        sck,
        "cached_readings",
        lambda _r, rec, _c, _f, ratio=1.0: {"passes": rec.submission.identifier.layer == 0},
    )
    on_base = {r.submission.identifier.slug: {"passes": True} for r in (r1, r2)}
    change = {"w": torch.tensor([1.0, 0.0])}
    kl_batch = torch.zeros(1, 3, dtype=torch.long)
    rows, lp = sck.run_fast_condition(
        runner, batches, [r1, r2], base, on_base, change, {"condition": "dg_hard"}, kl_batch
    )
    assert called_firsts["count"] == 0
    assert rows[0]["table"] == "summary"
    assert rows[0]["keeps"] == 1
    assert rows[0]["change_norm"] == 1.0
    assert lp.shape == (1, 3, 3)
    assert float(runner.model.w[0].detach()) == 1.0  # restored after context exit

    # When a record has first_token_floor=None, first_position_activations runs.
    base3 = sck.fast_base_columns(runner, batches, [r1, r3])
    on_base3 = {r.submission.identifier.slug: {"passes": True} for r in (r1, r3)}
    sck.run_fast_condition(
        runner, batches, [r1, r3], base3, on_base3, change, {"condition": "dg_hard"}, kl_batch
    )
    assert called_firsts["count"] == 1


def test_prepare_svd_cache_and_stream_condition_change_match_in_memory(tmp_path):
    class TinyPair(torch.nn.Module):
        def __init__(self, mat, bias):
            super().__init__()
            self.up = torch.nn.Parameter(mat.clone())
            self.bias = torch.nn.Parameter(bias.clone())

    gen = torch.Generator().manual_seed(11)
    base_mat = torch.randn(32, 32, generator=gen)
    base_bias = torch.tensor([0.2, -0.3])
    noise = torch.randn(32, 32, generator=gen) * 0.1
    spikes = torch.zeros(32, 32)
    spikes[0, 0] = 5.0
    spikes[1, 1] = 4.0
    delta_mat = spikes + noise
    delta_bias = torch.tensor([0.5, -0.25])

    base_model = TinyPair(base_mat, base_bias)
    other_model = TinyPair(base_mat + delta_mat, base_bias + delta_bias)

    delta = {"up": delta_mat, "bias": delta_bias}
    svds, mem_rows = sck.decompose_deltas(delta)
    disk_rows = sck.prepare_svd_cache(base_model, other_model, tmp_path / "svd")
    assert disk_rows == mem_rows

    for condition, seed in [
        ("instruct", None),
        ("weight_average", None),
        ("dg_hard", None),
        ("bulk_only", None),
        ("random_cut", 0),
        ("random_cut_matched_norm", 0),
    ]:
        expected_change = sck.build_change(delta, svds, mem_rows, condition, seed)
        expected_norm = round(
            float(torch.sqrt(sum((t.double() ** 2).sum() for t in expected_change.values()))), 4
        )
        with sck.stream_condition_change(
            base_model, tmp_path / "svd", disk_rows, condition, seed
        ) as got_norm:
            assert got_norm == expected_norm
            assert torch.allclose(base_model.up, base_mat + expected_change["up"], atol=1e-5)
            assert torch.allclose(base_model.bias, base_bias + expected_change["bias"], atol=1e-5)
        assert torch.equal(base_model.up, base_mat)
        assert torch.equal(base_model.bias, base_bias)

    with (
        pytest.raises(ValueError, match="unknown condition"),
        sck.stream_condition_change(base_model, tmp_path / "svd", disk_rows, "bad"),
    ):
        pass
    with (
        pytest.raises(ValueError, match="requires a seed"),
        sck.stream_condition_change(base_model, tmp_path / "svd", disk_rows, "random_cut"),
    ):
        pass
