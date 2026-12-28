"""Tests for scripts/wrapper_prune_single.py (#7164)."""

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import wrapper_prune as wp  # noqa: E402
import wrapper_prune_single as wps  # noqa: E402


def _summary(condition, k, neurons, **extra):
    return {
        "table": "summary",
        "condition": condition,
        "k": k,
        "seed": None,
        "neurons": neurons,
        **extra,
    }


def test_paper_k15_sets_splits_shared_and_differing_neurons():
    shared = [[2, i] for i in range(14)]
    rows = [
        _summary("top", 15, [*shared, [1, 671]]),
        _summary("top", 15, [*shared, [12, 765]], unit="input", loss="base"),
    ]
    got_shared, write_only, input_only = wps.paper_k15_sets(rows)
    assert got_shared == [(2, i) for i in range(14)]
    assert write_only == (1, 671)
    assert input_only == (12, 765)


def test_paper_k15_sets_raises_when_sets_differ_by_more_than_one():
    rows = [
        _summary("top", 15, [[1, 1], [1, 2]]),
        _summary("top", 15, [[1, 3], [1, 4]], unit="input", loss="base"),
    ]
    with pytest.raises(ValueError, match="Expected 1 differing neuron each"):
        wps.paper_k15_sets(rows)


def test_paper_reproducing_slugs_filters_to_base_passing_paper_rows():
    rows = [
        {"table": "pole", "slug": "b", "base_passes": True},
        {"table": "pole", "slug": "a", "base_passes": True},
        {"table": "pole", "slug": "c", "base_passes": False},
        {"table": "pole", "slug": "d", "base_passes": True, "unit": "input"},
        {"table": "summary", "slug": "e", "base_passes": True},
    ]
    assert wps.paper_reproducing_slugs(rows) == ["a", "b"]


def test_single_plan_builds_all_conditions_and_excludes_target_from_random_draws():
    shared = [(2, 813), (5, 419)]
    plan = wps.single_plan(shared, (1, 671), (12, 765), layer_width=1000, seeds=3)
    names = [c for c, _, _ in plan]
    assert names[:6] == [
        "none",
        "target_alone",
        "rival_alone",
        "shared14",
        "shared14_plus_target",
        "shared14_plus_rival",
    ]
    rand_alone = [(s, ns) for c, s, ns in plan if c == "layer_random_alone"]
    rand_plus = [(s, ns) for c, s, ns in plan if c == "shared14_plus_layer_random"]
    assert len(rand_alone) == 3 and len(rand_plus) == 3
    for (s1, ns1), (s2, ns2) in zip(rand_alone, rand_plus, strict=True):
        assert s1 == s2 and len(ns1) == 1
        assert ns1[0][0] == 1 and ns1[0] != (1, 671)
        assert ns2 == sorted([*shared, ns1[0]])


class _Mlp(nn.Module):
    def __init__(self, width=3, hidden=4):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up(x)))


class _Tiny(nn.Module):
    def __init__(self, layers=3, vocab=5, width=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([type("L", (nn.Module,), {})() for _ in range(layers)])
        for layer in self.model.layers:
            layer.mlp = _Mlp(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        h = self.embed(ids)
        for layer in self.model.layers:
            h = h + layer.mlp(h)
        return type("O", (), {"logits": self.head(h)})()


def test_pairwise_kl_diagnostics_and_top_partner():
    torch.manual_seed(0)
    base, instruct = _Tiny(), _Tiny()
    delta = {
        n: (dict(instruct.named_parameters())[n] - p).detach() for n, p in base.named_parameters()
    }
    windows = [torch.tensor([[0, 1, 2, 3]])]
    held = [torch.tensor([[3, 2, 1, 0]])]
    lp = wp.base_logprobs(base, windows, "cpu")
    held_lp = wp.base_logprobs(base, held, "cpu")
    rows = wps.pairwise_kl_diagnostics(
        base, delta, [(2, 0), (2, 1)], (1, 2), windows, lp, held, held_lp, "cpu"
    )
    assert len(rows) == 2
    assert all(r["table"] == "kl_interaction" for r in rows)
    assert rows[0]["partner"] == [2, 0] and rows[1]["partner"] == [2, 1]
    assert wps.top_interaction_partner([], floor=0.0) is None
    assert wps.top_interaction_partner(rows, floor=100.0) is None
    best = wps.top_interaction_partner(rows, floor=-100.0)
    assert best in ((2, 0), (2, 1))


def test_neuron_profile_and_write_rows(tmp_path):
    torch.manual_seed(0)
    base, instruct = _Tiny(), _Tiny()
    delta = {
        n: (dict(instruct.named_parameters())[n] - p).detach() for n, p in base.named_parameters()
    }

    class _Runner:
        def __init__(self, model):
            self.model = model

        def layer_activations(self, inputs, layers):
            h = self.model.embed(inputs["input_ids"])
            out = {}
            for i, layer in enumerate(self.model.model.layers):
                act = torch.relu(layer.mlp.up(h))
                if i in layers:
                    out[i] = act
                h = h + layer.mlp.down_proj(act)
            return out

    profile = wps.neuron_profile(_Runner(base), delta, [torch.tensor([[0, 1, 2, 3]])], (1, 2))
    assert profile["table"] == "neuron_profile"
    assert profile["layer"] == 1 and profile["neuron"] == 2
    assert profile["column_norm"] > 0 and profile["layer_median_norm"] > 0

    out = tmp_path / "rows.jsonl"
    wps._write_rows(out, [profile])
    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert loaded == [profile]


def test_resume_state_extracts_completed_tables():
    rows = [
        {"table": "base", "slug": "a", "readings": {"passes": True}},
        {"table": "summary", "condition": "none", "seed": None},
        {"table": "neuron_profile", "layer": 1, "neuron": 671},
        {"table": "kl_interaction", "partner": [2, 813], "pair_excess_held_kl": 0.2},
    ]
    on_base, done_conds, done_profiles, kl_rows = wps.resume_state(rows)
    assert on_base == {"a": {"passes": True}}
    assert done_conds == {("none", None)}
    assert done_profiles == {(1, 671)}
    assert len(kl_rows) == 1


import figures_wrapper_prune as fwp  # noqa: E402
import wrapper_prune_single_stats as wpss  # noqa: E402


def _make_single_dataset():
    slugs = [
        ("m/L0/N1-positive", 0, "positive", 0.95, 0.90),
        ("m/L3/N2-positive", 3, "positive", 0.90, 0.85),
        ("m/L14/N3-negative", 14, "negative", 0.82, 0.65),
        ("m/L18/N4-positive", 18, "positive", 0.81, 0.62),
        ("m/L20/N5-negative", 20, "negative", 0.98, 0.95),
    ]
    rows = [
        {
            "table": "base",
            "slug": s,
            "layer": lay,
            "pole": pole,
            "readings": {"specificity": spec, "sensitivity": sens, "passes": True},
        }
        for s, lay, pole, spec, sens in slugs
    ]
    cond_keeps = {
        ("none", None): [True, True, True, True, False],
        ("target_alone", None): [True, True, True, False, False],
        ("rival_alone", None): [True, True, True, True, False],
        ("layer_random_alone", 0): [True, True, True, True, False],
        ("shared14", None): [True, True, True, True, True],
        ("shared14_plus_rival", None): [True, True, True, True, True],
        ("shared14_plus_layer_random", 0): [True, True, True, True, True],
        ("shared14_plus_target", None): [True, True, False, False, True],
        ("partner_alone", None): [True, True, True, True, True],
        ("partner_plus_target", None): [True, True, False, False, True],
        ("shared14_minus_partner_plus_target", None): [True, True, True, True, False],
    }
    kls = {
        "none": 0.075,
        "target_alone": 0.076,
        "rival_alone": 0.075,
        "layer_random_alone": 0.075,
        "shared14": 0.200,
        "shared14_plus_rival": 0.200,
        "shared14_plus_layer_random": 0.200,
        "shared14_plus_target": 0.402,
        "partner_alone": 0.182,
        "partner_plus_target": 0.402,
        "shared14_minus_partner_plus_target": 0.103,
    }
    for (cond, seed), keeps_list in cond_keeps.items():
        rows.append(
            {
                "table": "summary",
                "condition": cond,
                "seed": seed,
                "k": 1 if "alone" in cond else (2 if cond == "partner_plus_target" else 15),
                "keeps": sum(keeps_list),
                "reproduced_on_base": len(slugs),
                "keep_share": round(sum(keeps_list) / len(slugs), 4),
                "held_kl": kls[cond],
                "score_kl": kls[cond],
                "neurons": [],
            }
        )
        for (s, lay, pole, _, _), kp in zip(slugs, keeps_list, strict=True):
            ratio = 0.80 if not kp and cond.endswith("target") else 0.98
            rows.append(
                {
                    "table": "pole",
                    "condition": cond,
                    "seed": seed,
                    "slug": s,
                    "layer": lay,
                    "pole": pole,
                    "base_passes": True,
                    "keeps": kp,
                    "pearson": 0.85 if not kp else 0.97,
                    "ratio": ratio,
                    "changed": {"failed": [] if kp else ["sensitivity"]},
                }
            )
    return rows


def test_single_stats_and_l1_n671_figure():
    rows = _make_single_dataset()
    table = wpss.condition_table(rows)
    by_cond = {r["condition"]: r for r in table}
    assert by_cond["target_alone"]["lost"] == 1
    assert by_cond["shared14_plus_target"]["lost"] == 2
    assert by_cond["shared14"]["recovered"] == 1

    tests = wpss.paired_tests(rows)
    names = {r["comparison"] for r in tests}
    assert "shared14_plus_target vs shared14 (lost)" in names
    assert "partner_plus_target vs partner_alone (lost)" in names
    assert "target_alone vs layer_random_alone seed 0 (lost)" in names

    bd = wpss.broken_breakdown(rows, ("shared14", None), ("shared14_plus_target", None))
    assert bd["broken"] == 2 and bd["survived"] == 3 and bd["broken_in_l0_l1"] == 0
    assert bd["broken_deep_l12_23"] == 2
    assert bd["failed_gates"] == {"sensitivity": 2}

    fig = fwp.l1_n671(rows)
    svg = fig.render()
    assert "Neuron 671 of layer 1 breaks many explanations only when paired" in svg
    assert ".dash{stroke-dasharray:6 4}" in svg


def test_single_stats_cli_and_without_partner(tmp_path):
    from click.testing import CliRunner

    rows = _make_single_dataset()
    no_partner = [
        r for r in rows if r.get("condition") not in ("partner_alone", "partner_plus_target")
    ]
    names = {r["comparison"] for r in wpss.paired_tests(no_partner)}
    assert "partner_plus_target vs partner_alone (lost)" not in names

    path = tmp_path / "single.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    res = CliRunner().invoke(wpss.main, [str(path)])
    assert res.exit_code == 0
    out_rows = [json.loads(line) for line in res.output.splitlines() if line]
    tables = {r["table"] for r in out_rows}
    assert {"condition", "paired_test", "broken_breakdown"} <= tables


def test_load_paper_records_skips_missing_folders(tmp_path):
    assert wps.load_paper_records(tmp_path, "Qwen/Qwen2.5-0.5B", ["missing/slug"]) == []
