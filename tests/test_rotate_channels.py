"""ROTATE's channels against VERIFIED explanations (scripts/rotate_channels.py, issue #5871)."""

import json
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rotate_channels as rc  # noqa: E402
import rotate_judge as rj  # noqa: E402
import rotate_pursuit as rp  # noqa: E402

FAST = rp.PursuitConfig(num_channels=2, max_steps=400, convergence_min_steps=200,
                        checkpoint_every=20, learning_rate=0.05, warmup_steps=10)  # fmt: skip


def _vocab(seed: int = 0, vocab: int = 300, d: int = 12) -> torch.Tensor:
    return torch.randn(vocab, d, generator=torch.Generator().manual_seed(seed))


def test_kurtosis_matches_the_population_formula():
    x = torch.randn(3, 500, generator=torch.Generator().manual_seed(2))
    z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True, unbiased=False)
    assert torch.allclose(rp.kurtosis(x, axis=1), (z**4).mean(1) - 3, atol=1e-5)


def test_a_reflection_keeps_the_norm_and_is_its_own_inverse():
    gen = torch.Generator().manual_seed(3)
    vecs, house = torch.randn(4, 6, generator=gen), torch.randn(4, 6, generator=gen)
    once = rp.reflect(vecs, house)
    assert torch.allclose(once.norm(dim=1), vecs.norm(dim=1), atol=1e-5)
    assert torch.allclose(rp.reflect(once, house), vecs, atol=1e-5)


def test_deweight_high_norm_hits_the_top_percent_only():
    unembed = torch.ones(200, 4)
    unembed[7] *= 10
    weights = rp.deweight_high_norm(unembed)
    assert weights[7] == pytest.approx(1e-4)
    assert int((weights == 1).sum()) == 199


@pytest.mark.parametrize(("values", "expected"), [
    ([0.0] * 50 + [10.0], {50}),       # a high tail
    ([0.0] * 50 + [-10.0], {50}),      # a low tail
])  # fmt: skip
def test_tail_mask_reads_the_side_of_the_skew(values, expected):
    mask = rp.tail_mask(torch.tensor(values), threshold=4.0, small_skew=0.5)
    assert set(torch.nonzero(mask).flatten().tolist()) == expected


def test_tail_mask_reads_both_tails_when_the_skew_is_small():
    values = torch.tensor([0.0] * 100 + [10.0, -10.0])
    mask = rp.tail_mask(values, threshold=4.0, small_skew=10.0)
    assert set(torch.nonzero(mask).flatten().tolist()) == {100, 101}


def test_find_channels_recovers_a_planted_token_direction():
    unembed = _vocab()
    target = unembed[5] / unembed[5].norm()
    noise = torch.randn(12, generator=torch.Generator().manual_seed(9))
    vec = (target + 0.6 * noise / noise.norm()).unsqueeze(0)
    channels = rp.find_channels(vec, unembed, FAST, seed=1)
    assert channels.shape == (1, 2, 12)
    first = channels[0, 0]
    before = float(rp.kurtosis(unembed @ vec[0]).abs())
    assert float(rp.kurtosis(unembed @ first).abs()) >= before
    assert 5 in rc.top_ids(unembed @ first, "skew", 3)


def test_find_channel_stops_when_every_loss_is_flat():
    unembed = _vocab(4)
    cfg = rp.PursuitConfig(num_channels=1, max_steps=5000, convergence_min_steps=50,
                           convergence_window=10, convergence_std=1e9,
                           learning_rate=0.0)  # fmt: skip
    vecs = torch.randn(2, 12, generator=torch.Generator().manual_seed(5))
    out = rp.find_channel(
        vecs, unembed.T.contiguous(), torch.ones(2, 300), cfg, torch.Generator().manual_seed(0)
    )
    assert out.shape == (2, 12)


def test_top_ids_reads_the_low_tail_on_a_negative_skew_and_high_on_zero():
    assert rc.top_ids(torch.tensor([0.0, 0.0, -5.0, 1.0]), "skew", 1) == [2]
    assert rc.top_ids(torch.tensor([-1.0, 1.0]), "skew", 1) == [1]
    assert rc.top_ids(torch.tensor([3.0, -2.0, 1.0]), "low", 2) == [1, 2]


def test_pick_controls_avoids_verified_neurons_and_is_seeded():
    poles = [{"slug": f"s{i}", "layer": 0, "neuron": i} for i in range(3)]
    first = rc.pick_controls(poles, width=5)
    assert set(first.values()) <= {3, 4}
    assert first == rc.pick_controls(poles, width=5)


def test_pick_controls_refuses_a_full_layer():
    poles = [{"slug": "a", "layer": 1, "neuron": 0}, {"slug": "b", "layer": 1, "neuron": 1}]
    with pytest.raises(ValueError, match="layer 1"):
        rc.pick_controls(poles, width=2)


def test_read_channels_signs_the_raw_projection_by_the_pole():
    unembed = torch.eye(4)
    vec = torch.tensor([1.0, 0.0, 0.0, -2.0])
    channels = torch.stack([vec, torch.tensor([0.0, 1.0, 0.0, 0.0])])
    decode = lambda ids: [f"t{i}" for i in ids]  # noqa: E731
    pos = rc.read_channels(vec, channels, unembed, 1.0, decode)
    neg = rc.read_channels(vec, channels, unembed, -1.0, decode)
    assert pos["raw"][0] == "t0" and neg["raw"][0] == "t3"
    assert pos["skew"][0][0] == neg["skew"][0][0] == "t3"  # the skew ignores the pole
    assert pos["pole"][0][0] == "t0" and neg["pole"][0][0] == "t3"
    assert pos["cos"][0] == pytest.approx(1.0)
    assert len(pos["kurtosis"]) == 2


def test_summarise_group_pairs_poles_with_controls_and_reads_the_judge():
    hits = {"top": True, "any": True, "top_pole": False, "any_pole": False, "raw": True}
    miss = dict.fromkeys(hits, False)
    rows = [{"slug": "a", "side": "in", "pole_hits": hits, "control_hits": miss},
            {"slug": "b", "side": "in", "pole_hits": miss, "control_hits": miss}]  # fmt: skip
    out = rc.summarise_group(rows, {"a|in": "pole", "b|in": "control"})
    assert out["top"]["pole"]["k"] == 1 and out["top"]["control"]["k"] == 0
    assert out["top"]["diff"] == 0.5
    assert out["judge"]["n"] == 2 and out["judge"]["k"] == 1
    assert out["top_vs_raw"] == {"top_only": 0, "raw_only": 0, "diff_ci": [0.0, 0.0]}
    assert rc.summarise_group([], {})["top"]["diff"] is None


def test_groups_split_labelled_rows_only():
    rows = [{"model": "m", "side": "in", "label": "token-set"},
            {"model": "m", "side": "out", "label": "mixed"},
            {"model": "m", "side": "in", "label": "unlabelled"}]  # fmt: skip
    out = rc.groups(rows)
    assert len(out["all"]) == 3 and len(out["labelled"]) == 2
    assert len(out["label=context"]) == 1 and len(out["label=token-set"]) == 1
    assert "side=out|label=context" in out and len(out["model=m|side=in"]) == 2


def _row(slug: str, side: str) -> dict:
    return {"slug": slug, "side": side, "explanation": f"e {slug}", "label": "token-set",
            "pole_channels": {"skew": [["p"]]}, "control_channels": {"skew": [["c"]]}}  # fmt: skip


def test_judge_items_hide_the_pole_and_load_answers_unblinds_them(tmp_path):
    rows = [_row(f"s{i}", "in") for i in range(20)]
    items = rj.judge_items(rows)
    assert {it["pole_is"] for it in items} == {"a", "b"}
    for it in items:
        assert it[it["pole_is"]] == ["p"]
    rj.write_judge(rows, tmp_path)
    assert len(json.loads((tmp_path / "key-0.json").read_text())) == 20
    assert "pole_is" not in (tmp_path / "items-0.json").read_text()
    (tmp_path / "answers-0.json").write_text(
        json.dumps([{"id": it["id"], "choice": "a"} for it in items])
    )
    answers = rj.load_answers(tmp_path)
    assert all(
        answers[f"{it['slug']}|in"] == ("pole" if it["pole_is"] == "a" else "control")
        for it in items
    )


def test_load_labels_reads_first_rater_files_only(tmp_path):
    (tmp_path / "labels-0.json").write_text(
        json.dumps([{"slug": "a", "label": "context", "reason": "r"}])
    )
    (tmp_path / "second-labels-0.json").write_text(
        json.dumps([{"slug": "a", "label": "token-set"}])
    )
    assert rc.load_labels(tmp_path) == {"a": "context"}


def test_summarise_command_writes_every_group(tmp_path):
    hits = {"top": True, "any": True, "top_pole": True, "any_pole": True, "raw": False}
    rows = [{"slug": "a\u2028", "side": "in", "model": "m", "label": "token-set", "pole_hits": hits,
             "control_hits": dict.fromkeys(hits, False)}]  # fmt: skip
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
    judge = tmp_path / "judge"
    judge.mkdir()
    (judge / "key-0.json").write_text(
        json.dumps([{"id": "0000", "slug": "a\u2028", "side": "in", "pole_is": "b"}])
    )
    (judge / "answers-0.json").write_text(json.dumps([{"id": "0000", "choice": "b"}]))
    out = tmp_path / "summary.json"
    args = ["summarise", "--rows", str(rows_path), "--judge-dir", str(judge), "--out", str(out)]
    result = CliRunner().invoke(rc.cli, args)
    assert result.exit_code == 0, result.output
    summary = json.loads(out.read_text())
    assert summary["all"]["judge"]["k"] == 1 and summary["label=token-set"]["top"]["pole"]["k"] == 1
    assert summary["all"]["top_vs_raw"]["top_only"] == 1


def test_collect_poles_sorts_by_slug_and_marks_missing_labels():
    from types import SimpleNamespace as NS

    def record(slug, neuron):
        ident = NS(slug=slug, layer=1, neuron_idx=neuron, pole=NS(value="positive"))
        return NS(submission=NS(identifier=ident, natural_language_explanation="x",
                                activating_tokens=("a",)))  # fmt: skip

    poles = rc.collect_poles([record("b", 2), record("a", 1)], "m", {"a": "context"})
    assert [p["slug"] for p in poles] == ["a", "b"]
    assert [p["label"] for p in poles] == ["context", "unlabelled"]
    assert poles[0]["pole"] == "positive" and poles[0]["tokens"] == ["a"]
