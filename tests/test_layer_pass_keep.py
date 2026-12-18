"""Layer pass rate against keep share under fine-tuning (scripts/layer_pass_keep.py, #7340)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).parents[1] / "scripts"
_SPEC = importlib.util.spec_from_file_location("layer_pass_keep", _SCRIPTS / "layer_pass_keep.py")
lpk = importlib.util.module_from_spec(_SPEC)
sys.modules["layer_pass_keep"] = lpk
_SPEC.loader.exec_module(lpk)

MODEL = lpk.MODEL


def _stats(first):
    """One ``layer`` row per layer, with ``first[layer]`` of 10 units VERIFIED at first."""
    return [
        {"table": "layer", "model": MODEL, "layer": layer, "units": 10,
         "first_verified": k, "standing_verified": min(10, k + layer % 2)}
        for layer, k in enumerate(first)
    ]  # fmt: skip


def _poles(keeps_per_layer, poles=4):
    """Fisher-keep ``pole`` rows: ``keeps_per_layer[layer]`` of ``poles`` keep in a layer."""
    rows = []
    for layer, k in enumerate(keeps_per_layer):
        for i in range(poles):
            rows.append({"table": "pole", "slug": f"{MODEL}/L{layer}/N{i}", "layer": layer,
                         "keeps": i < k, "keeps_chat": i < k})  # fmt: skip
    return rows


def _labels(token_layers):
    """Label pole N0 of each layer in ``token_layers`` token-set; label the rest context."""
    return [
        {"table": "pole", "model": MODEL, "slug": f"{MODEL}/L{layer}/N{i}",
         "label": "token-set" if (layer in token_layers and i == 0) else "context"}
        for layer in range(lpk.LAYERS) for i in range(4)
    ]  # fmt: skip


def test_spearman_matches_known_values_and_gives_nan_for_a_constant_list():
    assert lpk.spearman([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0]) == pytest.approx(0.8)
    assert math.isnan(lpk.spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


def test_partial_spearman_removes_a_shared_covariate():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    z = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]
    assert lpk.spearman(x, y) > 0.8
    # z explains x fully, so nothing is left to correlate.
    assert math.isnan(lpk.partial_spearman(x, y, z))
    assert lpk.partial_spearman(x, y, [1.0, 2.0, 2.0, 1.0, 1.0, 2.0]) == pytest.approx(
        lpk.spearman(x, y), abs=0.05
    )


def test_percentile_interpolates_between_values():
    assert lpk.percentile([0.0, 10.0], 0.25) == 2.5
    assert lpk.percentile([3.0, 1.0, 2.0], 1.0) == 3.0


def test_bootstrap_gives_an_interval_and_drops_nan_resamples():
    x = [float(i) for i in range(12)]
    ci, used = lpk.bootstrap(lpk.spearman, [x, x], 200, 0)
    assert ci == [1.0, 1.0]
    assert 0 < used <= 200
    ci, used = lpk.bootstrap(lpk.spearman, [[1.0, 1.0], [1.0, 2.0]], 20, 0)
    assert used == 0 and all(math.isnan(v) for v in ci)


def test_permutation_p_is_small_for_a_perfect_order_and_one_for_nan():
    x = [float(i) for i in range(10)]
    assert lpk.permutation_p(lpk.spearman, [x, x], 500, 0) < 0.01
    assert lpk.permutation_p(lpk.spearman, [x, [1.0] * 10], 50, 0) == 1.0
    # With three layers, half the orders reach |rho| = 0.5 or more.
    columns = [[1.0, 2.0, 3.0], [1.0, 3.0, 2.0]]
    assert lpk.permutation_p(lpk.spearman, columns, 600, 0) > 0.5


def test_pass_rates_keep_only_the_model_and_sort_by_layer():
    rows = _stats([5, 2]) + [{"table": "layer", "model": "other", "layer": 0, "units": 1,
                              "first_verified": 1, "standing_verified": 1},
                             {"table": "model", "model": MODEL}]  # fmt: skip
    rates = lpk.pass_rates(reversed(rows))
    assert rates["first"] == [0.5, 0.2]
    assert rates["standing"] == [0.5, 0.3]
    assert rates["units"] == [10, 10]


def test_outcomes_read_both_papers_and_skip_unreproduced_poles():
    pole = {"table": "pole", "slug": "a", "layer": 1, "keeps": False, "keeps_chat": True}
    fisher = [{"table": "summary"}, pole]
    seq = [{"table": "stage"}]
    for arm in ("base", "instruct"):
        for stage in range(2):
            for slug, reproduces in (("a", True), ("b", False)):
                keeps = reproduces if (arm, stage) == ("base", 0) else True
                seq.append({"table": "pole", "arm": arm, "stage": stage, "slug": slug,
                            "layer": 2, "keeps": keeps})  # fmt: skip
    out = lpk.outcomes(fisher, iter(seq))
    assert sorted(out) == ["base_stage1", "instruct", "instruct_chat", "instruct_stage0",
                           "instruct_stage1"]  # fmt: skip
    assert out["instruct"] == [{"slug": "a", "layer": 1, "keeps": False}]
    assert out["instruct_chat"] == [{"slug": "a", "layer": 1, "keeps": True}]
    assert [p["slug"] for p in out["instruct_stage0"]] == ["a"]


def test_labels_by_layer_and_token_set_share():
    label = lpk.labels(_labels({0}) + [{"table": "share", "model": MODEL}])
    poles = [{"slug": f"{MODEL}/L0/N{i}", "layer": 0, "keeps": True} for i in range(4)]
    poles.append({"slug": "unlabelled", "layer": 1, "keeps": False})
    share = lpk.token_set_share(poles, label)
    assert share[0] == 0.25
    assert math.isnan(share[1])
    counts = lpk.by_layer(poles)
    assert counts[0] == {"layer": 0, "poles": 4, "keeps": 4}
    assert counts[1] == {"layer": 1, "poles": 1, "keeps": 0}
    assert len(counts) == lpk.LAYERS


def test_analyse_finds_a_planted_relation_and_both_controls():
    first = [layer % 8 + 1 for layer in range(lpk.LAYERS)]
    rows = lpk.analyse(_stats(first), _poles([min(4, k // 2) for k in first]), [],
                       _labels({0, 1}), resamples=200)  # fmt: skip
    summary = rows[0]
    assert summary["table"] == "summary" and summary["audited_units"] == 240
    assert summary["labelled_poles"] == 96
    layers = [r for r in rows if r["table"] == "layer" and r["outcome"] == "instruct"]
    assert len(layers) == lpk.LAYERS
    assert layers[0]["token_set_share"] == 0.25 and layers[2]["token_set_share"] == 0.0
    assert layers[0]["no_token_set_poles"] == 3
    tests = {r["test"]: r for r in rows if r["table"] == "test"}
    assert set(tests) == {f"{m}:{o}:{c}" for m in ("first", "standing")
                          for o in ("instruct", "instruct_chat")
                          for c in ("none", "partial", "no_token_set")}  # fmt: skip
    planted = tests["first:instruct:none"]
    assert planted["rho"] > 0.9 and planted["p"] < 0.05 and planted["layers"] == 24
    assert planted["ci95"][0] > 0.5
    assert tests["first:instruct:partial"]["rho"] > 0.8
    assert tests["first:instruct:no_token_set"]["rho"] > 0.8


def test_analyse_leaves_out_a_layer_with_no_labelled_pole_under_partial():
    first = [layer % 8 + 1 for layer in range(lpk.LAYERS)]
    labels = [r for r in _labels(set()) if "/L5/" not in r["slug"]]
    rows = lpk.analyse(_stats(first), _poles([2] * lpk.LAYERS), [], labels, resamples=20)
    tests = {r["test"]: r for r in rows if r["table"] == "test"}
    assert tests["first:instruct:partial"]["layers"] == 23
    assert tests["first:instruct:none"]["layers"] == 24
    # Every layer keeps the same share, so the correlation is not a number.
    assert tests["first:instruct:none"]["p"] == 1.0


def test_main_writes_then_checks_the_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lpk, "render", lambda resamples: json.dumps({"n": resamples}) + "\n")
    out = tmp_path / "out.jsonl"
    assert lpk.main(["--check", "--out", str(out)]) == 1
    assert "stale" in capsys.readouterr().out
    assert lpk.main(["--out", str(out), "--resamples", "3"]) == 0
    assert out.read_text() == '{"n": 3}\n'
    assert lpk.main(["--check", "--out", str(out), "--resamples", "3"]) == 0
    assert lpk.main(["--check", "--out", str(out), "--resamples", "4"]) == 1


def test_render_reads_the_stored_inputs(monkeypatch, tmp_path):
    inputs = {"STATS": _stats([1] * lpk.LAYERS), "FISHER": _poles([1] * lpk.LAYERS),
              "SEQUENTIAL": [], "TOKEN_SET": _labels(set())}  # fmt: skip
    for name, rows in inputs.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
        monkeypatch.setattr(lpk, name, path)
    lines = lpk.render(5).splitlines()
    assert json.loads(lines[0])["resamples"] == 5
    assert len(lines) == 1 + 2 * lpk.LAYERS + 2 * 2 * 3
