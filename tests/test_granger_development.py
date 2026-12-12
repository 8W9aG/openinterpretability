"""``scripts/granger_development.py`` and ``scripts/granger_stats.py`` (#4588)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "granger_development", _SCRIPTS / "granger_development.py"
)
gd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gd)

import granger_stats as gs  # noqa: E402 - a script beside granger_development


def test_betainc_matches_closed_forms_and_its_limits():
    x = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
    # I_x(1, 1) = x, and I_x(2, 3) = 1 - (1-x)^3 (1 + 3x), from the binomial sum.
    assert np.allclose(gs.betainc(1.0, 1.0, x), x)
    assert np.allclose(gs.betainc(2.0, 3.0, x), 1 - (1 - x) ** 3 * (1 + 3 * x))
    # A point above (a+1)/(a+b+2) goes through the symmetry, a point below does not.
    assert np.allclose(gs.betainc(5.0, 0.5, np.array([0.1, 0.95])),
                       1 - gs.betainc(0.5, 5.0, np.array([0.9, 0.05])))  # fmt: skip


def test_f_sf_matches_known_tails():
    # F(1, d) is the square of a t with d degrees of freedom; F(2, d2) has a closed form.
    assert gs.f_sf(1.0, 2, 100) == pytest.approx((1 + 2 * 1.0 / 100) ** -50, rel=1e-10)
    assert gs.f_sf(3.0, 2, 100) == pytest.approx((1 + 2 * 3.0 / 100) ** -50, rel=1e-10)
    # The two-sided t(∞) tail at 1.96 is 0.05; F(1, 10^6) is near it.
    assert gs.f_sf(1.96**2, 1, 10**6) == pytest.approx(0.05, abs=1e-4)
    assert np.allclose(gs.f_sf(np.array([0.0, -1.0, np.nan]), 2, 50), 1.0)


def test_lagged_aligns_each_lag_with_its_target():
    x = np.arange(6.0)
    got = gs.lagged(x, 2, 3)  # targets x[3:] = 3, 4, 5
    assert got.tolist() == [[2, 1], [3, 2], [4, 3]]
    batch = gs.lagged(np.stack([x, 10 * x]), 1, 2)
    assert batch.shape == (2, 4, 1) and batch[1, 0, 0] == 10


def test_rss_is_zero_for_an_exact_fit_and_batches():
    design = np.stack([np.ones(5), np.arange(5.0)], axis=1)
    assert gs.rss(design, 2 + 3 * np.arange(5.0)) == pytest.approx(0, abs=1e-18)
    batch = np.stack([design, design])
    assert gs.rss(batch, np.array([0.0, 1, 0, 1, 0])).shape == (2,)
    twice = np.concatenate([design, design[:, 1:]], axis=1)  # a repeated column
    assert gs.rss(twice, 2 + 3 * np.arange(5.0)) == pytest.approx(0, abs=1e-12)


def _planted(n=200, seed=0):
    """A drives B with a lag of 1; C is independent."""
    rng = np.random.default_rng(seed)
    a, c = rng.normal(size=n), rng.normal(size=n)
    b = np.r_[0, 0.8 * a[:-1]] + 0.5 * rng.normal(size=n)
    return a, b, c


def test_granger_finds_a_planted_link_in_one_direction_only():
    a, b, c = _planted()
    p, lag = gs.granger(np.stack([a, c]), b)
    assert p[0] < 1e-10 and lag[0] == 1  # A → B
    assert p[1] > 0.01  # C does not cause B
    back, _ = gs.granger(b[None], a)
    assert back[0] > 0.01  # B does not cause A


def test_conditioning_on_the_common_driver_removes_its_link():
    rng = np.random.default_rng(1)
    z = rng.normal(size=300)
    a = np.r_[0, z[:-1]] + 0.3 * rng.normal(size=300)  # z drives A at lag 1
    b = np.r_[0, 0, z[:-2]] + 0.3 * rng.normal(size=300)  # and B at lag 2: A seems to lead B
    alone, _ = gs.granger(a[None], b)
    given, _ = gs.granger(a[None], b, z[None])
    assert alone[0] < 1e-6 and given[0] > 0.01


def test_granger_matrix_is_indexed_cause_then_effect():
    a, b, c = _planted()
    p, lags = gs.granger_matrix(np.stack([a, b, c]))
    assert np.isnan(np.diag(p)).all() and (np.diag(lags) == 0).all()
    assert p[0, 1] < 1e-10 and p[1, 0] > 0.01
    unrelated = [np.random.default_rng(10 + i).normal(size=(1, 200)) for i in range(3)]
    p_given, _ = gs.granger_matrix(np.stack([a, b, c]), unrelated)
    assert p_given[0, 1] < 1e-10  # an unrelated covariate keeps the link


def test_bh_keeps_the_largest_rank_under_its_line():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # The lines are 0.005 i: 0.039 > 0.015 at rank 3, so only the first two pass.
    assert gs.bh(p).tolist() == [True, True] + [False] * 8
    square = gs.bh(np.array([[np.nan, 0.01], [0.02, np.nan]]))
    assert square.tolist() == [[False, True], [True, False]]
    assert not gs.bh(np.array([np.nan, np.nan])).any()
    assert not gs.bh(np.array([0.5, 0.9])).any()


def test_adf_rejects_a_unit_root_for_noise_and_not_for_a_walk():
    rng = np.random.default_rng(2)
    noise = rng.normal(size=300)
    walk = np.cumsum(rng.normal(size=300))
    crit = gs.adf_critical(300)
    assert gs.adf_stat(noise) < crit < gs.adf_stat(walk)


def test_adf_critical_is_mackinnons_five_percent_value():
    assert gs.adf_critical(100) == pytest.approx(-2.86154 - 0.028903 - 0.0004234 - 0.00004004)
    assert gs.adf_critical(10**9) == pytest.approx(-2.86154, abs=1e-6)


def test_circular_shift_keeps_the_values_and_moves_them_far_enough():
    rng = np.random.default_rng(3)
    x = np.arange(40.0)
    for _ in range(50):
        y = gs.circular_shift(x, rng)
        offset = int(y.tolist().index(0.0))
        assert sorted(y) == sorted(x)
        assert gs.SHIFT_MARGIN <= offset <= x.size - gs.SHIFT_MARGIN


def test_null_counts_finds_few_links_once_the_alignment_is_broken():
    a, b, c = _planted(n=150)
    series = np.stack([a, b, c])
    for kind in ("shift", "shuffle"):
        counts = gs.null_counts(series, kind, draws=5)
        assert len(counts) == 5 and max(counts) <= 1
    with pytest.raises(ValueError, match="unknown null"):
        gs.null_counts(series, "flip", draws=1)


def test_null_counts_resume_from_the_cache_and_skip_draws_of_other_data(tmp_path):
    a, b, c = _planted(n=60)
    series = np.stack([a, b, c])
    cache = tmp_path / "draws.jsonl"
    plain = gs.null_counts(series, "shift", draws=4)
    assert plain == [gs.null_draw(series, "shift", d) for d in range(4)]
    assert gs.null_counts(series, "shift", draws=4, cache=cache) == plain
    lines = cache.read_text().splitlines()
    assert len(lines) == 4
    # A crash after two draws: the run starts again and adds only the two missing draws.
    cache.write_text("\n".join(lines[:2]) + "\n")
    assert gs.null_counts(series, "shift", draws=4, cache=cache) == plain
    assert len(cache.read_text().splitlines()) == 4
    # A false count in the cache is used, which shows that the draw is not run again.
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    rows[0]["count"] = 99
    cache.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert gs.null_counts(series, "shift", draws=4, cache=cache)[rows[0]["draw"]] == 99
    # Other data, another kind and another seed do not use those draws.
    assert 99 not in gs.null_counts(series * 2.0, "shift", draws=4, cache=cache)
    assert 99 not in gs.null_counts(series, "shuffle", draws=4, cache=cache)
    assert 99 not in gs.null_counts(series, "shift", draws=4, seed=1, cache=cache)


def test_zscore_and_mean_of_others():
    x = np.array([[1.0, 2, 3], [2.0, 4, 6], [3.0, 2, 1]])
    z = gs.zscore(x)
    assert np.allclose(z.mean(axis=1), 0) and np.allclose(z.std(axis=1), 1)
    others = gs.mean_of_others(x)
    assert len(others) == 3 and others[0].shape == (1, 3)
    assert np.allclose(others[0][0], (z[1] + z[2]) / 2)


def test_permutation_p_separates_far_groups_from_the_same_group():
    rng = np.random.default_rng(4)
    far = gs.permutation_p(rng.normal(5, 1, 30), rng.normal(0, 1, 30), draws=200)
    same = gs.permutation_p(rng.normal(0, 1, 30), rng.normal(0, 1, 30), draws=200)
    assert far == pytest.approx(1 / 201) and same > 0.05


def test_pole_parts_reads_layer_neuron_and_sign():
    assert gs.pole_parts("EleutherAI--pythia-70m/L5/N674-positive") == (5, 674, 1)
    assert gs.pole_parts("EleutherAI--pythia-70m/L3/N866-negative") == (3, 866, -1)


def test_wiring_is_the_signed_cosine_for_pairs_in_layer_order():
    eye = np.eye(2)
    w_out = {0: eye, 1: eye}  # d_model 2, d_mlp 2: neuron i writes e_i
    w_in = {0: eye, 1: np.array([[1.0, 0.0], [1.0, 1.0]])}  # L1/N1 reads e_0 + e_1
    slugs = ["m/L0/N0-positive", "m/L0/N1-negative", "m/L1/N0-positive", "m/L1/N1-positive"]
    cos = gs.wiring(slugs, w_in, w_out)
    assert set(cos) == {(0, 2), (0, 3), (1, 2), (1, 3)}  # only earlier → later
    assert cos[0, 2] == pytest.approx(1.0)
    assert cos[1, 2] == pytest.approx(0.0)
    assert cos[1, 3] == pytest.approx(-1 / math.sqrt(2))  # the negative pole flips the sign


def _series_file(tmp_path, values, loss):
    """Write a ``measure`` file for the poles and series in ``values``."""
    steps = [1000 * (i + 1) for i in range(len(loss))]
    rows = [{"table": "selection"}]
    rows += [{"table": "top", "slug": s, "windows": [0]} for s in values]
    for i, step in enumerate(steps):
        rows += [{"table": "pole", "slug": s, "step": step, "top": v[i], "mean": v[i] / 2}
                 for s, v in values.items()]  # fmt: skip
        rows.append({"table": "loss", "step": step, "loss": loss[i]})
    path = tmp_path / "series.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_done_steps_and_load_series(tmp_path):
    assert gd._done_steps(tmp_path / "none.jsonl") == set()
    path = _series_file(tmp_path, {"m/L0/N1-positive": [1, 2, 3], "m/L1/N2-positive": [4, 5, 6]},
                        [3.0, 2.5, 2.0])  # fmt: skip
    assert gd._done_steps(path) == {1000, 2000, 3000}
    slugs, steps, series, loss = gd.load_series(path, "mean")
    assert slugs == ["m/L0/N1-positive", "m/L1/N2-positive"] and steps == [1000, 2000, 3000]
    assert series.tolist() == [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]] and loss.tolist() == [3, 2.5, 2]
    _, late, series, loss = gd.load_series(path, "mean", start=2000)
    assert late == [2000, 3000] and series.tolist() == [[1.0, 1.5], [2.5, 3.0]]
    assert loss.tolist() == [2.5, 2]


def test_analyse_series_finds_the_planted_link_and_drops_a_constant_pole():
    rng = np.random.default_rng(5)
    n = 144
    a = np.cumsum(rng.normal(size=n))  # levels; their differences carry the link
    db = np.r_[0, 0.9 * np.diff(a)[:-1]] + 0.3 * rng.normal(size=n - 1)
    b = np.r_[0, np.cumsum(db)]
    c = np.cumsum(rng.normal(size=n))
    flat = np.full(n, 0.17)
    slugs = ["m/L0/N1-positive", "m/L2/N2-positive", "m/L1/N3-positive", "m/L3/N4-negative"]
    loss = 3 + np.cumsum(0.01 * rng.normal(size=n))
    rows, tested = gd.analyse_series(slugs, np.stack([a, b, c, flat]), loss, draws=3)
    station, granger, *nulls = rows
    assert station["dropped"] == ["m/L3/N4-negative"] and station["poles"] == 3
    assert station["diffs_stationary"] == 3 and station["points"] == n - 1
    assert granger["pairs"] == 6 and granger["links"] >= 1 and tested["found"][0, 1]
    assert granger["kept_given_both"] >= 1
    assert [r["kind"] for r in nulls] == ["shift", "shuffle"]
    assert all(r["observed"] == granger["links"] and len(r["counts"]) == 3 for r in nulls)
    no_nulls, _ = gd.analyse_series(slugs, np.stack([a, b, c, flat]), loss, draws=0)
    assert [r["table"] for r in no_nulls] == ["stationarity", "granger"]

    cos = {(0, 1): 0.5, (0, 2): -0.1, (2, 1): 0.05}
    (structure,) = gd.structure_rows(tested, cos, draws=50)
    assert structure["all"] == {"up": 3, "down": 3, "same": 0}
    assert structure["links"]["up"] >= 1 and structure["wired_pairs"] == 3
    assert structure["by_layer"][0][2] == [1, 1]  # L0 → L2 is one pair, and a link
    assert sum(cell[0] for line in structure["by_layer"] for cell in line) == 6
    links = gd.link_rows(tested, cos)
    first = links[0]
    assert (first["cause"], first["effect"], first["cos"]) == (slugs[0], slugs[1], 0.5)
    assert all(r["table"] == "link" for r in links)
    assert [r["p"] for r in links] == sorted(r["p"] for r in links)


def test_structure_rows_leave_out_the_wiring_test_when_a_group_is_empty():
    tested = {"slugs": ["m/L0/N1-positive", "m/L1/N2-positive"],
              "found": np.array([[False, False], [False, False]])}  # fmt: skip
    (row,) = gd.structure_rows(tested, {(0, 1): 0.3}, draws=10)
    assert row["wired_links"] == 0 and "cos_p" not in row
    assert gd.link_rows({**tested, "pvalues": np.ones((2, 2)), "lags": np.ones((2, 2)),
                         "by_both": np.ones((2, 2))}, {}) == []  # fmt: skip


def test_drop_checkpoint_deletes_only_new_revisions_of_the_model(monkeypatch):
    import types

    import huggingface_hub

    deleted = []

    def rev(ref, commit):
        return types.SimpleNamespace(refs={ref}, commit_hash=commit)

    cache = types.SimpleNamespace(
        repos=[types.SimpleNamespace(repo_id=gd.MODEL, revisions=[rev("step1000", "a"),
                                                                  rev("step2000", "b")]),
               types.SimpleNamespace(repo_id="other", revisions=[rev("step1000", "c")])],
        delete_revisions=lambda *h: types.SimpleNamespace(execute=lambda: deleted.append(h)),
    )  # fmt: skip
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: cache)
    gd._drop_checkpoint("step1000", keep={"step2000"})
    assert deleted == [("a",)]
    gd._drop_checkpoint("step2000", keep={"step2000"})  # cached before the run: kept
    gd._drop_checkpoint("step9000", keep=set())  # not in the cache: nothing to delete
    assert deleted == [("a",)]


def test_order_p_is_small_when_every_link_points_up_and_one_with_no_order():
    layer = [0] * 10 + [1] * 10
    up = [(a, b) for a in range(10) for b in range(10, 20)][:40]
    assert gs.order_p(layer, up, draws=200) < 0.05
    balanced = up + [(b, a) for a, b in up]
    assert gs.order_p(layer, balanced, draws=50) == 1.0  # excess 0, every draw reaches it
    assert gs.order_p(layer, [], draws=5) == 1.0
    assert gs.order_p(layer, up, draws=20) == gs.order_p(layer, up, draws=20)  # seeded


def test_structure_rows_use_the_links_that_key_names():
    tested = {"slugs": ["m/L0/N1-positive", "m/L1/N2-positive"],
              "found": np.array([[False, True], [False, False]]),
              "kept": np.array([[False, False], [True, False]])}  # fmt: skip
    (found,) = gd.structure_rows(tested, {}, draws=10)
    (kept,) = gd.structure_rows(tested, {}, draws=10, key="kept")
    assert found["links_from"] == "found" and found["links"] == {"up": 1, "down": 0, "same": 0}
    assert kept["links_from"] == "kept" and kept["links"] == {"up": 0, "down": 1, "same": 0}
    assert 0 < found["order_p"] <= 1
