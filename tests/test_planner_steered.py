"""Explore draws steered by the verify predictor's ranking (#3669)."""

import json
import math
import random

import numpy as np
import pytest
import torch

from openinterpretability import planner, planner_steered
from openinterpretability.harness.hook_helpers import activation_histogram, pole_strength
from openinterpretability.harness.scanning.confounds import ConfoundAccumulator
from openinterpretability.harness.scanning.layer_cache import ENV, LayerCache
from openinterpretability.planner_steered import (
    FEATURES,
    FEATURES_FILE,
    RANKING,
    entry_features,
    explained_share,
    histogram_shares,
    pole_features,
    pole_score,
    ranked_rows,
    steered_draw,
    steered_draws,
    top_rows,
)

MODEL = "toy/model"
ROWS, WIDTH = 400, 6


def _scan():
    """Random activations of a layer, with each row's token, position and counted flag."""
    g = np.random.default_rng(0)
    ids, positions = g.integers(0, 9, ROWS), np.arange(ROWS) % 20
    acts = g.normal(size=(ROWS, WIDTH)) ** 3 + 0.5 * ids[:, None] * g.normal(size=WIDTH)
    acts[:, 5] = 0.0  # both poles are dead
    return acts.astype(np.float32), ids, positions, g.random(ROWS) > 0.2


def _entry(root, layer):
    """The scan of ``_scan`` as a cached entry under ``root``."""
    acts, ids, positions, counted = _scan()
    path = root / MODEL.replace("/", "--") / f"L{layer}" / ("a" * 20)
    path.mkdir(parents=True)
    acts.tofile(path / "acts.bin")
    for name, array in (("ids", ids), ("positions", positions), ("counted", counted)):
        np.save(path / f"{name}.npy", array)
    meta = {"rows": ROWS, "width": WIDTH, "storage": "float32", "dtype": "float32",
            "fields": {"model": MODEL, "layer": layer}}  # fmt: skip
    (path / "meta.json").write_text(json.dumps(meta))
    return path


def _ranking(**weights):
    """Weights that are 0, but for the features named."""
    terms = {n: {"mean": 0.0, "sd": 1.0, "weight": weights.get(n, 0.0)} for n in FEATURES}
    return {"features": terms, "poles": {"positive": 0.0, "negative": 0.0}}


def _project(tmp_path, monkeypatch, share=1.0, layers=(4,), ranking=None):
    """A repository with the share and the weights, and a cache with ``layers``."""
    for layer in layers:
        _entry(tmp_path / "scans", layer)
    monkeypatch.setenv(ENV, str(tmp_path / "scans"))
    path = tmp_path / "pyproject.toml"
    path.write_text(f"[tool.openinterpretability]\nsteered_draws = {share}\n")
    (tmp_path / RANKING).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / RANKING).write_text(json.dumps(ranking or _ranking(log_max_activation=1.0)))
    return path


@pytest.mark.parametrize("chunk", [7, 16384])
def test_the_features_match_an_audits_scan(monkeypatch, chunk):
    monkeypatch.setattr(planner_steered, "_ROWS_PER_CHUNK", chunk)
    acts, ids, positions, counted = _scan()
    found = pole_features(acts, ids, positions, counted, 0.25)
    later = counted & (positions > 0)
    for pole in ("positive", "negative"):
        for n in range(WIDTH - 1):
            strength = pole_strength(torch.tensor(acts[:, n]), pole)
            confounds = ConfoundAccumulator()
            confounds.update(
                torch.tensor(ids[counted]), torch.tensor(positions[counted]), strength[counted]
            )
            profile = confounds.finalize(None)
            histogram = activation_histogram(strength[later].tolist())
            top = float(strength[later].max())
            assert found[pole]["token_r2"][n] == pytest.approx(profile.token_r2, abs=1e-5)
            assert found[pole]["position_r2"][n] == pytest.approx(profile.position_r2, abs=1e-5)
            assert found[pole]["active_share"][n] == pytest.approx(
                histogram.share_at_least(0.25 * top)
            )
            assert found[pole]["floor_share"][n] == pytest.approx(
                histogram.counts[0] / sum(histogram.counts)
            )
            assert found[pole]["log_max_activation"][n] == pytest.approx(math.log(top))
        assert found[pole]["log_max_activation"][WIDTH - 1] is None
        assert found[pole]["token_r2"][WIDTH - 1] == 0.0


def test_only_the_given_rows_set_the_shares():
    acts = np.array([[99.0], [0.0], [0.0], [4.0]])
    found = histogram_shares(acts, np.array([1, 2, 3]), 1.0, 0.25)
    assert found["max_activation"].tolist() == [4.0]
    assert found["active_share"].tolist() == pytest.approx([1 / 3])
    grouped = explained_share(acts, np.array([1, 2, 3]), np.array([0, 0, 1]), 1.0)
    assert grouped.tolist() == pytest.approx([1.0])


def test_a_token_of_the_other_pole_counts_as_0():
    acts = np.array([[4.0], [-5.0], [-1.0], [0.0]])
    found = histogram_shares(acts, np.arange(4), 1.0, 0.25)
    assert (found["max_activation"].tolist(), found["floor_share"].tolist()) == ([4.0], [0.75])
    # The negative strengths are 0, 5, 1, 0. The groups' means are 2.5 and 0.5.
    assert explained_share(acts, np.arange(4), np.array([0, 0, 1, 1]), -1.0).tolist() == (
        pytest.approx([4 / 17])
    )


def test_a_strength_on_a_bins_edge_counts_in_the_bin_above():
    acts = np.arange(31.0)[:, None]  # the edges are the whole numbers
    found = histogram_shares(acts, np.arange(31), 1.0, 0.5)
    assert found["floor_share"].tolist() == pytest.approx([1 / 31])
    assert found["active_share"].tolist() == pytest.approx([16 / 31])  # 15 to 30


def test_no_bin_is_active_when_the_line_is_above_every_lower_edge():
    acts = np.stack([np.arange(31.0), np.full(31, 2.0)], axis=1)  # the second is constant
    found = histogram_shares(acts, np.arange(31), 1.0, 1.0)
    assert found["active_share"].tolist() == [0.0, 1.0]


def test_the_bins_start_at_each_neurons_own_lowest_strength():
    acts = np.array([[30.0, 0.0], [31.0, 0.0], [45.0, 0.0], [60.0, 30.0]])
    found = histogram_shares(acts, np.arange(4), 1.0, 0.25)
    assert found["floor_share"].tolist() == [0.25, 0.75]  # the first bins end at 31 and 1


def test_an_explained_share_stays_between_0_and_1_after_rounding():
    g = np.random.default_rng(0)
    groups = np.arange(60) % 3
    by_group = 100.0 + 1e-3 * g.random((3, 500))  # each group is constant, so each R² is 1
    share = explained_share(by_group[groups], np.arange(60), groups, 1.0)
    assert share.max() == 1.0 and share.min() > 0.9
    flat = np.repeat(100.0 + 1e-3 * g.random((20, 500)), 3, axis=0)  # the means are equal
    share = explained_share(flat, np.arange(60), groups, 1.0)
    assert share.min() == 0.0 and share.max() < 0.1


def test_a_constant_strength_sits_in_the_lowest_bin():
    found = histogram_shares(np.full((4, 1), 2.0), np.arange(4), 1.0, 0.25)
    assert (found["floor_share"].tolist(), found["active_share"].tolist()) == ([1.0], [1.0])


def test_a_pole_that_is_never_above_0_is_dead():
    acts = np.array([[4.0], [5.0], [8.0]])
    found = pole_features(acts, np.arange(3), np.arange(3), np.ones(3), 0.25)
    assert found["negative"]["log_max_activation"] == [None]


def test_a_maximum_below_1_is_not_dead():
    found = pole_features(np.array([[0.0], [0.5]]), np.arange(2), np.arange(2), np.ones(2), 0.25)
    assert found["positive"]["log_max_activation"] == [pytest.approx(math.log(0.5))]


def test_a_score_standardises_each_feature_and_adds_the_poles_term():
    terms = {
        name: {"mean": float(n), "sd": 2.0 + n, "weight": 0.5 - n}
        for n, name in enumerate(FEATURES)
    }
    ranking = {"features": terms, "poles": {"positive": 0.25, "negative": -1.0}}
    values = {name: 3.0 * n + 1.0 for n, name in enumerate(FEATURES)}
    by_hand = 0.5 * 1 / 2 - 0.5 * 3 / 3 - 1.5 * 5 / 4 - 2.5 * 7 / 5 - 3.5 * 9 / 6
    assert pole_score(ranking, "positive", values) == pytest.approx(0.25 + by_hand)
    assert pole_score(ranking, "negative", values) == pytest.approx(-1.0 + by_hand)


def test_dead_and_default_on_poles_are_not_ranked():
    columns = {name: [0.0] * 4 for name in FEATURES}
    columns["log_max_activation"] = [1.0, None, 3.0, 2.0]
    columns["active_share"] = [0.1, 0.1, 0.5, 0.49]
    rows = ranked_rows(2, {"negative": columns}, _ranking(log_max_activation=1.0), 0.5)
    assert [(r["layer"], r["neuron"], r["pole"], r["score"]) for r in rows] == [
        (2, 3, "negative", 2.0),
        (2, 0, "negative", 1.0),
    ]


def test_the_top_tenth_counts_only_free_poles():
    rows = [{"layer": 0, "neuron": n, "pole": "positive"} for n in range(30)]
    slugs = [f"toy--model/L0/N{n}-positive" for n in range(30)]
    assert [r["neuron"] for r in top_rows(MODEL, rows, set())] == [0, 1, 2]
    taken = {slugs[0], planner.claim_key(slugs[1]), *slugs[10:18]}
    assert [r["neuron"] for r in top_rows(MODEL, rows, taken)] == [2, 3]  # 20 are free
    assert len(top_rows(MODEL, rows[:1], set())) == 1
    assert top_rows(MODEL, rows[:1], {slugs[0]}) == []


def test_the_features_are_computed_once_then_read_from_the_entry(tmp_path):
    path = _entry(tmp_path, 0)
    entry = LayerCache(tmp_path).entries()[0]
    first = entry_features(entry, 0.25)
    assert first == pole_features(*_scan(), 0.25)
    stored = json.loads((path / FEATURES_FILE).read_text())
    assert stored == {"threshold": 0.25, "features": first}
    (path / FEATURES_FILE).write_text(json.dumps({"threshold": 0.25, "features": "stored"}))
    assert entry_features(entry, 0.25) == "stored"  # read back, not computed again
    assert entry_features(entry, 0.5) != first  # another line
    (path / FEATURES_FILE).write_text("not json")
    assert entry_features(entry, 0.25) == first
    assert not list(path.glob(f".{FEATURES_FILE}.*"))


def test_the_default_share_is_half(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.openinterpretability]\n")
    assert steered_draws(tmp_path / "pyproject.toml") == 0.5


def test_a_steered_draw_takes_the_top_tenth_and_records_steered(tmp_path, monkeypatch):
    pyproject = _project(tmp_path, monkeypatch, layers=(4, 7))
    features = pole_features(*_scan(), 0.25)
    rows = ranked_rows(4, features, _ranking(log_max_activation=1.0), 0.5)
    best = {(r["neuron"], r["pole"]) for r in top_rows(MODEL, rows, set())}
    seen = set()
    for seed in range(40):
        c = steered_draw(random.Random(seed), MODEL, pyproject, set(), 64)
        assert c.kind == "explore" and c.model == MODEL and c.weight == 0.0
        command = c.commands[0]
        assert command.endswith("--selection steered --window-tokens 64")
        assert c.audit == planner._audit_options(c.commands)
        neuron, pole = c.slug.rsplit("/N", 1)[1].split("-")
        assert f"--layer {c.layer} --neuron {neuron} --pole {pole} " in command
        assert (int(neuron), pole) in best
        assert c.rationale == (
            f"new pole from the top {len(best)} free poles of cached layer {c.layer}, as the "
            "verify predictor ranks them; selection steered, so it doesn't count towards "
            "registry statistics"
        )
        assert c.skills == planner.SKILLS["explore"]
        seen.add((c.layer, int(neuron), pole))
    assert seen == {(layer, *unit) for layer in (4, 7) for unit in best}
    unwindowed = steered_draw(random.Random(0), MODEL, pyproject, set(), None)
    assert unwindowed.commands[0].endswith("--selection steered")


class _Fixed(random.Random):
    """A generator whose ``random()`` always gives ``value``."""

    def __init__(self, value):
        super().__init__(0)
        self.value = value

    def random(self):
        return self.value


def test_a_draw_is_uniform_outside_the_share_or_with_nothing_to_rank(tmp_path, monkeypatch):
    pyproject = _project(tmp_path, monkeypatch, share=0.5)
    assert steered_draw(_Fixed(0.5), MODEL, pyproject, set(), None) is None
    assert steered_draw(_Fixed(0.49), MODEL, pyproject, set(), None) is not None
    assert steered_draw(_Fixed(0.0), "other/model", pyproject, set(), None) is None
    every = {f"toy--model/L4/N{n}-{p}" for n in range(WIDTH) for p in ("positive", "negative")}
    assert steered_draw(_Fixed(0.0), MODEL, pyproject, every, None) is None
    monkeypatch.setenv(ENV, "off")
    assert steered_draw(_Fixed(0.0), MODEL, pyproject, set(), None) is None
    monkeypatch.setenv(ENV, str(tmp_path / "scans"))
    (tmp_path / RANKING).unlink()
    assert steered_draw(_Fixed(0.0), MODEL, pyproject, set(), None) is None


def test_the_explore_draw_steers_after_the_other_shares(tmp_path, monkeypatch):
    pyproject = _project(tmp_path, monkeypatch)
    steered = pyproject.read_text()
    none = "head_share = 0\neffect_share = 0\nlow_share_draws = 0\n"
    pyproject.write_text(steered + none)
    drawn = planner._explore(random.Random(0), [MODEL], {MODEL: 1.0}, pyproject, MODEL)
    assert drawn.commands[0].endswith("--selection steered")
    windows = f'[tool.openinterpretability.window_tokens]\n"{MODEL}" = 64\n'
    pyproject.write_text(steered + none + windows)
    drawn = planner._explore(random.Random(0), [MODEL], {MODEL: 1.0}, pyproject, MODEL)
    assert drawn.commands[0].endswith("--selection steered --window-tokens 64")
    pyproject.write_text(steered + none.replace("low_share_draws = 0", "low_share_draws = 1"))
    drawn = planner._explore(random.Random(0), [MODEL], {MODEL: 1.0}, pyproject, MODEL)
    assert "--selection attribution" in drawn.commands[0]


def test_the_committed_weights_cover_every_feature_and_pole():
    from pathlib import Path

    ranking = json.loads((Path(__file__).parents[1] / RANKING).read_text())
    assert set(ranking["features"]) == set(FEATURES)
    assert set(ranking["poles"]) == {"positive", "negative"}
    assert all(term["sd"] > 0 for term in ranking["features"].values())
