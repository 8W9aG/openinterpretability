"""Explore draws weighted towards a low active share (#8948)."""

import json
import random

import numpy as np
import pytest

from openinterpretability.harness.layer_cache import ENV, LayerCache
from openinterpretability.planning.planner import _audit_options
from openinterpretability.planning.planner_shares import (
    SHARES_FILE,
    entry_shares,
    layer_entries,
    layer_rows,
    low_share_draws,
    pole_shares,
    share_draw,
    share_weight,
    weighted_row,
)

MODEL = "toy/model"
# Neuron 0 fires once high (positive share 1/4) and is never below 0, so its negative
# pole is dead. Neuron 1 is negative on every counted row. Neuron 2 is 0 everywhere, so
# both its poles are dead. Row 4 is not counted.
ACTS = np.array(
    [[4.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.5, -1.0, 0.0], [0.0, -1.0, 0.0], [99.0, 9.0, 0.0]],
    dtype=np.float32,
)
COUNTED = np.array([True, True, True, True, False])


def _entry(root, layer, rows=None, model=MODEL, key="a" * 20, dtype="float32"):
    """A cached entry of ``ACTS`` (or its first ``rows`` rows) under ``root``."""
    acts = ACTS if rows is None else ACTS[:rows]
    path = root / model.replace("/", "--") / f"L{layer}" / key
    path.mkdir(parents=True)
    acts.tofile(path / "acts.bin")
    np.save(path / "counted.npy", COUNTED[: len(acts)])
    meta = {"rows": len(acts), "width": 3, "storage": "float32", "dtype": dtype,
            "fields": {"model": model, "layer": layer}}  # fmt: skip
    (path / "meta.json").write_text(json.dumps(meta))
    return path


def _pyproject(tmp_path, share):
    path = tmp_path / "pyproject.toml"
    path.write_text(f"[tool.openinterpretability]\nlow_share_draws = {share}\n")
    return path


def test_pole_shares_count_only_counted_rows_and_mark_dead_poles():
    shares = pole_shares(ACTS, COUNTED, 0.25)
    assert shares["positive"] == [0.25, None, None]
    assert shares["negative"] == [None, 1.0, None]


def test_a_token_exactly_on_the_line_is_active():
    on_line = np.array([[4.0, -4.0], [1.0, -1.0]])
    assert pole_shares(on_line, np.array([True, True]), 0.25) == {
        "positive": [1.0, None],
        "negative": [None, 1.0],
    }


def test_the_weight_falls_with_the_share_and_stops_at_the_floor():
    assert share_weight(0.0001) == share_weight(0.01) == pytest.approx(10.0)
    assert share_weight(0.1) == pytest.approx(10 / 10**0.5)
    assert share_weight(1.0) == 1.0


def test_dead_poles_get_the_median_live_weight():
    rows = layer_rows(3, {"positive": [0.01, None], "negative": [1.0, 0.25]})
    weights = {(r["neuron"], r["pole"]): r["weight"] for r in rows}
    assert weights[(1, "positive")] == pytest.approx(2.0)  # median of 10, 1 and 2
    assert {r["layer"] for r in rows} == {3}


def test_a_layer_with_no_live_pole_weights_its_dead_poles_equally():
    rows = layer_rows(0, {"positive": [None], "negative": [None]})
    assert [r["weight"] for r in rows] == [1.0, 1.0]


def test_studied_and_claimed_poles_are_never_drawn():
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.planning.planner_effects import unit_slug

    rows = layer_rows(0, {"positive": [0.5, 0.5], "negative": [0.5, 0.5]})
    slugs = [unit_slug(MODEL, r) for r in rows]
    taken = {slugs[0], claim_key(slugs[1]), claim_key(slugs[2]), slugs[3]}
    assert weighted_row(random.Random(0), MODEL, rows, taken) is None
    free = weighted_row(random.Random(0), MODEL, rows, taken - {slugs[3]})
    assert unit_slug(MODEL, free) == slugs[3]


def test_each_layer_takes_its_largest_entry_of_the_model(tmp_path):
    _entry(tmp_path, 0, rows=2, key="a" * 20)
    big = _entry(tmp_path, 0, key="b" * 20)
    _entry(tmp_path, 1, model="other/model")
    found = layer_entries(LayerCache(tmp_path), MODEL)
    assert list(found) == [0] and found[0].path == big


def test_a_newer_smaller_entry_does_not_replace_a_larger_one(tmp_path):
    import os

    big = _entry(tmp_path, 0, key="a" * 20)
    small = _entry(tmp_path, 0, rows=2, key="b" * 20)
    os.utime(big / "meta.json", (1, 1))
    os.utime(small / "meta.json", (2, 2))
    assert layer_entries(LayerCache(tmp_path), MODEL)[0].path == big


def test_a_tie_goes_to_the_newest_entry(tmp_path):
    import os

    old, new = _entry(tmp_path, 0, key="a" * 20), _entry(tmp_path, 0, key="b" * 20)
    os.utime(old / "meta.json", (1, 1))
    assert layer_entries(LayerCache(tmp_path), MODEL)[0].path == new


def test_shares_are_computed_once_then_read_from_the_entry(tmp_path):
    path = _entry(tmp_path, 0)
    entry = LayerCache(tmp_path).entries()[0]
    assert entry_shares(entry, 0.25)["negative"] == [None, 1.0, None]
    stored = json.loads((path / SHARES_FILE).read_text())
    assert stored["threshold"] == 0.25
    (path / SHARES_FILE).write_text(json.dumps({"threshold": 0.25, "shares": {"positive": [7]}}))
    assert entry_shares(entry, 0.25) == {"positive": [7]}  # read back, not recomputed
    assert entry_shares(entry, 0.5)["positive"] == [0.25, None, None]  # another line
    (path / SHARES_FILE).write_text("not json")
    assert entry_shares(entry, 0.25)["positive"] == [0.25, None, None]
    assert not list(path.glob(f".{SHARES_FILE}.*"))


def test_the_configured_share_and_its_default(tmp_path):
    assert low_share_draws(_pyproject(tmp_path, 0.5)) == 0.5
    (tmp_path / "pyproject.toml").write_text("[tool.openinterpretability]\n")
    assert low_share_draws(tmp_path / "pyproject.toml") == 0.25


def test_a_draw_outside_the_share_or_with_no_cache_is_uniform(tmp_path, monkeypatch):
    root = tmp_path / "scans"
    _entry(root, 0)
    monkeypatch.setenv(ENV, str(root))
    assert share_draw(random.Random(0), MODEL, _pyproject(tmp_path, 0.0), set(), None) is None
    pyproject = _pyproject(tmp_path, 1.0)
    assert share_draw(random.Random(0), "other/model", pyproject, set(), None) is None
    monkeypatch.setenv(ENV, "off")
    assert share_draw(random.Random(0), MODEL, pyproject, set(), None) is None


def test_a_weighted_draw_names_its_pole_and_records_attribution(tmp_path, monkeypatch):
    root = tmp_path / "scans"
    _entry(root, 4)
    monkeypatch.setenv(ENV, str(root))
    pyproject = _pyproject(tmp_path, 1.0)
    seen = {}
    for seed in range(60):
        choice = share_draw(random.Random(seed), MODEL, pyproject, set(), 64)
        seen[choice.slug] = choice
        assert choice.kind == "explore" and choice.layer == 4 and choice.weight == 0.0
        assert choice.model == MODEL and choice.audit == _audit_options(choice.commands)
        assert "--selection attribution" in choice.commands[0]
        assert choice.commands[0].endswith("--window-tokens 64")
        assert "6 poles in 1 cached layers" in choice.rationale
        assert choice.rationale.endswith("so it doesn't count towards registry statistics")
    assert len(seen) == 6  # a weight, not a filter
    dead = next(c for s, c in seen.items() if s.endswith("N2-positive"))
    assert "(dead in the cached scan" in dead.rationale
    assert "--neuron 2 --pole positive" in dead.commands[0]
    live = next(c for s, c in seen.items() if s.endswith("N0-positive"))
    assert "(25.00% in the cached scan, weight 2.00" in live.rationale
    assert (
        share_draw(random.Random(0), MODEL, pyproject, set(), None)
        .commands[0]
        .endswith("--selection attribution")
    )


def test_a_bfloat16_entry_reads_its_bits_as_activations(tmp_path):
    import torch

    acts = torch.tensor(ACTS, dtype=torch.bfloat16).view(torch.int16).numpy()
    path = _entry(tmp_path, 0, dtype="bfloat16")
    acts.tofile(path / "acts.bin")
    meta = json.loads((path / "meta.json").read_text())
    (path / "meta.json").write_text(json.dumps(meta | {"storage": "int16"}))
    entry = LayerCache(tmp_path).entries()[0]
    assert entry_shares(entry, 0.25)["negative"] == [None, 1.0, None]


class _Fixed(random.Random):
    """A generator whose ``random()`` always gives ``value``."""

    def __init__(self, value):
        super().__init__(0)
        self.value = value

    def random(self):
        return self.value


def test_a_draw_at_the_share_itself_is_uniform(tmp_path, monkeypatch):
    root = tmp_path / "scans"
    _entry(root, 0)
    monkeypatch.setenv(ENV, str(root))
    pyproject = _pyproject(tmp_path, 0.5)
    assert share_draw(_Fixed(0.5), MODEL, pyproject, set(), None) is None
    assert share_draw(_Fixed(0.49), MODEL, pyproject, set(), None) is not None
