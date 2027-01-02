"""``scripts/development_tail.py``: per-pole tail loss and active share (#16473)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import development_tail as tail  # noqa: E402


def test_token_positions_follow_skip_first():
    assert list(tail.token_indices(4, False)) == [0, 1, 2]
    assert list(tail.token_indices(4, True)) == [1, 2]
    assert list(tail.token_indices(1, True)) == []


def test_pole_strength_is_non_negative_for_each_pole():
    raw = np.array([-2.0, 0.0, 3.0])
    assert tail.pole_strength_np(raw, "positive").tolist() == [0.0, 0.0, 3.0]
    assert tail.pole_strength_np(raw, "negative").tolist() == [2.0, 0.0, 0.0]


def test_masks_take_the_top_share_and_the_line():
    acts = np.array([0.1, 3.0, 0.2, 0.0, 0.0])
    top, active, line = tail.masks_of(acts, frac=0.4, line=0.25)
    assert top.tolist() == [False, True, True, False, False]
    assert active.tolist() == [False, True, False, False, False]
    assert line == 0.75


def test_masks_of_a_zero_pole_have_no_active_token():
    top, active, line = tail.masks_of(np.zeros(4))
    assert top.tolist() == [True, False, False, False]
    assert not active.any()
    assert line == 0.0


def test_masks_of_an_empty_pole():
    top, active, line = tail.masks_of(np.array([]))
    assert top.size == 0 and active.size == 0 and line == 0.0


def test_mean_over_empty_is_none():
    assert tail.mean_over(np.array([1.0]), np.array([False])) is None
    assert tail.mean_over(np.array([1.0, 2.0]), np.array([True, True])) == 1.5


def test_tail_row_uses_final_and_own_masks():
    row = tail.tail_row(
        "m/L0/N0-positive",
        10,
        np.array([0.1, 1.0, 0.0]),
        np.array([0.1, 0.0, 1.0]),
        np.array([1.0, 2.0, 3.0]),
        "m",
        frac=0.34,
        line=0.25,
    )
    assert row["tail_loss_final_top"] == 3.0  # the k=1 final top token is index 2
    assert row["active_share"] == pytest.approx(1 / 3, abs=1e-5)
    assert row["tokens"] == 3


def test_tail_row_rejects_different_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        tail.tail_row("s", 0, np.array([1.0]), np.array([1.0, 2.0]), np.array([1.0]), "m")


def test_parse_pole_reads_layer_neuron_and_sign():
    assert tail.parse_pole("EleutherAI--pythia-70m/L5/N655-positive") == (
        "EleutherAI--pythia-70m",
        5,
        655,
        "positive",
    )


def test_newest_record_respects_the_selection_date(tmp_path):
    folder = tmp_path / "experiments" / "m" / "L1" / "N2-positive"
    folder.mkdir(parents=True)
    for name in ("20260101T000000Z.json", "20260201T000000Z.json"):
        (folder / name).write_text(json.dumps({"submission": {}}))
    assert tail.newest_record(tmp_path, "m", 1, 2, "positive", "2026-01-15").name == (
        "20260101T000000Z.json"
    )
    assert tail.newest_record(tmp_path, "m", 1, 2, "positive", "2026-03-01").name == (
        "20260201T000000Z.json"
    )
    assert tail.newest_record(tmp_path, "m", 1, 9, "positive", "") is None


def test_selection_poles_keeps_order_and_date(tmp_path):
    path = tmp_path / "results.jsonl"
    rows = [
        {"table": "pole", "slug": "a/L0/N1-positive"},
        {"table": "selection", "date": "2026-11-19"},
        {"table": "pole", "slug": "a/L0/N1-positive"},
        {"table": "pole", "slug": "a/L0/N2-positive"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    slugs, date = tail.selection_poles(path)
    assert slugs == ["a/L0/N1-positive", "a/L0/N2-positive"] and date == "2026-11-19"


def test_pole_specs_reads_first_token_floor(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"table": "pole", "slug": "m/L1/N2-positive"}) + "\n")
    folder = tmp_path / "wiki" / "experiments" / "m" / "L1" / "N2-positive"
    folder.mkdir(parents=True)
    (folder / "20260101T000000Z.json").write_text(
        json.dumps({"submission": {"first_token_floor": True}})
    )
    specs = tail.pole_specs(path, tmp_path / "wiki")
    assert specs == [
        {"slug": "m/L1/N2-positive", "layer": 1, "neuron": 2, "pole": "positive",
         "first_token_floor": True}
    ]  # fmt: skip


def test_parse_revisions_orders_and_rejects_bad_inputs():
    import click

    assert tail.parse_revisions(("0=b", "2=a"), ()) == [(0, "b"), (2, "a")]
    assert tail.parse_revisions((), (2, 0)) == [(0, "step0"), (2, "step2")]
    with pytest.raises(click.UsageError, match="Pass either --step or --revision"):
        tail.parse_revisions(("0=a",), (0,))
    with pytest.raises(click.BadParameter, match="Expected STEP=REVISION"):
        tail.parse_revisions(("0",), ())
    with pytest.raises(click.BadParameter, match="Bad revision entry"):
        tail.parse_revisions(("0=a", "0=b"), ())
