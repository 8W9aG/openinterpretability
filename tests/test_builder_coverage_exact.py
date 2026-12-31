"""Registry coverage rows and model summaries, at their edges (#6491)."""

import json

from openinterpretability.builder.registry.coverage import coverage_view, load_rows, model_summary


def _row(**fields):
    row = {"model": "m", "date": "2026-01-01", "layer": 0, "width": 3, "verified_poles": 1}
    return row | {"loss_clean": 1.0, "loss_ablated": 3.0} | fields


def test_the_newest_run_wins_when_it_comes_first_in_the_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [_row(date="2026-02-01", layer=1), _row(date="2026-01-01", layer=0)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert load_rows(path) == {"m": [rows[0]]}


def test_the_summary_has_each_field_and_reads_no_random_share_as_zero():
    rows = [_row(loss_kept_verified=2.0), _row(layer=1, recovered_random=0.5)]
    assert model_summary(rows) == {
        "rise": 4.0,
        "model": "m",
        "date": "2026-01-01",
        "layers": 2,
        "verified_poles": 2,
        "poles": 12,
        "recovered": 0.25,
        "recovered_random": 0.25,
    }


def test_no_rise_or_a_fall_in_loss_gives_no_shares():
    for ablated in (1.0, 0.5):
        summary = model_summary([_row(loss_ablated=ablated, recovered_random=0.5)])
        assert (summary["recovered"], summary["recovered_random"]) == (None, None)


def test_the_view_names_the_corpus_and_version_and_keeps_each_layer():
    row = _row(layer=4, corpus="c.jsonl", openinterpretability="0.6.2")
    view = coverage_view({"m": [row]})["m"]
    assert (view["corpus"], view["version"]) == ("c.jsonl", "0.6.2")
    assert view["layers"] == [row | model_summary([row])]
    assert view["layers"][0]["layer"] == 4
