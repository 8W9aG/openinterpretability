"""``scripts/judge_order.py``: the window-order test of the detection judge (#7084)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_DIR))
_SPEC = importlib.util.spec_from_file_location("judge_order", _DIR / "judge_order.py")
jo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(jo)


def test_each_order_is_a_permutation_and_the_shuffles_are_seeded_by_unit():
    for order in jo.ORDERS:
        assert sorted(jo.permutation(order, 20, "u")) == list(range(20))
    assert jo.permutation("stored", 4, "u") == [0, 1, 2, 3]
    assert jo.permutation("repeat", 4, "u") == [0, 1, 2, 3]
    assert jo.permutation("reversed", 4, "u") == [3, 2, 1, 0]
    one = jo.permutation("shuffle-1", 20, "u")
    assert one == jo.permutation("shuffle-1", 20, "u")
    assert one != jo.permutation("shuffle-2", 20, "u")
    assert one != jo.permutation("shuffle-1", 20, "v")
    assert one != list(range(20))


def test_an_unknown_order_is_refused():
    with pytest.raises(ValueError, match="unknown order"):
        jo.permutation("sideways", 3, "u")


def test_unshuffle_maps_places_back_to_stored_windows():
    perm = jo.permutation("shuffle-1", 10, "u")
    places = [p + 1 for p, i in enumerate(perm) if i in (2, 7)]
    out = jo.unshuffle(places, perm)
    assert [i for i, a in enumerate(out) if a] == [2, 7]
    assert jo.unshuffle([1, 3], [0, 1, 2]) == [True, False, True]


def test_balanced_accuracy_and_flip_share():
    assert jo.balanced([True, True, False, False], [True, True, False, False]) == 1.0
    assert jo.balanced([True] * 4, [True, True, False, False]) == 0.5
    assert jo.flip_share([True, False, True, False], [True, True, True, True]) == 0.5
    assert jo.flip_share([False], [False]) == 0.0


def _rows(slug: str, answers: dict[str, list[bool]], labels: list[bool]) -> list[dict]:
    out = []
    for order in jo.ORDERS:
        perm = jo.permutation(order, len(labels), slug)
        answer = answers.get(order, answers["stored"])
        out.append({"slug": slug, "status": "VERIFIED", "order": order, "permutation": perm,
                    "labels": labels, "answers": answer})  # fmt: skip
    return out


LABELS = [True] * 5 + [False] * 5
RIGHT = list(LABELS)


def test_a_unit_that_answers_the_same_in_every_order_has_no_effect():
    u = jo.unit_stats(_rows("u", {"stored": RIGHT}, LABELS))
    assert u["ba"] == {o: 1.0 for o in jo.ORDERS}
    assert u["range"] == u["order_sd"] == u["order_gap"] == u["repeat_gap"] == 0.0
    assert u["order_flips"] == u["repeat_flips"] == u["pairs_at_margin"] == 0.0
    assert u["marked"] == 0.5 and u["windows"] == 10 and u["status"] == "VERIFIED"
    assert u["residual_by_fifth"] == [0.0] * jo.FIFTHS


def test_one_flipped_window_in_one_order_moves_that_order_only():
    wrong = list(RIGHT)
    wrong[0] = False  # one active window missed: BA falls by 0.1
    u = jo.unit_stats(_rows("u", {"stored": RIGHT, "reversed": wrong}, LABELS))
    assert u["ba"]["reversed"] == pytest.approx(0.9)
    assert u["range"] == pytest.approx(0.1)
    assert u["repeat_gap"] == 0.0 and u["repeat_flips"] == 0.0
    assert u["order_gap"] == pytest.approx(0.3 / 6)  # 3 of the 6 pairs include reversed
    assert u["pairs_at_margin"] == pytest.approx(0.5)
    assert u["order_flips"] == pytest.approx(0.1 / 2)
    # Window 0 stands last in the reversed order, where it was missed: the last fifth falls.
    assert u["residual_by_fifth"][-1] < 0 < u["residual_by_fifth"][0]


def test_interval_brackets_the_mean():
    units = [{"x": float(i)} for i in range(10)]
    out = jo.interval(units, lambda u: u["x"])
    assert out["mean"] == 4.5
    assert out["low"] < 4.5 < out["high"]
    assert out == jo.interval(units, lambda u: u["x"])


def test_summarise_reports_each_measure_and_the_margin():
    wrong = list(RIGHT)
    wrong[0] = False
    rows = _rows("a", {"stored": RIGHT}, LABELS) + _rows(
        "b", {"stored": RIGHT, "shuffle-2": wrong}, LABELS
    )
    out = jo.summarise(rows)
    assert out["margin"] == jo.SCORE_MARGIN and out["units"] == 2
    s = out["summary"]
    assert s["range_at_margin"]["mean"] == 0.5
    assert s["repeat_at_margin"]["mean"] == 0.0
    assert len(s["residual_by_fifth"]) == jo.FIFTHS
    assert set(s["ba_by_order"]) == set(jo.ORDERS)
    assert [u["slug"] for u in out["per_unit"]] == ["a", "b"]


def _scores(labels: list[bool]):
    windows = [
        SimpleNamespace(text=f"t{i}", tokens=[f"t{i}"], label=y) for i, y in enumerate(labels)
    ]
    return SimpleNamespace(detection_windows=windows, explanation="fires on t")


@pytest.fixture
def paths(tmp_path, monkeypatch):
    for name in ("PILOT", "SAMPLE", "ROWS", "REPORT"):
        monkeypatch.setattr(jo, name, tmp_path / f"{name.lower()}.jsonl")
    monkeypatch.setattr(jo, "WORK", tmp_path / "work")
    return tmp_path


def test_sample_skips_records_without_scores_or_without_both_labels(paths, monkeypatch):
    pilot = [{"record": f"r{i}", "slug": f"m/L1/N{i}-positive", "model": "m",
              "status": "VERIFIED" if i % 2 else "REJECTED"} for i in range(30)]  # fmt: skip
    jo.PILOT.write_text("".join(json.dumps(r) + "\n" for r in pilot))
    store = {f"r{i}": _scores(LABELS) for i in range(30)}
    store["r1"], store["r2"] = None, _scores([True] * 10)

    monkeypatch.setattr(jo, "stored_scores", lambda record: (store[record], "neuron"))
    result = CliRunner().invoke(jo.cli, ["sample"])
    assert result.exit_code == 0, result.output
    out = [json.loads(line) for line in jo.SAMPLE.read_text().splitlines()]
    assert len(out) == 2 * jo.PER_ARM
    assert sum(r["status"] == "VERIFIED" for r in out) == jo.PER_ARM
    assert not {"r1", "r2"} & {r["record"] for r in out}


def test_emit_collect_and_report_round_trip(paths, monkeypatch):
    slug = "m/L1/N3-positive"
    jo.SAMPLE.write_text(json.dumps({"record": "r", "slug": slug, "status": "VERIFIED"}) + "\n")
    monkeypatch.setattr(jo, "stored_scores", lambda record: (_scores(LABELS), "neuron"))
    runner = CliRunner()
    assert runner.invoke(jo.cli, ["emit"]).exit_code == 0
    for order in jo.ORDERS:
        folder = jo.WORK / "m--L1--N3-positive" / order
        prompt = (folder / "score.detection.prompt.md").read_text()
        perm = jo.permutation(order, 10, slug)
        assert prompt.index(f"t{perm[0]}") < prompt.index(f"t{perm[-1]}")
        places = [p + 1 for p, i in enumerate(perm) if LABELS[i]]  # a perfect judge
        (folder / "score.detection.json").write_text(json.dumps({"active": places}))
    result = runner.invoke(jo.cli, ["collect", "--judge", "haiku"])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in jo.ROWS.read_text().splitlines()]
    assert len(rows) == len(jo.ORDERS)
    assert all(r["answers"] == LABELS and r["judge"] == "external/haiku" for r in rows)
    assert runner.invoke(jo.cli, ["report"]).exit_code == 0
    report = json.loads(jo.REPORT.read_text())
    assert report["per_unit"][0]["ba"]["shuffle-1"] == 1.0
