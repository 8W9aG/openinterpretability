"""``scripts/repeat_calibration.py``: the cosines that set the repeat check's threshold (#8912)."""

import importlib.util
from pathlib import Path

import torch
from click.testing import CliRunner

from tests.test_revision import _attempt, _wiki

_SPEC = importlib.util.spec_from_file_location(
    "repeat_calibration", Path(__file__).parents[1] / "scripts" / "repeat_calibration.py"
)
rc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rc)


def _units():
    # Unit u: A (REJECTED), A again (a second review), B (NEEDS_REVISION), C (VERIFIED).
    return {
        "u": [("1", "REJECTED", "A"), ("2", "REJECTED", "A"), ("3", "NEEDS_REVISION", "B"),
              ("4", "VERIFIED", "C")],
        "v": [("1", "VERIFIED", "D")],
    }  # fmt: skip


def test_a_word_for_word_repeat_is_left_out_and_counted():
    vectors = torch.eye(4)[[0, 0, 1, 2, 3]]
    vectors[3] = torch.nn.functional.normalize(torch.tensor([0.6, 0.0, 0.8, 0.0]), dim=0)
    index = {("u", "1"): 0, ("u", "2"): 1, ("u", "3"): 2, ("u", "4"): 3, ("v", "1"): 4}
    rows, copies = rc.later_attempts(_units(), vectors, index)
    assert copies == 1
    assert [r[:3] for r in rows] == [("u", "3", "NEEDS_REVISION"), ("u", "4", "VERIFIED")]
    assert [round(r[3], 3) for r in rows] == [0.0, 0.6]
    band = rc.verdicts_by_band(rows)
    assert band.startswith("[0.00, 0.80): NEEDS_REVISION 1, VERIFIED 1;")
    assert band.endswith("[0.95, 1.00): none")


def test_the_script_reads_the_records_and_prints_the_n594_cosines(record, tmp_path, monkeypatch):
    unit = record.submission.identifier.slug
    _wiki(tmp_path, [_attempt(record, "Idea A.", 1), _attempt(record, "Idea B.", 2, "VERIFIED")])
    folder = tmp_path / "experiments" / unit
    (folder / "notes.json").write_text("{}")  # not a record
    unreviewed = record.model_copy(update={"verdict": None})
    (folder / "20990101T000000Z.json").write_text(unreviewed.model_dump_json())
    other = record.submission.identifier.model_copy(update={"layer": 9})
    sub = record.submission.model_copy(update={"identifier": other})
    _wiki(tmp_path, [_attempt(record.model_copy(update={"submission": sub}), "Idea C.", 3)])
    n594 = tmp_path / "experiments" / rc.N594
    n594.mkdir(parents=True)
    pair = rc.NEAR_COPIES[0]
    for ident in pair:  # one submission, reviewed twice
        (n594 / f"{ident}.json").write_text(_attempt(record, "Idea N.", 0).model_dump_json())
    monkeypatch.setattr(rc, "PAIRS", 10)
    table = {"Idea A.": [1.0, 0.0], "Idea B.": [0.6, 0.8], "Idea C.": [0.0, 1.0],
             "Idea N.": [0.8, 0.6]}  # fmt: skip
    monkeypatch.setattr(rc, "embed", lambda name, texts: torch.tensor([table[t] for t in texts]))
    result = CliRunner().invoke(rc.main, ["--wiki-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("5 attempts on 3 units\n")
    assert "other units (10 pairs)" in result.output
    assert "1 attempts repeat an earlier explanation word for word" in result.output
    assert "later attempts (1)" in result.output
    assert "[0.00, 0.80): VERIFIED 1;" in result.output
    assert f"at {rc.REPEAT_THRESHOLD:.3f}: 0.00% of later attempts" in result.output
    assert f"N594 {pair[0]} / {pair[1]}: 1.000" in result.output
