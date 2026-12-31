"""``scripts/redraw_history.py``: one unit's attempts through the repeat check and the planner."""

import importlib.util
from pathlib import Path

import torch
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import experiment_id
from tests.test_revision import _attempt, _wiki

_SPEC = importlib.util.spec_from_file_location(
    "redraw_history", Path(__file__).parents[1] / "scripts" / "redraw_history.py"
)
rh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rh)


def _with(record, **update):
    return record.model_copy(update={"submission": record.submission.model_copy(update=update)})


def test_each_attempt_gets_the_repeat_checks_result(record):
    sister = f"{record.submission.identifier.slug}/20260101T000000Z"
    first = _attempt(record, "A", 1)
    needs = _attempt(record, "B", 2, "NEEDS_REVISION")
    attempts = [
        first,  # no earlier REJECTED attempt
        _attempt(record, "C", 3),  # far from A
        _attempt(record, "D", 4),  # close to A: refused
        _attempt(record, "A", 5),  # A again, word for word: a second review
        needs,
        _with(_attempt(record, "E", 6), supersedes=experiment_id(needs)),  # revises B
        _with(_attempt(record, "F", 7), sister_of=sister),
        _with(_attempt(record, "G", 8), supersedes=experiment_id(first)),  # revises A
    ]
    pairs = [(Path(f"{experiment_id(r)}.json"), r) for r in attempts]
    axis = torch.eye(3)
    near = torch.nn.functional.normalize(torch.tensor([0.95, 0.31, 0.0]), dim=0)
    vectors = torch.stack([axis[0], axis[1], near, axis[0], axis[2], axis[0], axis[0], axis[2]])
    checks = rh.repeat_checks(pairs, vectors)
    assert checks[:2] == ["-", "0.000"]
    assert checks[2].endswith(" REFUSED") and float(checks[2].split()[0]) >= rh.REPEAT_THRESHOLD
    assert checks[3:] == ["review", "0.000", "exempt", "exempt", "0.000"]


def test_the_script_prints_the_offers_and_the_exhaustion(record, tmp_path, monkeypatch):
    attempts = [_attempt(record, f"Idea {i}.", i) for i in range(3)]
    _wiki(tmp_path, attempts)
    folder = tmp_path / "experiments" / record.submission.identifier.slug
    (folder / "notes.json").write_text("{}")  # not a record
    unreviewed = record.model_copy(update={"verdict": None})
    (folder / "20990101T000000Z.json").write_text(unreviewed.model_dump_json())
    table = {"Idea 0.": [1.0, 0.0], "Idea 1.": [0.0, 1.0], "Idea 2.": [0.6, 0.8]}
    monkeypatch.setattr(rh, "embed", lambda name, texts: torch.tensor([table[t] for t in texts]))
    args = ["--wiki-dir", str(tmp_path), "--slug", record.submission.identifier.slug]
    result = CliRunner().invoke(rh.main, args)
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("3 attempts on ")
    assert "repeat -" in lines[1] and "new_hypothesis" in lines[1] and "exhausted" not in lines[1]
    assert "repeat 0.000" in lines[2] and "new_hypothesis" in lines[2]
    assert "repeat 0.800" in lines[3]
    assert "new_hypothesis" not in lines[3] and lines[3].endswith("were not VERIFIED (#8947)")


def test_a_unit_with_no_reviewed_record_is_an_error(tmp_path):
    result = CliRunner().invoke(rh.main, ["--wiki-dir", str(tmp_path), "--slug", "no/such"])
    assert result.exit_code == 1
    assert "no reviewed record for no/such" in result.output
