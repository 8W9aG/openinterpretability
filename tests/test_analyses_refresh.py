"""Which numbers of the registry analyses moved (scripts/analyses_refresh.py, #3256)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
import analyses_refresh as ar  # noqa: E402

STAMP = "**Registry read:** commit `0123abc` (2026-11-14), 2,617 records."


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A repository with two records, a record's .md and .sig, and another JSON file."""
    unit = tmp_path / "wiki" / "experiments" / "m" / "L0" / "N1-positive"
    unit.mkdir(parents=True)
    for name in ("20261101T000000Z.json", "20261102T000000Z.json", "20261101T000000Z.md",
                 "20261101T000000Z.json.sig", "notes.json"):  # fmt: skip
        (unit / name).write_text("{}")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    return tmp_path


def _write_ups(tmp_path, text=STAMP):
    for analysis in ar.ANALYSES:
        (tmp_path / f"{analysis.name}.md").write_text(f"# {analysis.name}\n\n{text}\n\nBody.\n")


def test_record_count_counts_only_records(repo):
    assert ar.record_count("HEAD", repo) == 2


def test_stamp_line_names_the_commit_and_the_records(repo):
    line = ar.stamp_line("HEAD", repo)
    match = ar.STAMP.fullmatch(line)
    assert match and match["records"] == "2"


def test_stamp_reads_thousands():
    assert ar.STAMP.search(STAMP)["records"] == "2,617"
    assert not ar.STAMP.search(STAMP.replace("2,617", "2617,0"))


def test_check_passes_with_one_stamp_each(tmp_path):
    _write_ups(tmp_path)
    assert ar.check(tmp_path) == []


@pytest.mark.parametrize("text", ["No stamp.", f"{STAMP}\n\n{STAMP}"])
def test_check_needs_exactly_one_stamp(tmp_path, text):
    _write_ups(tmp_path, text)
    problems = ar.check(tmp_path)
    assert len(problems) == len(ar.ANALYSES)
    assert "expected 1" in problems[0]


def test_check_names_a_missing_write_up(tmp_path):
    _write_ups(tmp_path)
    (tmp_path / f"{ar.ANALYSES[0].name}.md").unlink()
    assert ar.check(tmp_path) == [f"{tmp_path / ar.ANALYSES[0].name}.md: missing"]


def test_compare_matches_rows_by_their_text_not_their_order():
    old = [{"group": "a", "n": 1}, {"group": "b", "n": 2}]
    new = [{"group": "c", "n": 5}, {"group": "b", "n": 3}, {"group": "a", "n": 1}]
    diff = ar.compare(old, new)
    assert diff["moved"] == [('{"group": "b"}', ".n", 2, 3)]
    assert diff["added"] == ['{"group": "c"}']
    assert diff["removed"] == []


def test_compare_finds_nested_numbers_and_removed_rows():
    old = [{"t": "x", "ci": [0.1, 0.2], "by": {"k": 4}, "ok": True}, {"t": "gone", "n": 1}]
    new = [{"t": "x", "ci": [0.1, 0.3], "by": {"k": 4, "j": 1}, "ok": False}]
    diff = ar.compare(old, new)
    key_old = json.dumps({"ok": True, "t": "x"})
    assert diff["removed"] == [key_old, '{"t": "gone"}']
    assert diff["added"] == [json.dumps({"ok": False, "t": "x"})]
    assert diff["moved"] == []
    same = [{"t": "x", "ci": [0.1, 0.3], "by": {"k": 4, "j": 1}}]
    moved = ar.compare([{"t": "x", "ci": [0.1, 0.2], "by": {"k": 4}}], same)["moved"]
    assert moved == [('{"t": "x"}', ".by.j", ar.ABSENT, 1), ('{"t": "x"}', ".ci[1]", 0.2, 0.3)]


def test_compare_numbers_rows_that_share_a_key():
    old = [{"t": "x", "n": 1}, {"t": "x", "n": 2}]
    new = [{"t": "x", "n": 1}, {"t": "x", "n": 5}]
    assert ar.compare(old, new)["moved"] == [('{"t": "x"} #2', ".n", 2, 5)]


def test_compare_reads_a_whole_file_and_nested_text():
    diff = ar.compare([{"a": {"b": 1}, "l": [[2]]}], [{"a": {"b": 2}, "l": [[2]]}])
    assert diff["moved"] == [("", ".a.b", 1, 2)]
    assert ar.compare([[1, "x"]], [[1, "x"]])["moved"] == []
    assert ar.compare([[1, "x"]], [[1, None]])["moved"] == [("", "[1]", "x", None)]


def test_compare_matches_a_whole_file_although_its_text_changed():
    old, new = [{"protocol": "0.8", "n": 1}], [{"protocol": "0.10", "n": 2}]
    assert ar.compare(old, new)["added"] == ['{"protocol": "0.10"}']
    diff = ar.compare(old, new, whole=True)
    assert diff == {"moved": [("", ".n", 1, 2), ("", ".protocol", "0.8", "0.10")],
                    "added": [], "removed": []}  # fmt: skip


def test_report_when_nothing_moved():
    assert ar.report("x", {"moved": [], "added": [], "removed": []}) == "x: no value moved\n"


def test_report_shows_the_first_moves_and_counts_the_rest(monkeypatch):
    monkeypatch.setattr(ar, "SHOWN", 2)
    moved = [("", f".n{i}", ar.ABSENT if i == 0 else i, "t" if i else None) for i in range(3)]
    text = ar.report("x", {"moved": moved, "added": ["k1"], "removed": ["k2"]})
    assert text.splitlines() == [
        "x: 3 values moved, 1 rows added, 1 rows removed",
        "  (file) .n0: absent -> null",
        '  (file) .n1: 1 -> "t"',
        "  ... and 1 more",
        "  + k1",
        "  - k2",
    ]


def test_rows_reads_json_and_jsonl(tmp_path):
    (tmp_path / "a.json").write_text('{"n": 1}')
    (tmp_path / "a.jsonl").write_text('{"n": 1}\n\n{"n": 2}\n')
    assert ar._rows(tmp_path / "a.json") == [{"n": 1}]
    assert ar._rows(tmp_path / "a.jsonl") == [{"n": 1}, {"n": 2}]


def test_rerun_fills_in_the_paths(tmp_path, monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_text('{"n": 3}\n')

    monkeypatch.setattr(ar.subprocess, "run", run)
    analysis = ar.Analysis("x", "x.jsonl", "x.py", ("--site-dir", "{site}", "--out", "{out}"))
    rows = ar.rerun(analysis, tmp_path / "x.jsonl", Path("site"))
    assert rows == [{"n": 3}]
    assert calls[0][1:] == [str(ar.ROOT / "scripts" / "x.py"), "--site-dir", "site", "--out",
                            str(tmp_path / "x.jsonl")]  # fmt: skip


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Two analyses in ``tmp_path``, whose re-run gives ``{"t": "a", "n": 2}``.

    The data of ``one`` differs in ``n``, and the data of ``two`` in ``t``.
    """
    analyses = (ar.Analysis("one", "one.jsonl", "one.py"), ar.Analysis("two", "two.json", "t.py"))
    monkeypatch.setattr(ar, "ANALYSES", analyses)
    monkeypatch.setattr(ar, "ANALYSES_DIR", tmp_path)
    monkeypatch.setattr(ar, "stamp_line", lambda: STAMP)
    _write_ups(tmp_path)
    (tmp_path / "one.jsonl").write_text('{"t": "a", "n": 1}\n')
    (tmp_path / "two.json").write_text('{"t": "b", "n": 2}')
    ran = []
    rows = [{"t": "a", "n": 2}]
    monkeypatch.setattr(ar, "rerun", lambda a, out, site: ran.append(a.name) or rows)
    return ran


def test_main_reports_each_analysis(fake):
    result = CliRunner().invoke(ar.main, [])
    assert result.exit_code == 0, result.output
    assert fake == ["one", "two"]
    assert "one: written at 0123abc (2,617 records)" in result.output
    assert '{"t": "a"} .n: 1 -> 2' in result.output
    assert '  (file) .t: "b" -> "a"' in result.output  # a whole file: matched, not replaced


def test_main_only_reruns_the_named_analyses(fake):
    assert CliRunner().invoke(ar.main, ["--only", "two"]).exit_code == 0
    assert fake == ["two"]


def test_main_refuses_an_unknown_name(fake):
    result = CliRunner().invoke(ar.main, ["--only", "nope"])
    assert result.exit_code == 2 and "unknown analyses: nope" in result.output
    assert fake == []


def test_main_check_does_not_rerun(fake):
    assert CliRunner().invoke(ar.main, ["--check"]).exit_code == 0
    assert fake == []


def test_main_fails_on_a_missing_stamp(fake, tmp_path):
    (tmp_path / "one.md").write_text("# one\n")
    for args in ([], ["--check"]):
        result = CliRunner().invoke(ar.main, args)
        assert result.exit_code == 1 and "one.md: 0 stamp lines" in result.output
    assert fake == []


def test_main_prints_the_stamp(fake):
    result = CliRunner().invoke(ar.main, ["--stamp"])
    assert result.output == f"{STAMP}\n"


def test_the_committed_write_ups_have_stamps():
    assert ar.check() == []
