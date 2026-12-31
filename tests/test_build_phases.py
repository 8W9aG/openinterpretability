"""The build report's phase timer and its table (#13791)."""

from pathlib import Path

import pytest

from openinterpretability.builder.environment import (
    PHASE_FILE_VARIABLE,
    BuildReport,
    Phase,
    mark_phase,
)


def test_a_phase_that_raises_is_still_recorded():
    report = BuildReport(Path("."), 0, 0)
    with pytest.raises(ValueError), report.phase("broken"):
        report.pages.append(Path("a.html"))
        raise ValueError
    assert report.phases == [Phase("broken", report.phases[0].seconds, 1)]
    assert report.phases[0].seconds >= 0


def test_a_phase_counts_only_its_own_pages_and_time():
    report = BuildReport(Path("."), 0, 0, pages=[Path("old.html")])
    with report.phase("a"):
        report.pages += [Path("1.html"), Path("2.html")]
    with report.phase("b"):
        pass
    assert [(p.name, p.pages) for p in report.phases] == [("a", 2), ("b", 0)]
    assert all(0 <= p.seconds < 5 for p in report.phases)


def test_the_table_sorts_slowest_first_and_ends_with_the_total():
    report = BuildReport(Path("."), 0, 0)
    report.phases += [Phase("fast", 0.5, 3), Phase("slow", 1.5, 1)]
    lines = report.phase_table().splitlines()
    assert lines == [
        "     1.5s   75%       1 pages  slow",
        "     0.5s   25%       3 pages  fast",
        "     2.0s  100%       4 pages  total",
    ]


def test_a_phase_writes_its_name_and_then_after_it_to_the_phase_file(tmp_path, monkeypatch):
    path = tmp_path / "phase"
    monkeypatch.setenv(PHASE_FILE_VARIABLE, str(path))
    report = BuildReport(Path("."), 0, 0)
    with report.phase("tree"):
        assert path.read_text() == "tree\n"
    assert path.read_text() == "after tree\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["phase"]  # no partial file is left


def test_a_phase_that_raises_still_writes_after_it(tmp_path, monkeypatch):
    path = tmp_path / "phase"
    monkeypatch.setenv(PHASE_FILE_VARIABLE, str(path))
    with pytest.raises(ValueError), BuildReport(Path("."), 0, 0).phase("broken"):
        raise ValueError
    assert path.read_text() == "after broken\n"


def test_with_no_phase_file_a_phase_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(PHASE_FILE_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    with BuildReport(Path("."), 0, 0).phase("index"):
        pass
    assert list(tmp_path.iterdir()) == []


def test_an_empty_phase_file_variable_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(PHASE_FILE_VARIABLE, "")
    monkeypatch.chdir(tmp_path)
    mark_phase("index")
    assert list(tmp_path.iterdir()) == []


def test_loading_marks_the_records_and_then_the_other_inputs(tmp_path, monkeypatch):
    from openinterpretability.builder import environment
    from openinterpretability.builder.archive import build_archive, wiki
    from openinterpretability.cli import cli_build
    from openinterpretability.core import errata
    from openinterpretability.planning import planner_states

    events = []
    monkeypatch.setattr(environment, "mark_phase", lambda name: events.append(name))
    monkeypatch.setattr(errata, "load_errata", lambda w: {})
    monkeypatch.setattr(build_archive, "archived_units", lambda w: set())
    monkeypatch.setattr(
        wiki, "load_archive_paths", lambda w, keep=None: events.append("records") or []
    )
    monkeypatch.setattr(planner_states, "states_of", lambda pairs, ers, facts: {})
    monkeypatch.setattr(cli_build, "_wiki_inputs", lambda w, s: events.append("inputs") or {})
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(cli_build, "perf_counter", lambda: next(clock))
    seconds = cli_build._load(tmp_path)[3]
    assert events == ["load records", "records", "load the other inputs", "inputs"]
    assert seconds == 2.5
