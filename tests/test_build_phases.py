"""The build report's phase timer and its table (#13791)."""

from pathlib import Path

import pytest

from openinterpretability.builder.environment import BuildReport, Phase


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
