"""A paper's abstract states only numbers that its body states too (paper_numbers.py, #15507)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import paper_numbers  # noqa: E402


def paper(abstract: str, body: str) -> str:
    return f"# T\n\n{abstract}\n\n**Status:** x\n\n{body}\n"


def test_a_number_that_the_body_never_states_is_found() -> None:
    text = paper("Over 1,596 poles, 7.6 points.", "1,322 poles gain 7.6 points.")
    assert paper_numbers.problems(text) == [
        "the abstract states 1,596, which the body never states"
    ]


def test_a_number_in_a_table_counts_as_stated() -> None:
    text = paper("Median coverage is 0.950.", "| All | 784 | 0.950 |")
    assert paper_numbers.problems(text) == []


def test_commas_of_thousands_do_not_matter() -> None:
    assert paper_numbers.problems(paper("Of 71,970 windows.", "We read 71970 windows.")) == []


def test_a_formula_and_a_small_count_do_not_count() -> None:
    text = paper("At $\\alpha = 0.05$ four of 7 models.", "Nothing here.")
    assert paper_numbers.problems(text) == []


def test_a_number_is_found_once() -> None:
    assert len(paper_numbers.problems(paper("It is 12.5, then 12.5.", "No."))) == 1


def test_the_report_lists_a_preprint_and_skips_a_published_paper(tmp_path: Path) -> None:
    import papers

    (tmp_path / "README.md").write_text(
        "- 2026-12-01: [A](a/README.md)\n- 2026-12-02: [B](b/README.md)\n"
    )
    for slug, status in (("a", "Preprint. Work left: #1 (x)."), ("b", "Published 2026-12-02.")):
        (tmp_path / slug).mkdir()
        text = f"# T\n\nIt is 12.5.\n\n**Status:** {status}\n\nNo.\n"
        (tmp_path / slug / "README.md").write_text(text)
    assert papers.number_findings(tmp_path) == [
        "a: the abstract states 12.5, which the body never states"
    ]
