"""Tests for abstract-body checks and keyed value conflicts (paper_numbers.py, #15507, #15518)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import paper_numbers  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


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


def test_values_agree_handles_rounding_percents_and_incompatible_units() -> None:
    assert paper_numbers.values_agree("78%", "78.0%")
    assert paper_numbers.values_agree("1.8%", "0.018")
    assert paper_numbers.values_agree("0.018", "1.8%")
    assert not paper_numbers.values_agree("1.8%", "0.025")
    assert paper_numbers.values_agree("89%", "10515")
    assert paper_numbers.values_agree("10515", "89%")
    assert paper_numbers.values_agree("0.12", "0.116")
    assert not paper_numbers.values_agree("0.12", "0.145")
    assert not paper_numbers.values_agree("0.950", "0.949")


def test_table_vs_table_conflict_with_subcolumns_and_qualifier() -> None:
    body = (
        "| Model | Coverage at the 5% line: median, 5th percentile |\n"
        "| --- | --- |\n"
        "| Qwen2.5-1.5B | 0.951, 0.933 |\n\n"
        "| Model | Coverage at the 5% line, by window: median, 5th percentile, SD | By document |\n"
        "| --- | --- | --- |\n"
        "| Qwen2.5-1.5B | 0.951, 0.936, 0.010 | 0.947, 0.918, 0.015 |\n"
    )
    assert paper_numbers.conflicts(paper("Coverage stays near 0.951.", body)) == [
        "table (qwen2.5-1.5b | coverage at the 5% line: 5th percentile): 0.933 vs 0.936"
    ]


def test_table_parsing_skips_composite_keys_empty_rows_and_non_numeric_cells() -> None:
    body = (
        "| Model | Coverage | By document | Pair: a, b |\n"
        "| --- | ---: | ---: | --- |\n"
        "|  | 0.50 | 0.60 | 0.1, 0.2 |\n"
        "| A | 0.50 | yes | 0.1, -- |\n"
        "| A | 0.70 | 0.80 | 0.1 |\n\n"
        "| Model | Metric, split a | Metric, split b |\n"
        "| --- | ---: | ---: |\n"
        "| B | 0.10 | 0.20 |\n\n"
        "| Model | Metric, split a | Metric, split b |\n"
        "| --- | ---: | ---: |\n"
        "| B | 0.10 | 0.20 |\n"
    )
    assert paper_numbers.conflicts(paper("No claims here.", body)) == []


def test_abstract_vs_table_conflict_for_all_and_named_rows() -> None:
    body = (
        "| Model | Poles | Coverage at the 5% line, by window: median, SD | By document |\n"
        "| --- | ---: | --- | --- |\n"
        "| 1 | 10 | 0.900, 0.01 | 0.890, 0.02 |\n"
        "| GPT-2 | 206 | 0.950, 0.011 | 0.940, 0.016 |\n"
        "| All | 784 | 0.950, 0.011 | 0.949, 0.015 |\n"
    )
    text = paper(
        "In 2026 we test 5 poles. Only 0.50 matters. "
        "Splitting by document keeps median coverage at 0.950. "
        "For GPT-2 splitting by document gives median coverage 0.945.",
        body,
    )
    found = paper_numbers.conflicts(text)
    assert found == [
        "abstract vs table 1 (all | coverage at the 5% line, by document: median): 0.950 vs 0.949",
        (
            "abstract vs table 1 "
            "(gpt-2 | coverage at the 5% line, by document: median): 0.945 vs 0.940"
        ),
    ]


def test_prose_conflicts_skip_code_references_and_agreeing_values() -> None:
    body = (
        "In 2026 only 3 models ran.\n\n"
        "The median coverage stays at 0.949.\n"
        "The held-out lift is 0.116.\n"
        "Short 0.25.\n\n"
        "```\nThe median coverage stays at 0.100.\n```\n\n"
        "## References\n\n"
        "The median coverage stays at 0.200.\n"
    )
    text = paper(
        "The median coverage stays at 0.950. The held-out lift is 0.12.",
        body,
    )
    assert paper_numbers.conflicts(text) == ["prose (median coverage stays at): 0.950 vs 0.949"]


def test_conformal_line_finds_both_known_mismatches() -> None:
    text = (ROOT / "papers" / "conformal-line" / "README.md").read_text(encoding="utf-8")
    found = paper_numbers.conflicts(text)
    assert "table (qwen2.5-1.5b | coverage at the 5% line: 5th percentile): 0.933 vs 0.936" in found
    assert (
        "abstract vs table 5 (all | coverage at the 5% line, by document: median): 0.950 vs 0.949"
        in found
    )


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
