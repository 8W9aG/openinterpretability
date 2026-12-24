"""A paper uses one name for each term it defines, after its definition (#15506)."""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
defined = importlib.import_module("paper_defined_terms")

LIST = """
[[term]]
name = "cut"
pattern = '\\bcuts?\\b'
definition = "A cut is the level that splits the windows."
rivals = ['(?i)\\bthe line\\b']
"""
PAPER = """# Where the cut falls

The abstract names the cut before any definition.

**Status:** Preprint. Work left: #1 (more).

## Method

A cut is the level that splits the windows. Each cut is at 0.25.

## Results

The cut holds.

```bash
echo the line
```

## References

- Someone (2020). *The line*.
"""


def project(tmp_path: Path, paper: str = PAPER, terms: str | None = LIST) -> Path:
    """A papers folder with one preprint, its figure, its thread and its defined-terms list."""
    papers = tmp_path / "papers"
    (papers / "a" / "media").mkdir(parents=True, exist_ok=True)
    (papers / "a" / "README.md").write_text(paper)
    (papers / "a" / "media" / "f.svg").write_text('<svg><text class="title">A cut</text></svg>')
    (papers / "a" / "thread.yaml").write_text("- text: one cut\n")
    if terms is not None:
        (papers / "a" / defined.DEFINED).write_text(terms)
    return papers


def test_a_paper_that_keeps_its_list_has_no_problem(tmp_path):
    assert defined.problems(project(tmp_path), ["a"]) == []  # the abstract may come first


def test_a_paper_with_no_list_is_not_checked(tmp_path):
    paper = PAPER.replace("## Method", "## Method\n\nThe line and a cut.")
    assert defined.problems(project(tmp_path, paper, terms=None), ["a"]) == []


def test_a_use_before_the_definition_paragraph_fails(tmp_path):
    paper = PAPER.replace("## Method", "## Introduction\n\nTwo cuts.\n\n## Method")
    assert defined.problems(project(tmp_path, paper), ["a"]) == [
        "a: cut: 'cuts' is used before its definition "
        "('A cut is the level that splits the windows.')"
    ]


def test_a_definition_missing_from_the_text_fails(tmp_path):
    paper = PAPER.replace("A cut is the level that splits the windows.", "A cut splits them.")
    assert defined.problems(project(tmp_path, paper), ["a"]) == [
        "a: cut: its definition is not in the text: 'A cut is the level that splits the windows.'"
    ]


def test_a_rival_name_fails_in_prose_figures_and_the_thread_but_not_code_blocks(tmp_path):
    papers = project(tmp_path, PAPER.replace("The cut holds.", "The line holds."))
    (papers / "a" / "media" / "f.svg").write_text('<svg><text class="title">the line</text></svg>')
    (papers / "a" / "thread.yaml").write_text("- text: the line\n")
    assert defined.problems(papers, ["a"]) == [
        "a: cut: README.md: 'The line' is another name for 'cut'",
        "a: cut: media/f.svg: 'the line' is another name for 'cut'",
        "a: cut: thread.yaml: 'the line' is another name for 'cut'",
    ]


def test_a_rival_name_in_the_abstract_fails(tmp_path):
    paper = PAPER.replace("names the cut", "names the line")
    assert defined.problems(project(tmp_path, paper), ["a"]) == [
        "a: cut: README.md: 'the line' is another name for 'cut'"
    ]


def test_a_published_paper_is_frozen_and_not_checked(tmp_path):
    paper = PAPER.replace("Preprint. Work left: #1 (more).", "Published 2026-11-01.")
    paper = paper.replace("The cut holds.", "The line holds.")
    assert defined.problems(project(tmp_path, paper), ["a"]) == []


def test_a_list_with_no_rivals_checks_the_order_only(tmp_path):
    terms = LIST.replace("rivals = ['(?i)\\bthe line\\b']\n", "")
    paper = PAPER.replace("The cut holds.", "The line holds.")
    assert defined.problems(project(tmp_path, paper, terms), ["a"]) == []


def test_papers_check_reports_the_breaks(tmp_path, monkeypatch):
    papers = importlib.import_module("papers")
    monkeypatch.setattr(papers, "entries", lambda _: [("2026-11-01", "a")])
    monkeypatch.setattr(papers, "problems", lambda folder, date: [])
    monkeypatch.setattr(papers.paper_terms, "problems", lambda root, slugs: [])
    root = project(tmp_path, PAPER.replace("The cut holds.", "The line holds."))
    assert papers.check(root) == ["a: cut: README.md: 'The line' is another name for 'cut'"]
