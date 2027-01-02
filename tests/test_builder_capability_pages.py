"""The site's Benchmarks section, with and without scores (#15061)."""

from __future__ import annotations

import re
from datetime import timedelta

import pytest

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.pages.capability_pages import CapabilityView, ScoreRow
from openinterpretability.builder.pages.fix_pages import FixView
from openinterpretability.builder.pages.model_facts import ModelFacts
from openinterpretability.capability.definitions import LAMBADA
from openinterpretability.core.records.capability_records import Scores
from openinterpretability.planning.planner import configured_models
from tests.test_builder_fix_pages import MODEL, PATCH, _record
from tests.test_capability import PIN, WHEN, score

# The model has no experiment in these tests, so its page needs its layer count.
FACTS = {MODEL: ModelFacts(70_426_624, 6, 2048, "gelu")}
PAGE = "benchmarks/lambada-openai.html"
MODEL_PAGE = "models/EleutherAI--pythia-70m/index.html"
DROP = "0100" * 100  # against "1100": 100 items lost and none gained
BEFORE = "1100" * 100


def _text(html: str) -> str:
    """The words of some HTML, with one space between them."""
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def _row(page: str, words: str) -> str:
    """The text of the table row that holds ``words``."""
    return next(t for t in (_text(r) for r in re.findall(r"<tr.*?</tr>", page, re.S)) if words in t)


@pytest.fixture
def views():
    fixed = FixView(_record(WHEN), "s")
    no_patch = FixView(_record(WHEN, chosen=None, family="1" * 64), "s")
    return [fixed, no_patch]


def test_the_site_shows_each_score_with_its_interval(tmp_path, record, views):
    scores = Scores([score(BEFORE), score(DROP, PATCH), score("11", model="org/no-page")])
    compile_site([record], tmp_path, fixes=views, scores=scores, model_facts=FACTS)
    index = (tmp_path / "benchmarks" / "index.html").read_text()
    assert 'href="../benchmarks/lambada-openai.html"' in index and "2 models measured" in index
    assert 'href="benchmarks/index.html"' in (tmp_path / "index.html").read_text()  # the nav

    page = (tmp_path / PAGE).read_text()
    assert LAMBADA.revision in page and LAMBADA.source_url in page and "CC BY 4.0" in page
    assert LAMBADA.paper_url in page and "not the registry&#39;s explanations" in page.replace(
        "'", "&#39;"
    )
    assert f'href="../{MODEL_PAGE}">{MODEL}</a>' in page
    assert "50.0% 45.1% to 54.9% the model itself 2026-12-02 cuda, float32" in _row(page, MODEL)
    assert ("wiki/capability/lambada-openai/EleutherAI--pythia-70m/base/20261202T000000Z.json"
            in page)  # fmt: skip
    row = _row(page, "25.0%")
    assert row.startswith("Fix: A spider has") and "(draft)" in row
    assert "−25.0 points, drop −29.2 to −20.6; 0 items gained, 100 lost" in row
    assert page.index(MODEL) < page.index(views[0].href) < page.index("org/no-page")
    assert ">org/no-page</td>" in page  # no page, so no link
    # Every configured model has a row, and a model with no score says so.
    for model in configured_models():
        if model != MODEL:
            assert _row(page, model) == (
                f"{model} not measured not measured the model itself not measured"
            )


def test_a_model_page_and_a_fix_page_show_their_scores(tmp_path, record, views):
    scores = Scores([score(BEFORE), score(DROP, PATCH)])
    compile_site([record], tmp_path, fixes=views, scores=scores, model_facts=FACTS)
    own = (tmp_path / MODEL_PAGE).read_text()
    assert 'id="benchmarks"' in own and 'href="../../benchmarks/lambada-openai.html"' in own
    assert "50.0% 45.1% to 54.9%" in _row(own, "the model itself")
    assert "−25.0 points, drop" in _row(own, "25.0%")

    page = (tmp_path / views[0].href).read_text()
    row = _row(page, LAMBADA.title)
    assert row.startswith(f"{LAMBADA.title} 50.0% 45.1% to 54.9% 25.0% 21.0% to 29.5% −25.0")
    no_patch = (tmp_path / views[1].href).read_text()
    assert _row(no_patch, LAMBADA.title) == (
        f"{LAMBADA.title} 50.0% 45.1% to 54.9% not measured not measured"
    )


def test_a_site_without_scores_says_not_measured(tmp_path, record, views):
    compile_site([record], tmp_path, fixes=views, model_facts=FACTS)
    assert "0 models measured" in (tmp_path / "benchmarks" / "index.html").read_text()
    for page in (PAGE, MODEL_PAGE):
        row = _row((tmp_path / page).read_text(), "the model itself")
        assert row.count("not measured") == 3 and "%" not in row
    fix = (tmp_path / views[0].href).read_text()
    assert _row(fix, LAMBADA.title) == (f"{LAMBADA.title} not measured not measured not measured")


def test_a_score_with_no_comparable_base_shows_both_and_no_difference(views):
    cpu = score(BEFORE, when=WHEN + timedelta(days=1), device="cpu")
    view = CapabilityView(Scores([cpu, score(DROP, PATCH)]), views)
    row = view.fix_row(LAMBADA, views[0])
    assert row.score.right == 100 and row.change is None
    assert view.before(LAMBADA, row) == cpu
    pair = CapabilityView(Scores([score(BEFORE), cpu, score(DROP, PATCH)]), views)
    row = pair.fix_row(LAMBADA, views[0])
    assert pair.before(LAMBADA, row) == score(BEFORE)  # the one it is compared with


def test_rows_give_each_model_and_then_its_own_fixes(views):
    view = CapabilityView(Scores([score(BEFORE)]), views)
    rows = view.rows(LAMBADA, ["org/m", MODEL])
    assert rows == [ScoreRow("org/m"), ScoreRow(MODEL, score=score(BEFORE)),
                    ScoreRow(MODEL, views[0]), ScoreRow(MODEL, views[1])]  # fmt: skip
    assert rows[1].source.startswith("wiki/capability/lambada-openai/")


def test_measured_counts_models_and_not_fixes():
    old = score(pin=PIN.model_copy(update={"rule_id": "old"}), model="org/old")
    scores = Scores([score(), score(when=WHEN + timedelta(days=1)), score(patch=PATCH), old,
                     score(patch=PATCH, model="org/patched-only")])  # fmt: skip
    assert CapabilityView(scores).measured(LAMBADA) == 1
