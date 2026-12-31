"""The steps of a multi-token answer on the site (builder/pages/answer_steps.py)."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime

import pytest

from openinterpretability.builder.pages import answer_steps
from openinterpretability.builder.pages.answer_steps import AnswerStep, having, multi_token_answers
from openinterpretability.builder.pages.explanation_views import ExplanationView, PromptView
from openinterpretability.core.records.explanation_records import AnswerGroup, ExplanationRecord
from tests.test_explanation_figures import _data

PROMPT, ANSWER = "The port city is", " Hamburger"
TOKENS = [" Ham", "burg", "er"]


def _view(step, day=1, *, p=0.5, after=None, group=True, tokens=TOKENS, model="m", prompt=PROMPT,
          position=-1, coverage=0.8):  # fmt: skip
    """The explanation of one step, as ``explain --answer`` records it."""
    logprob = None if p is None else math.log(p)
    figures = _data().model_copy(update={
        "answer_logprob": logprob,
        "answer_logprob_ablated": None if after is None else math.log(after)})  # fmt: skip
    record = ExplanationRecord(
        model_name=model, prompt=prompt + "".join(tokens[: step - 1]), position=position,
        answer=tokens[step - 1], explained_share=0.5, blocked_share=0.0, prompt_coverage=coverage,
        random_coverage=0.1, units=[], package_version="0.1", figures=figures,
        written=datetime(2026, 12, day, tzinfo=UTC),
        answer_group=AnswerGroup(prompt=prompt, answer="".join(tokens), step=step,
                                 steps=len(tokens)) if group else None,
    )  # fmt: skip
    return ExplanationView(record, f"wiki/explanations/{model}/{step}-{day}.json")


def _answers(*views):
    return multi_token_answers([PromptView([v]) for v in views])


def _views(answer):
    return [s.view for s in answer.steps]


def test_the_steps_are_in_order_each_with_its_newest_explanation():
    old, new, second, third = _view(1, 2), _view(1, 5), _view(2, 3), _view(3, 1)
    (answer,) = _answers(third, new, second, old)
    assert (answer.prompt, answer.answer) == (PROMPT, ANSWER)
    assert [s.step for s in answer.steps] == [1, 2, 3]
    assert [a is b for a, b in zip(_views(answer), [new, second, third], strict=True)] == [True] * 3


def test_answers_of_another_model_prompt_or_text_stay_apart():
    other = [" Ham", "let"]
    views = [_view(1), _view(1, model="n"), _view(1, prompt="Another"), _view(1, tokens=other)]
    answers = _answers(*views)
    assert sorted((a.prompt, a.answer) for a in answers) == sorted(
        [(PROMPT, ANSWER), (PROMPT, ANSWER), ("Another", ANSWER), (PROMPT, " Hamlet")]
    )
    # A step with no explanation keeps its place.
    assert all(_views(a)[1] is None for a in answers)


def test_an_answer_of_one_token_and_a_plain_explanation_show_no_steps():
    assert _answers(_view(1, tokens=[" Ham"]), _view(1, group=False)) == []


def test_the_numbers_of_each_step_and_of_the_whole_answer():
    first, second, third = _view(1, p=0.2, after=0.1), _view(2, p=0.96), _view(3, p=0.5)
    (answer,) = _answers(first, second, third)
    a, b, c = answer.steps
    total = 0.2 * 0.96 * 0.5
    assert answer.probability == pytest.approx(total)
    assert answer.logprob == pytest.approx(math.log(total))
    assert (a.probability, b.probability) == (pytest.approx(0.2), pytest.approx(0.96))
    assert answer.share(a) == pytest.approx(math.log(0.2) / math.log(total))
    assert sum(answer.share(s) for s in answer.steps) == pytest.approx(1)
    assert answer.largest is a
    assert [s.trivial for s in answer.steps] == [False, True, False]
    assert a.effect == pytest.approx(math.log(0.5)) and b.effect is None and c.effect is None


def test_a_step_at_the_line_is_not_trivial(monkeypatch):
    assert AnswerStep(1, _view(1, p=1.0)).trivial
    assert not AnswerStep(1, _view(1, p=0.5)).trivial
    monkeypatch.setattr(answer_steps, "TRIVIAL", 0.5)  # exp(log(0.5)) is exactly 0.5
    assert math.exp(math.log(0.5)) == 0.5
    assert not AnswerStep(1, _view(1, p=0.5)).trivial
    assert AnswerStep(1, _view(1, p=0.51)).trivial


def test_a_missing_number_gives_no_total_and_no_largest_step():
    (answer,) = _answers(_view(1, p=0.2, after=0.1), _view(2, p=None, after=0.1), _view(3))
    assert (answer.logprob, answer.probability, answer.largest) == (None, None, None)
    assert answer.share(answer.steps[0]) is None
    assert answer.steps[1].effect is None and not answer.steps[1].trivial
    bare = _view(1)  # a record with no figure data
    bare.record = bare.record.model_copy(update={"figures": None})
    assert AnswerStep(1, bare).logprob is None


def test_a_certain_answer_has_no_share_and_no_largest_step():
    (answer,) = _answers(_view(1, p=1.0), _view(2, p=1.0), _view(3, p=1.0))
    assert answer.logprob == 0 and answer.probability == 1
    assert answer.largest is None and answer.share(answer.steps[0]) is None


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_a_step_with_no_record_takes_an_earlier_explanation_of_the_same_token(missing):
    views = [_view(k) for k in (1, 2, 3) if k != missing]
    old, new = _view(missing, 2, group=False), _view(missing, 4, group=False)
    (answer,) = _answers(*views, new, old)
    assert answer.steps[missing - 1].view is new


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_an_explanation_of_another_token_or_place_never_fills_a_step(missing):
    views = [_view(k) for k in (1, 2, 3) if k != missing]
    longer = [*TOKENS]
    longer[missing - 1] = TOKENS[missing - 1][:-1]  # " Ha" also starts the answer
    wrong = [_view(missing, group=False, tokens=longer),
             _view(missing, group=False, model="n"),
             _view(missing, group=False, position=2),
             _view(missing, group=False, prompt="Another")]  # fmt: skip
    (answer,) = _answers(*views, *wrong)
    assert answer.steps[missing - 1].view is None


def test_two_missing_steps_side_by_side_stay_missing():
    (answer,) = _answers(_view(1), _view(2, group=False), _view(3, group=False))
    assert _views(answer)[1:] == [None, None]
    (answer,) = _answers(_view(3), _view(1, group=False), _view(2, group=False))
    assert _views(answer)[:2] == [None, None]


def test_a_later_step_is_filled_after_steps_that_cannot_be():
    tokens = [" Ham", "burg", "er", "s"]
    plain = [_view(k, group=False, tokens=tokens) for k in (1, 2, 4)]
    (answer,) = _answers(_view(3, tokens=tokens), *plain)
    assert [v is None for v in _views(answer)] == [True, True, False, False]
    assert _views(answer)[3] is plain[2]


def test_a_page_has_the_answers_that_it_explains_a_step_of():
    old, new, second, plain = _view(1, 2), _view(1, 5), _view(2), _view(3, group=False)
    answers = _answers(old, new, second, plain)
    (answer,) = answers
    for views, step in (([old], 1), ([new], 1), ([new, old], 1), ([second], 2), ([plain], 3)):
        assert having(answers, views) == [(answer, step)]
    for other in (_view(1, model="n"), _view(1, prompt="Another"), _view(1, group=False),
                  _view(1, tokens=[" Ham", "let"])):  # fmt: skip
        assert having(answers, [other]) == []
    assert having(_answers(_view(1)), [_view(2)]) == []  # that step has no explanation there


def _text(page: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page))


def test_the_built_pages_show_the_steps_of_one_answer_together(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site

    first = _view(1, p=0.2, after=0.1, coverage=0.71)
    older, second = _view(2, 1, p=0.96), _view(2, 5, p=0.96, coverage=None)
    alone = _view(1, group=False, prompt="Alone")
    prompts = [PromptView([first]), PromptView([second, older]), PromptView([alone])]
    site = tmp_path / "site"
    compile_site([record], site, explanations=prompts)

    page = (site / first.href).read_text(encoding="utf-8")
    assert f'{first.href}" aria-current="step">1. ␣Ham</a>' in page
    assert f'{second.href}">2. burg</a>' in page  # its newest explanation
    text = _text(page)
    assert "Step 1 of 3 of the answer ␣Hamburger" in text
    assert "1. ␣Ham This step 20% — 71% -0.693" in text
    assert "2. burg Trivial (over 95%) 96% — — —" in text
    assert "3. — No explanation on the site yet — — — —" in text
    assert "Whole answer" not in text and "Largest share" not in text  # step 3 has no number

    for href in (prompts[1].href, older.href, second.href):
        page = (site / href).read_text(encoding="utf-8")
        assert "Step 2 of 3 of the answer" in _text(page)
        assert f'{second.href}" aria-current="step">2. burg</a>' in page
    for href in (alone.href, prompts[2].href):
        assert "of the answer <span" not in (site / href).read_text(encoding="utf-8")


def test_the_whole_answer_has_its_total_and_its_largest_step(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site

    views = [_view(1, p=0.2), _view(2, p=0.96), _view(3, p=0.5)]
    compile_site([record], tmp_path / "site", explanations=[PromptView([v]) for v in views])
    text = _text((tmp_path / "site" / views[2].href).read_text(encoding="utf-8"))
    assert text.count("Largest share") == 1
    assert "1. ␣Ham Largest share 20% 69% 80% — 2. burg" in text
    assert "Whole answer 9.6% Total log-probability -2.343" in text
