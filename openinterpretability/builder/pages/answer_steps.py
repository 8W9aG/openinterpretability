"""The steps of a multi-token answer, shown together on the site (#15497).

``explain --answer`` explains an answer of several tokens one token at a time (#4597). Each
step has its own record, and the records of one answer share an ``answer_group``. This module
puts them back together, so that a reader sees each step in order and where the hard one is.

``explain`` writes no record for a step that an earlier explanation already covers. Such a
step takes that earlier explanation when the texts of the steps around it prove that it
explains the same token (:func:`_fill`). Otherwise the step has no explanation here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from openinterpretability.builder.pages.explanation_views import ExplanationView, PromptView

TRIVIAL = 0.95  # a step whose probability is over this is marked trivial


@dataclass
class AnswerStep:
    """One token of the answer, with its newest explanation if it has one."""

    step: int  # counted from 1
    view: ExplanationView | None = None
    trivial_over: float = TRIVIAL  # for the page's text

    def _figure(self, name: str) -> float | None:
        """A number of the explanation's figure data, or None without it.

        Args:
            name: The field of ``ExplanationFigures``.
        """
        figures = self.view.record.figures if self.view is not None else None
        return getattr(figures, name) if figures is not None else None

    @property
    def logprob(self) -> float | None:
        """The token's log-probability, or None when no record holds it.

        Examples:
            >>> AnswerStep(1).logprob is None
            True
        """
        return self._figure("answer_logprob")

    @property
    def probability(self) -> float | None:
        """The token's probability, given the prompt and the earlier answer tokens.

        Examples:
            >>> AnswerStep(1).probability is None
            True
        """
        return None if self.logprob is None else math.exp(self.logprob)

    @property
    def trivial(self) -> bool:
        """True when the model is nearly certain of the token (:data:`TRIVIAL`).

        Examples:
            >>> AnswerStep(1).trivial
            False
        """
        return self.probability is not None and self.probability > TRIVIAL

    @property
    def effect(self) -> float | None:
        """The change in the whole answer's log-probability when this step loses its units.

        The step's explained units are mean-ablated only while the model predicts this token.
        The other steps read the same text as before, so the whole answer changes by as much
        as this step.

        Examples:
            >>> AnswerStep(1).effect is None
            True
        """
        ablated = self._figure("answer_logprob_ablated")
        return None if self.logprob is None or ablated is None else ablated - self.logprob


@dataclass
class MultiTokenAnswer:
    """One answer of several tokens to one prompt of one model."""

    prompt: str  # without any answer token
    answer: str
    steps: list[AnswerStep]  # every step, in order

    @property
    def logprob(self) -> float | None:
        """The whole answer's log-probability, or None unless every step has one.

        Examples:
            >>> MultiTokenAnswer("Go", " ab", [AnswerStep(1), AnswerStep(2)]).logprob is None
            True
        """
        parts = [s.logprob for s in self.steps]
        return None if None in parts else sum(parts)

    @property
    def probability(self) -> float | None:
        """The whole answer's probability, or None unless every step has one.

        Examples:
            >>> MultiTokenAnswer("Go", " ab", [AnswerStep(1), AnswerStep(2)]).probability is None
            True
        """
        return None if self.logprob is None else math.exp(self.logprob)

    def share(self, step: AnswerStep) -> float | None:
        """The step's share of the answer's log-probability, or None without a total.

        Args:
            step: One of :attr:`steps`.

        Returns:
            The share, from 0 to 1.

        Examples:
            >>> answer = MultiTokenAnswer("Go", " ab", [AnswerStep(1), AnswerStep(2)])
            >>> answer.share(answer.steps[0]) is None
            True
        """
        return step.logprob / self.logprob if self.logprob else None

    @property
    def largest(self) -> AnswerStep | None:
        """The step with the largest share of the answer's log-probability; a tie goes to the first.

        Examples:
            >>> MultiTokenAnswer("Go", " ab", [AnswerStep(1), AnswerStep(2)]).largest is None
            True
        """
        return min(self.steps, key=lambda s: s.logprob) if self.logprob else None


def multi_token_answers(prompts: Iterable[PromptView]) -> list[MultiTokenAnswer]:
    """Every answer of two or more tokens that a record names, with its steps in order.

    Args:
        prompts: Each prompt, with its explanations.

    Returns:
        The answers, by model, prompt and answer.

    Examples:
        >>> multi_token_answers([])
        []
    """
    views = [v for p in prompts for v in p.explanations]
    grouped: dict[tuple, dict[int, ExplanationView]] = {}
    for view in sorted(views, key=lambda v: v.record.written):  # so the newest one stays
        group = getattr(view.record, "answer_group", None)
        if group is not None and group.steps > 1:
            key = (view.record.model_name, group.prompt, group.answer, group.steps)
            grouped.setdefault(key, {})[group.step] = view
    out = []
    for (model, prompt, answer, count), found in sorted(grouped.items(), key=lambda kv: kv[0]):
        _fill(found, [v for v in views if v.record.model_name == model], prompt, answer, count)
        steps = [AnswerStep(k, found.get(k)) for k in range(1, count + 1)]
        out.append(MultiTokenAnswer(prompt, answer, steps))
    return out


def _fill(found: dict, views: list, prompt: str, answer: str, count: int) -> None:
    """Give each step with no record an earlier explanation of the same token, if one exists.

    A step's text starts where the step before it ends, and ends where the next one starts.
    An explanation is of the step's token only when both ends agree.

    Args:
        found: The steps' explanations by step number, which this adds to.
        views: The model's explanations.
        prompt: The prompt, without any answer token.
        answer: The full answer.
        count: The answer's number of tokens.
    """
    for k in range(1, count + 1):
        if k in found:
            continue
        before, after = found.get(k - 1), found.get(k + 1)
        if (k > 1 and before is None) or (k < count and after is None):
            continue  # one end of the step's text is unknown
        start = prompt if k == 1 else before.record.prompt + before.record.answer
        end = prompt + answer if k == count else after.record.prompt
        same = [v for v in views if v.record.position == -1 and v.record.prompt == start
                and v.record.prompt + v.record.answer == end]  # fmt: skip
        if same:
            found[k] = max(same, key=lambda v: v.record.written)


def having(answers: list[MultiTokenAnswer], views: list[ExplanationView]) -> list[tuple]:
    """The answers that ``views`` explain a step of, each with the number of that step.

    Args:
        answers: Every multi-token answer of the site.
        views: The explanations of one page: one explanation, or all of one prompt's.

    Returns:
        ``(answer, step number)`` for each such answer.

    Examples:
        >>> having([], [])
        []
    """
    out = []
    for answer in answers:
        for step in answer.steps:
            if step.view is not None and any(_explains(v, answer, step) for v in views):
                out.append((answer, step.step))
    return out


def _explains(view: ExplanationView, answer: MultiTokenAnswer, step: AnswerStep) -> bool:
    """True when ``view`` is an explanation of ``step``, the newest one or an older one.

    Args:
        view: The explanation.
        answer: The answer that holds ``step``.
        step: The step, which has an explanation.
    """
    if view is step.view:
        return True
    group = getattr(view.record, "answer_group", None)
    return (
        group is not None
        and view.record.model_name == step.view.record.model_name
        and (group.prompt, group.answer, group.step, group.steps)
        == (answer.prompt, answer.answer, step.step, len(answer.steps))
    )
