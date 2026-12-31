"""Judge agent: scores an explanation on held-out windows from the explanation alone.

Detection asks which windows activate the pole. Fuzzing asks whether the marked tokens
in each window are the ones that activate it (Paulo et al., 2025). The judge never sees
activations. A :class:`ScoringTask` holds only the windows' text and markings. The
labels are measured again when the answers are scored.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from openinterpretability.agents.base import LLMAgent
from openinterpretability.core.costs import ExperimentCosts
from openinterpretability.core.fence import FENCE_RULE, fence
from openinterpretability.core.schemas import (
    ComponentIdentifier,
    DictionaryProfile,
    HeadProfile,
    SuperpositionProfile,
)
from openinterpretability.scans.score_controls import ControlTask

MARK_OPEN, MARK_CLOSE = "<<", ">>"


class TaskWindow(BaseModel):
    """One held-out window as the judge sees it: text, tokens and the marked tokens."""

    text: str
    tokens: list[str]
    highlighted: list[int] = Field(default_factory=list)
    weight: float | None = None  # importance weight; the judge prompt never shows it (#3595)


class ScoringTask(BaseModel):
    """What ``open-interpretability score --emit-task`` writes: everything but the labels."""

    identifier: ComponentIdentifier
    head_profile: HeadProfile | None = None  # a head's strength is defined by its mean output
    dictionary_profile: DictionaryProfile | None = None  # and a feature's by its dictionary
    superposition_profile: SuperpositionProfile | None = (
        None  # and a superposition's by its members (#3767)
    )
    # v0.8: the unit isn't measured at a window's first token (NeuronAuditSubmission)
    first_token_floor: bool | None = None
    explanation: str
    threshold: float
    window_tokens: int
    quantiles: int
    quantile_edges: list[float]
    seed: int
    corpus: str
    corpus_sha256: str | None = None
    candidate_windows: int
    active_windows: int
    detection: list[TaskWindow]
    fuzzing: list[TaskWindow]
    controls: list[ControlTask] = Field(default_factory=list)  # judged on the same windows
    fuzzing_decoys: str | None = None  # "matched-shape" since issue #3505 (ExplanationScores)
    inactive_sampling: str | None = None  # "uniform" or "importance:…" (#3595)
    costs: ExperimentCosts | None = None  # of drawing the windows


class DetectionAnswer(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    active: list[int] = Field(
        description="Numbers of the texts in which, going by the explanation, the neuron "
        "fires on at least one token. Leave out every other text."
    )
    # Jev's probability for each text, in text order (#14262). Hidden from the schema
    # that an LLM judge reads, because only Jev gives probabilities.
    probabilities: SkipJsonSchema[list[float] | None] = None


class FuzzingAnswer(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    correct: list[int] = Field(
        description="Numbers of the texts whose marked tokens are exactly where, going by the "
        "explanation, the neuron fires. Leave out texts marked wrongly."
    )
    # Jev's probability for each text, in text order (#14262); hidden as in DetectionAnswer.
    probabilities: SkipJsonSchema[list[float] | None] = None


def _show(tokens: Sequence[str], marked: Sequence[int] = ()) -> str:
    """Join ``tokens`` with ``<< >>`` around marked positions and visible newline glyphs.

    Args:
        tokens: Ordered token strings for one text window.
        marked: Zero-based indices in ``tokens`` to wrap with mark delimiters.
    """
    hot = set(marked)
    text = "".join(f"{MARK_OPEN}{t}{MARK_CLOSE}" if i in hot else t for i, t in enumerate(tokens))
    return text.replace("\n", "⏎")


class ExplanationJudge(LLMAgent):
    """The judge: applies an explanation to windows, never seeing activations."""

    role = "judge"
    system_prompt = (
        "You test how well a short explanation of a neuron (or attention head, or dictionary "
        "latent) in a language "
        "model predicts where it fires. You see only the explanation and some short texts, "
        "never its activations. Apply the explanation literally, as written: don't guess "
        "what the neuron really does, and don't reward texts for being on a related topic "
        "if the explanation's condition isn't met. Texts are excerpts and may start or end "
        "mid-word; line breaks are shown as ⏎. " + FENCE_RULE
    )

    @staticmethod
    def detection_prompt(
        explanation: str, windows: Sequence[TaskWindow], noun: str = "neuron"
    ) -> str:
        """The detection prompt: which of ``windows`` make the unit fire.

        Args:
            explanation: Natural-language explanation to test literally against the texts.
            windows: Held-out text windows presented to the judge in numbered order.
            noun: Unit kind label used in prompt wording, such as ``neuron`` or ``head``.

        Returns:
            Prompt text containing the fenced explanation and numbered windows.

        Examples:
            >>> w = TaskWindow(text="hello", tokens=["hello"])
            >>> "1. hello" in ExplanationJudge.detection_prompt("Fires on greetings.", [w])
            True
        """
        texts = "\n".join(f"{n}. {_show(w.tokens)}" for n, w in enumerate(windows, 1))
        return (
            f"Explanation of the {noun}:\n\n{fence(explanation)}\n\n"
            f"Any number of the texts below, possibly none or all, make the {noun} fire on at "
            "least one token. List the numbers of the texts in which the explanation says it "
            f"fires.\n\n{fence(texts)}"
        )

    @staticmethod
    def fuzzing_prompt(
        explanation: str, windows: Sequence[TaskWindow], noun: str = "neuron"
    ) -> str:
        """The fuzzing prompt: in which ``windows`` the marked tokens are where the unit fires.

        Args:
            explanation: Natural-language explanation to test literally against the marks.
            windows: Held-out text windows with highlighted token indices to judge.
            noun: Unit kind label used in prompt wording, such as ``neuron`` or ``head``.

        Returns:
            Prompt text with marked tokens wrapped in ``<< >>`` inside numbered windows.

        Examples:
            >>> w = TaskWindow(text="hi there", tokens=["hi", " there"], highlighted=[0])
            >>> "1. <<hi>> there" in ExplanationJudge.fuzzing_prompt("Fires on hi.", [w])
            True
        """
        texts = "\n".join(
            f"{n}. {_show(w.tokens, w.highlighted)}" for n, w in enumerate(windows, 1)
        )
        return (
            f"Explanation of the {noun}:\n\n{fence(explanation)}\n\n"
            f"In each text below, some tokens are marked {MARK_OPEN}like this{MARK_CLOSE}. In "
            f"some texts the marks are exactly the tokens where the {noun} fires; in the rest "
            f"they are on other tokens, or the {noun} doesn't fire in that text at all. List "
            f"the numbers of the texts whose marks are where the explanation says the {noun} "
            f"fires.\n\n{fence(texts)}"
        )

    def detect(
        self, explanation: str, windows: Sequence[TaskWindow], noun: str = "neuron"
    ) -> DetectionAnswer:
        """Ask the judge the detection question.

        Args:
            explanation: Natural-language explanation to evaluate on ``windows``.
            windows: Held-out text windows to classify as active or inactive.
            noun: Unit kind label used in prompt wording, such as ``neuron`` or ``head``.

        Returns:
            Structured detection answer listing 1-based active window numbers.
        """
        from openinterpretability.agents.jev import cut, is_jev_model, window_probabilities

        if is_jev_model(self.model):
            probs = window_probabilities(
                self.model, explanation, windows, kind="detection", noun=noun
            )
            return DetectionAnswer(active=cut(probs, "detection"), probabilities=probs)
        prompt = self.detection_prompt(explanation, windows, noun)
        return self.structured(DetectionAnswer, prompt)

    def fuzz(
        self, explanation: str, windows: Sequence[TaskWindow], noun: str = "neuron"
    ) -> FuzzingAnswer:
        """Ask the judge the fuzzing question.

        Args:
            explanation: Natural-language explanation to check against highlighted tokens.
            windows: Held-out text windows whose marked tokens are judged.
            noun: Unit kind label used in prompt wording, such as ``neuron`` or ``head``.

        Returns:
            Structured fuzzing answer listing 1-based window numbers with exact marks.
        """
        from openinterpretability.agents.jev import cut, is_jev_model, window_probabilities

        if is_jev_model(self.model):
            probs = window_probabilities(
                self.model, explanation, windows, kind="fuzzing", noun=noun
            )
            return FuzzingAnswer(correct=cut(probs, "fuzzing"), probabilities=probs)
        return self.structured(FuzzingAnswer, self.fuzzing_prompt(explanation, windows, noun))


def answered(numbers: Sequence[int], count: int, what: str) -> list[bool]:
    """Per-window yes/no from a judge's list of 1-based text numbers.

    Args:
        numbers: One-based window numbers chosen by the judge.
        count: Total number of windows in the task.
        what: Task name included in the error message when a number is out of range.

    Returns:
        Boolean list of length ``count`` marking each selected window as True.

    Raises:
        ValueError: When any number in ``numbers`` is outside ``1..count``.

    Examples:
        >>> answered([2, 1], 3, "detection")
        [True, True, False]
    """
    bad = sorted({n for n in numbers if not 1 <= n <= count})
    if bad:
        raise ValueError(f"{what} answer names texts {bad}, but there are only {count}")
    chosen = set(numbers)
    return [n in chosen for n in range(1, count + 1)]
