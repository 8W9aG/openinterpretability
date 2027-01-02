"""Steering judge: says which steered continuations show a claimed output effect (#10513).

The judge reads the hypothesis's ``output_effect`` and a shuffled list of continuations,
each after its neutral prompt. It never sees which condition (baseline, ablated, clamped,
control or prompted) wrote a text. :mod:`openinterpretability.scans.steering_effect` builds the
list and turns the answer into a concept rate per condition.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from openinterpretability.agents.base import LLMAgent
from openinterpretability.core.fence import FENCE_RULE, fence


class EffectAnswer(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    shown: list[int] = Field(
        description="Numbers of the texts whose continuation shows the claimed effect. Leave "
        "out every other text."
    )


def _show(prompt: str, continuation: str) -> str:
    """Return one text as the judge sees it: the prompt, an arrow, then the continuation.

    Args:
        prompt: The neutral prompt.
        continuation: The model's continuation of ``prompt``.

    Example:
        >>> _show("The", " cat\\nsat")
        'The → cat⏎sat'
    """
    return f"{prompt} →{continuation}".replace("\n", "⏎")


class SteeringJudge(LLMAgent):
    """The judge: applies a claimed output effect to continuations, never seeing conditions."""

    role = "judge"
    system_prompt = (
        "You test whether short texts that a language model wrote show a claimed effect, such "
        "as the tokens, topic or style that the text is pushed toward. Each text is a short "
        "prompt, then an arrow (→), then the model's continuation. Judge only the "
        "continuation: many texts share the same neutral prompt. Apply the claimed effect "
        "literally, as written. Don't reward a text that is only on a related topic if the "
        "claimed effect isn't there. Line breaks are shown as ⏎. " + FENCE_RULE
    )

    @staticmethod
    def prompt(effect: str, texts: Sequence[tuple[str, str]]) -> str:
        """Return the judge's task: which of ``texts`` show ``effect``.

        Args:
            effect: The claimed output effect, applied literally.
            texts: ``(prompt, continuation)`` pairs, shown in numbered order.

        Returns:
            The task text, with the effect and the texts each in a fence.

        Example:
            >>> p = SteeringJudge.prompt("Writes French.", [("The", " chat")])
            >>> "1. The → chat" in p
            True
        """
        lines = "\n".join(f"{n}. {_show(p, c)}" for n, (p, c) in enumerate(texts, 1))
        return (
            f"Claimed effect on what the model writes:\n\n{fence(effect)}\n\n"
            "Any number of the texts below, possibly none or all, show this effect. List the "
            f"numbers of the texts whose continuation shows it.\n\n{fence(lines)}"
        )

    def judge(self, effect: str, texts: Sequence[tuple[str, str]]) -> EffectAnswer:
        """Ask the judge which of ``texts`` show ``effect``.

        Args:
            effect: The claimed output effect.
            texts: ``(prompt, continuation)`` pairs.

        Returns:
            The numbers of the texts that the judge names.
        """
        from openinterpretability.agents.jev import is_jev_model, judge_steering

        if is_jev_model(self.model):
            return EffectAnswer(shown=judge_steering(self.model, effect, texts))
        return self.structured(EffectAnswer, self.prompt(effect, texts))
