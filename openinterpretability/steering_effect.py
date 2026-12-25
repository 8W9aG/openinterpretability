"""The concept rate of the steering samples: how often each condition shows the effect (#10513).

#5070 records each steering condition's fluency, which is the cost of the clamp. This
module measures what the clamp buys. A judge reads the claimed ``output_effect`` and every
distinct continuation: baseline, ablated, clamped and control at each multiple, and
prompted. The texts are in one list, shuffled with a recorded seed, so the judge can't
tell which condition wrote a text. A text that two conditions share is judged once. The
key from each text to its conditions stays in the task, and never goes into the prompt.
The concept rate of a condition is the fraction of prompts whose text the judge names.
AxBench (#5053) compares steering methods on this rate against fluency. Reported, not
gated (#3209).
"""

from __future__ import annotations

import random

from pydantic import BaseModel, Field

from openinterpretability.agents.judge import answered
from openinterpretability.agents.steering_judge import EffectAnswer
from openinterpretability.core.analysis.steering import SteeringConceptRate, SteeringSamples

BASELINE, ABLATED, CLAMPED, CONTROL, PROMPTED = (
    "baseline",
    "ablated",
    "clamped",
    "control",
    "prompted",
)
"""The condition names in a task's key. A clamped or control key adds ``:<multiple index>``."""


class EffectText(BaseModel):
    """One distinct continuation, and the conditions that wrote it. The judge sees no key."""

    prompt: str
    continuation: str
    conditions: list[str] = Field(
        description="Each condition that wrote this text after this prompt, such as "
        "`baseline` or `clamped:1`."
    )


class SteeringEffectTask(BaseModel):
    """What ``open-interpretability steering-effect --emit-task`` writes."""

    slug: str
    output_effect: str
    seed: int
    multiples: list[float]
    prompts: list[str]
    texts: list[EffectText]


def _conditions(samples: SteeringSamples) -> list[tuple[str, str, str]]:
    """Return ``(prompt, condition, continuation)`` for every text in ``samples``.

    Args:
        samples: The steering samples.
    """
    rows = []
    for s in samples.samples:
        rows += [(s.prompt, BASELINE, s.baseline), (s.prompt, ABLATED, s.ablated)]
        rows += [(s.prompt, f"{CLAMPED}:{i}", t) for i, t in enumerate(s.clamped)]
        rows += [(s.prompt, f"{CONTROL}:{i}", t) for i, t in enumerate(s.control or [])]
        if s.prompted is not None:
            rows.append((s.prompt, PROMPTED, s.prompted))
    return rows


def effect_task(slug: str, effect: str, samples: SteeringSamples, seed: int) -> SteeringEffectTask:
    """Return the blinded task: every distinct text once, shuffled by ``seed``.

    Args:
        slug: The unit's slug, to check the task against its submission later.
        effect: The claimed output effect.
        samples: The steering samples to judge.
        seed: The seed of the shuffle.

    Returns:
        The task. Its texts are in shuffled order, and each holds its conditions.

    Example:
        >>> from openinterpretability.core.analysis.steering import SteeringSample as S
        >>> s = SteeringSamples(clamp_unit=1.0, multiples=[1.0], max_new_tokens=2,
        ...     samples=[S(prompt="The", baseline=" a", ablated=" a", clamped=[" b"])])
        >>> t = effect_task("u", "Writes b.", s, seed=0)
        >>> sorted((x.continuation, x.conditions) for x in t.texts)
        [(' a', ['baseline', 'ablated']), (' b', ['clamped:0'])]
    """
    texts: dict[tuple[str, str], EffectText] = {}
    for prompt, condition, continuation in _conditions(samples):
        new = EffectText(prompt=prompt, continuation=continuation, conditions=[])
        texts.setdefault((prompt, continuation), new).conditions.append(condition)
    ordered = list(texts.values())
    random.Random(seed).shuffle(ordered)
    return SteeringEffectTask(
        slug=slug,
        output_effect=effect,
        seed=seed,
        multiples=samples.multiples,
        prompts=[s.prompt for s in samples.samples],
        texts=ordered,
    )


def judge_texts(task: SteeringEffectTask) -> list[tuple[str, str]]:
    """Return the ``(prompt, continuation)`` pairs that the judge reads, in task order.

    Args:
        task: The blinded task.

    Returns:
        One pair per distinct text.

    Example:
        >>> t = EffectText(prompt="The", continuation=" b", conditions=["clamped:0"])
        >>> judge_texts(SteeringEffectTask(slug="u", output_effect="Writes b.", seed=0,
        ...     multiples=[1.0], prompts=["The"], texts=[t]))
        [('The', ' b')]
    """
    return [(t.prompt, t.continuation) for t in task.texts]


def concept_rate(
    task: SteeringEffectTask, answer: EffectAnswer, judge_model: str
) -> SteeringConceptRate:
    """Return each condition's concept rate from the judge's ``answer``.

    Args:
        task: The blinded task that the judge answered.
        answer: The numbers of the texts that the judge named.
        judge_model: The model that answered, to record.

    Returns:
        The rates, with ``None`` for a condition that has no texts. ``answered`` raises
        ``ValueError`` when ``answer`` names a text that the task does not have.

    Example:
        >>> a = EffectText(prompt="The", continuation=" a", conditions=["baseline", "ablated"])
        >>> b = EffectText(prompt="The", continuation=" b", conditions=["clamped:0"])
        >>> task = SteeringEffectTask(slug="u", output_effect="Writes b.", seed=0,
        ...     multiples=[1.0], prompts=["The"], texts=[a, b])
        >>> r = concept_rate(task, EffectAnswer(shown=[2]), "m")
        >>> r.baseline, r.clamped, r.control, r.prompted
        (0.0, [1.0], [None], None)
    """
    shown = answered(answer.shown, len(task.texts), "steering-effect")
    # A text that two conditions share counts once for each of them.
    by_condition: dict[str, list[bool]] = {}
    for n, text in enumerate(task.texts):
        for condition in text.conditions:
            by_condition.setdefault(condition, []).append(shown[n])
    # A condition with no texts is missing here, so its rate is None.
    rate = {condition: sum(yes) / len(yes) for condition, yes in by_condition.items()}.get
    n = range(len(task.multiples))
    return SteeringConceptRate(
        judge_model=judge_model,
        seed=task.seed,
        texts=len(task.texts),
        baseline=rate(BASELINE),
        ablated=rate(ABLATED),
        clamped=[rate(f"{CLAMPED}:{i}") for i in n],
        control=[rate(f"{CONTROL}:{i}") for i in n],
        prompted=rate(PROMPTED),
    )
