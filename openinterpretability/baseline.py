"""The Patchscope readout as a blind proposer baseline.

The command is `open-interpretability patchscope-baseline`.

Does the model's own, example-free description of a unit's output direction explain the
unit as well as the agent's hypothesis? One reading per unit is turned into an
explanation by a rule fixed before any baseline was scored:

* the ``category`` prompt, at the lowest layer read (layer 2, or the unit's own if
  earlier), at ``BASELINE_SCALE``;
* wrapped as ``TEMPLATE``.

The baseline is then scored on the same held-out windows as the agent's explanation.
The record stores those windows with their labels, so the two scores are paired and
nothing is measured again. Detection and fuzzing need a judge. A pair counts only when
the same judge model answered both. The embedding score needs none. The units looked at while
choosing the prompts and the rule (``DEV_SLUGS``) are reported apart.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean

from pydantic import BaseModel

from openinterpretability.core.analysis.explanation import ExplanationScores
from openinterpretability.core.analysis.patchscope import PatchscopeReading, PatchscopeReadout

BASELINE_PROMPT = "category"
BASELINE_SCALE = 2.0
TEMPLATE = 'Fires on tokens related to "{}".'
# Poles whose readouts were inspected while choosing the prompts, layers and scale.
DEV_SLUGS = frozenset(
    f"Qwen--Qwen2.5-0.5B/{unit}"
    for unit in (
        "L0/N788-positive",
        "L3/N3738-negative",
        "L5/N2106-positive",
        "L5/N2131-negative",
        "L5/N4579-negative",
        "L14/N2611-positive",
        "L17/N4749-negative",
        "L22/N1058-negative",
        "L22/N2686-positive",
    )
)
METRICS = ("detection", "fuzzing", "embedding")


def blind_reading(readout: PatchscopeReadout) -> PatchscopeReading | None:
    """The one reading the baseline uses, by the fixed rule; ``None`` if it wasn't read.

    Args:
        readout: Patchscope readout to select the baseline reading from.

    Returns:
        The reading, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> read = SimpleNamespace(prompt="category", layer=2, scale=2.0, text="months")
        >>> blind_reading(SimpleNamespace(readings=[read])).text
        'months'
    """
    readings = [r for r in readout.readings if r.prompt == BASELINE_PROMPT]
    if not readings:
        return None
    lowest = min(r.layer for r in readings)
    return next((r for r in readings if r.layer == lowest and r.scale == BASELINE_SCALE), None)


def blind_explanation(readout: PatchscopeReadout) -> str | None:
    """The baseline explanation for ``readout``: its blind reading in ``TEMPLATE``, or ``None``.

    Args:
        readout: Patchscope readout whose baseline reading becomes the explanation.

    Returns:
        The explanation, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> read = SimpleNamespace(prompt="category", layer=2, scale=2.0, text="months")
        >>> blind_explanation(SimpleNamespace(readings=[read]))
        'Fires on tokens related to "months".'
    """
    reading = blind_reading(readout)
    return TEMPLATE.format(reading.text) if reading and reading.text else None


def _swap_windows(windows, answers, sims=None):
    """Copy each window with replacement judge answers and embedding similarities.

    Args:
        windows: Scored window objects whose true labels stay unchanged.
        answers: Judge predictions aligned with ``windows``, or ``None`` to clear them.
        sims: Embedding similarities aligned with ``windows``, or ``None`` to clear them.
    """
    return [
        w.model_copy(
            update={
                "judged": None if answers is None else answers[i],
                "similarity": None if sims is None else sims[i],
            }
        )
        for i, w in enumerate(windows)
    ]


def rescored(
    scores: ExplanationScores,
    explanation: str,
    *,
    judge_model: str | None = None,
    detection: Sequence[bool] | None = None,
    fuzzing: Sequence[bool] | None = None,
    similarities: Sequence[float] | None = None,
) -> ExplanationScores:
    """Score another explanation on the windows and labels of ``scores``.

    The result is what that explanation scores on the same held-out text. Answers not
    given are left unjudged.

    Args:
        scores: Existing explanation scores providing the held-out windows and labels.
        explanation: Replacement explanation text to score on those windows.
        judge_model: Identifier of the judge model that produced the answers, or ``None``.
        detection: Judge predictions for ``scores.detection_windows``, or ``None``.
        fuzzing: Judge predictions for ``scores.fuzzing_windows``, or ``None``.
        similarities: Embedding similarities for ``scores.detection_windows``, or ``None``.

    Returns:
        The scores of ``explanation``.

    Raises:
        ValueError: The number of answers is not the number of windows.

    Examples:
        >>> from types import SimpleNamespace
        >>> scores = SimpleNamespace(detection_windows=["in May"])
        >>> rescored(scores, "Fires on months.", detection=[True, False])
        Traceback (most recent call last):
        ValueError: one detection answer per window
    """
    from openinterpretability.harness.scoring.explanation_scores import finalize_scores

    if detection is not None and len(detection) != len(scores.detection_windows):
        raise ValueError("one detection answer per window")
    if fuzzing is not None and len(fuzzing) != len(scores.fuzzing_windows):
        raise ValueError("one fuzzing answer per window")
    return finalize_scores(
        scores.model_copy(
            update={
                "explanation": explanation,
                "judge_model": judge_model,
                "detection_windows": _swap_windows(
                    scores.detection_windows, detection, similarities
                ),
                "fuzzing_windows": _swap_windows(scores.fuzzing_windows, fuzzing),
            }
        )
    )


def metric(scores: ExplanationScores | None, name: str) -> float | None:
    """One metric of ``scores`` (a judge's balanced accuracy, or embedding AUROC), or ``None``.

    Args:
        scores: Explanation scores to read a metric from, or ``None``.
        name: Metric key: ``"embedding"`` for AUROC, or a judged metric field name.

    Returns:
        The metric's value, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> scores = SimpleNamespace(embedding_auroc=0.7, detection=None)
        >>> metric(scores, "embedding"), metric(scores, "detection"), metric(None, "fuzzing")
        (0.7, None, None)
    """
    if scores is None:
        return None
    if name == "embedding":
        return scores.embedding_auroc
    judged = getattr(scores, name)
    return None if judged is None else judged.balanced_accuracy


class BaselineRow(BaseModel):
    """One experiment's agent explanation against the baseline, on the same windows."""

    experiment_id: str
    slug: str
    status: str
    selection: str | None
    dev: bool
    reading: str
    agent_explanation: str
    baseline_explanation: str | None
    judge_model: str | None
    baseline_judge_model: str | None = None
    detection_answer: list[int] | None = None
    fuzzing_answer: list[int] | None = None
    agent: dict[str, float | None]
    baseline: dict[str, float | None]


def sign_test(differences: Sequence[float]) -> float | None:
    """Two-sided exact sign test that baseline − agent is as often > 0 as < 0 (ties out).

    Args:
        differences: Paired ``baseline - agent`` score differences; zeros are excluded.

    Returns:
        The p-value, or ``None`` when every difference is zero.

    Examples:
        >>> sign_test([0.1, 0.2, 0.3, 0.0])
        0.25
        >>> sign_test([0.0]) is None
        True
    """
    up = sum(d > 0 for d in differences)
    n = up + sum(d < 0 for d in differences)
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(min(up, n - up) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarise(rows: Sequence[BaselineRow], name: str) -> dict | None:
    """Paired comparison on ``name`` over the rows where both explanations have a score.

    Args:
        rows: Experiment comparison rows to aggregate.
        name: Metric key to compare across rows where both explanations have scores.

    Returns:
        The comparison's numbers by name, or ``None`` with no such row.

    Examples:
        >>> from types import SimpleNamespace
        >>> row = SimpleNamespace(agent={"detection": 0.75}, baseline={"detection": 0.5})
        >>> found = summarise([row], "detection")
        >>> found["n"], found["difference"]
        (1, -0.25)
    """
    pairs = [(r.agent[name], r.baseline[name]) for r in rows]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return None
    diffs = [b - a for a, b in pairs]
    return {
        "n": len(pairs),
        "agent": mean(a for a, _ in pairs),
        "baseline": mean(b for _, b in pairs),
        "difference": mean(diffs),
        "baseline_at_least_agent": sum(d >= 0 for d in diffs) / len(diffs),
        "sign_test_p": sign_test(diffs),
    }


def report(rows: Sequence[BaselineRow]) -> str:
    """Return the comparison as a Markdown page.

    The page gives the rule and the readings. It also gives every metric over held-out
    experiments, over randomly selected and VERIFIED units, and over the dev set.

    Args:
        rows: Experiment comparison rows to summarize into the Markdown report.

    Returns:
        The page's text.

    Examples:
        >>> report([]).splitlines()[0]
        '# Patchscope readout as a blind proposer baseline'
    """
    from collections import Counter

    readings = Counter(r.reading for r in rows)
    # Count rows with a baseline judge to report how many experiments share a judge pair.
    judged = sum(r.baseline_judge_model is not None for r in rows)
    intro = (
        f"Each unit's readout becomes one explanation by a rule fixed before scoring: the "
        f"`{BASELINE_PROMPT}` prompt at the lowest layer read, at ×{BASELINE_SCALE:g} the "
        f"replaced norm, as `{TEMPLATE.format('<reading>')}`. It is scored on the same "
        f"held-out windows as the agent's explanation. Detection and fuzzing pair only "
        f"experiments whose agent explanation was judged by the same model as the baseline's "
        f"({judged} of {len(rows)}). Embedding uses the record's own encoder. The sign test "
        f"counts experiments, and a unit with several experiments counts more than once."
    )
    common = ", ".join(f"{text!r} ×{n}" for text, n in readings.most_common(10))
    after = [
        f"{len(readings)} distinct readings over {len(rows)} experiments. The most common: "
        f"{common}."
    ]
    return paired_report(
        rows,
        title="Patchscope readout as a blind proposer baseline",
        generated_by="`open-interpretability patchscope-baseline`",
        method="`openinterpretability/baseline.py` and docs/PROTOCOL.md §4",
        intro=intro,
        after=after,
    )


def paired_report(
    rows: Sequence[BaselineRow],
    *,
    title: str,
    generated_by: str,
    method: str,
    intro: str,
    after: Sequence[str] = (),
) -> str:
    """Return a Markdown page: ``intro``, the paired table of every metric, then ``after``.

    The table compares the agent and the baseline over held-out experiments, over
    randomly selected and VERIFIED units, and over the dev set. Groups and metrics with
    no pairs are left out.

    Args:
        rows: Experiment comparison rows to group and tabulate.
        title: Top-level Markdown heading for the report page.
        generated_by: Command string naming the generator that wrote the page.
        method: Source module and protocol reference for the comparison method.
        intro: Introductory paragraph placed above the paired metrics table.
        after: Optional trailing paragraphs appended below the table.

    Returns:
        The page's text.

    Examples:
        >>> page = paired_report([], title="A baseline", generated_by="a command",
        ...     method="a module", intro="The rule.")
        >>> page.splitlines()[:3]
        ['# A baseline', '', 'Generated by a command. Do not edit. Method: a module.']
    """
    lines = [
        f"# {title}",
        "",
        f"Generated by {generated_by}. Do not edit. Method: {method}.",
        "",
        intro,
        "",
        "| Group | Metric | n | Agent | Baseline | Baseline − agent | Baseline ≥ agent "
        "| Sign test p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [_metric_row(label, g, name) for label, g in _groups(rows) for name in METRICS]
    lines = [line for line in lines if line is not None]
    if after:
        lines += ["", *after]
    return "\n".join(lines) + "\n"


def _groups(rows: Sequence[BaselineRow]) -> list[tuple[str, list[BaselineRow]]]:
    """Partition comparison rows into the four reported experiment subsets.

    Args:
        rows: Experiment comparison rows to partition into reporting groups.
    """
    return [
        ("Held-out experiments", [r for r in rows if not r.dev]),
        (
            "Held-out, randomly selected units",
            [r for r in rows if not r.dev and r.selection == "random"],
        ),
        ("Held-out, VERIFIED", [r for r in rows if not r.dev and r.status == "VERIFIED"]),
        ("Dev set (inspected while choosing the rule)", [r for r in rows if r.dev]),
    ]


def _metric_row(label: str, group: Sequence[BaselineRow], name: str) -> str | None:
    """One table row comparing the agent and the baseline on ``name``; ``None`` if unpaired.

    Args:
        label: Display name for the row's experiment group.
        group: Comparison rows belonging to that group.
        name: Metric key to summarize for the table row.
    """
    s = summarise(group, name)
    if s is None:
        return None
    p = "—" if s["sign_test_p"] is None else f"{s['sign_test_p']:.2g}"
    return (
        f"| {label} | {name} | {s['n']} | {s['agent']:.2f} | {s['baseline']:.2f} | "
        f"{s['difference']:+.2f} | {s['baseline_at_least_agent']:.0%} | {p} |"
    )
