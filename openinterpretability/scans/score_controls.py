"""Control explanations for ``open-interpretability score --controls``.

A detection or fuzzing score can be high for reasons that have nothing to do with the
explanation. The held-out windows can have structure that a judge picks up without it,
for example when active windows are longer or have more code. "Scoring Explanations
Without Reading Them" (arXiv 2610.37676) reports such shortcuts. So the same windows
are judged twice more:

- ``empty``: with no explanation.
- ``other_unit``: with the explanation of another unit of the same model, drawn with the
  task's seed. A VERIFIED explanation is drawn when one exists, so the control is a real,
  specific claim about a different unit.
- ``broad``: with ``BROAD_DECOY``, one wide claim that many windows match on both sides.
  A judge that guesses from the windows marks many of them, so this control shows the
  guess. A narrow other-unit claim often matches no window, so it can't show it (#3796).

The gap between the real score and each control is the part of the score that the
explanation earns. The controls are reported, not gated (docs/PROTOCOL.md §4).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel

from openinterpretability.core.analysis.explanation import ControlScore, ExplanationScores
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir

KINDS = ("detection", "fuzzing")

# The explanation of the ``broad`` control: true of many windows, active or not.
BROAD_DECOY = "Fires on numbers and digits."


class ControlTask(BaseModel):
    """One control explanation, as ``open-interpretability score --emit-task`` writes it."""

    kind: str
    explanation: str
    source_slug: str | None = None


def other_unit_explanation(slug: str, seed: int, wiki_dir: Path = DEFAULT_WIKI_DIR):
    """Draw another unit's explanation from the same model: ``(slug, explanation)``.

    Draws among VERIFIED explanations when the model has any, else among all of them.
    Returns ``None`` when no other unit of the model has a record.

    Args:
        slug: Unit slug to exclude and derive the draw seed from.
        seed: Random seed for choosing the decoy unit.
        wiki_dir: Wiki root directory holding experiment records.

    Returns:
        The other unit's slug and its explanation, or ``None``.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> unit = experiments_dir(tmp) / "m" / "L0" / "N2-positive"
        >>> unit.mkdir(parents=True)
        >>> record = {"submission": {"natural_language_explanation": "Fires on months."}}
        >>> _ = (unit / "1.json").write_text(json.dumps(record))
        >>> other_unit_explanation("m/L0/N1-positive", 0, tmp)
        ('m/L0/N2-positive', 'Fires on months.')
    """
    model_dir = experiments_dir(Path(wiki_dir)) / slug.split("/", 1)[0]
    latest: dict[str, tuple[str, bool]] = {}
    for path in sorted(model_dir.rglob("*.json")):  # sorted by time within a unit
        unit = path.parent.relative_to(experiments_dir(Path(wiki_dir))).as_posix()
        if unit == slug:
            continue
        record = json.loads(path.read_text())
        verdict = record.get("verdict") or {}
        explanation = record["submission"]["natural_language_explanation"]
        latest[unit] = (explanation, verdict.get("status") == "VERIFIED")
    pool = sorted(u for u, (_, ok) in latest.items() if ok) or sorted(latest)
    if not pool:
        return None
    # The slug joins the seed, so units scored with one seed don't all draw the same decoy.
    unit = random.Random(f"{seed}:{slug}").choice(pool)
    return unit, latest[unit][0]


def control_tasks(slug: str, seed: int, wiki_dir: Path = DEFAULT_WIKI_DIR) -> list[ControlTask]:
    """The controls for one unit: ``empty``, ``other_unit`` when one exists, and ``broad``.

    Args:
        slug: Unit slug to build control tasks for.
        seed: Random seed for choosing the ``other_unit`` decoy.
        wiki_dir: Wiki root directory holding experiment records.

    Returns:
        The control tasks, in that order.

    Examples:
        With no other unit in the registry, two controls are left:

        >>> controls = control_tasks("m/L0/N1-positive", 0, getfixture("tmp_path"))
        >>> [control.kind for control in controls]
        ['empty', 'broad']
    """
    controls = [ControlTask(kind="empty", explanation="")]
    other = other_unit_explanation(slug, seed, wiki_dir)
    if other is not None:
        controls.append(ControlTask(kind="other_unit", explanation=other[1], source_slug=other[0]))
    controls.append(ControlTask(kind="broad", explanation=BROAD_DECOY))
    return controls


def prompt_path(task_path: Path, control: ControlTask, kind: str) -> Path:
    """Where ``--emit-task`` writes a control's judge prompt, next to the task.

    Args:
        task_path: Path of the main score task file.
        control: Control task whose prompt path to build.
        kind: Scoring kind, ``"detection"`` or ``"fuzzing"``.

    Returns:
        The prompt's path.

    Examples:
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> prompt_path(Path("score.task.json"), empty, "detection").name
        'score.control-empty.detection.prompt.md'
    """
    return task_path.with_name(
        task_path.name.split(".")[0] + f".control-{control.kind}.{kind}.prompt.md"
    )


def answer_path(task_path: Path, control: ControlTask, kind: str) -> Path:
    """Where the judge writes its answer to a control's prompt.

    Args:
        task_path: Path of the main score task file.
        control: Control task whose answer path to build.
        kind: Scoring kind, ``"detection"`` or ``"fuzzing"``.

    Returns:
        The answer's path.

    Examples:
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> answer_path(Path("score.task.json"), empty, "fuzzing").name
        'score.control-empty.fuzzing.json'
    """
    return task_path.with_name(
        task_path.name.split(".")[0] + f".control-{control.kind}.{kind}.json"
    )


def unscored(control: ControlTask, detection: list[bool], fuzzing: list[bool]) -> ControlScore:
    """A control with the judge's answers.

    ``finalize_scores`` adds its scores.

    Args:
        control: Control task that the judge answered.
        detection: Per-window detection flags from the judge.
        fuzzing: Per-window fuzzing flags from the judge.

    Returns:
        The control with its answers, and no scores.

    Examples:
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> unscored(empty, [True, False], []).detection_judged
        [True, False]
    """
    return ControlScore(
        kind=control.kind,
        explanation=control.explanation,
        source_slug=control.source_slug,
        detection_judged=detection,
        fuzzing_judged=fuzzing,
    )


def gap_summary(scores: ExplanationScores) -> str:
    """One line per control: the real score minus the control's, for each kind.

    Args:
        scores: Explanation scores holding real and control results.

    Returns:
        The lines as one text, empty when ``scores`` has no controls.

    Examples:
        >>> from types import SimpleNamespace
        >>> control = SimpleNamespace(kind="empty", source_slug=None, fuzzing=None,
        ...     detection=SimpleNamespace(balanced_accuracy=0.5))
        >>> scores = SimpleNamespace(controls=[control], fuzzing=None,
        ...     detection=SimpleNamespace(balanced_accuracy=0.9))
        >>> gap_summary(scores)
        'Control empty: detection 0.50 (gap +0.40)'
    """
    lines = []
    for c in scores.controls:
        parts = []
        for kind in KINDS:
            real, ctrl = getattr(scores, kind), getattr(c, kind)
            if real is not None and ctrl is not None:
                gap = real.balanced_accuracy - ctrl.balanced_accuracy
                parts.append(f"{kind} {ctrl.balanced_accuracy:.2f} (gap {gap:+.2f})")
        source = f" from {c.source_slug}" if c.source_slug else ""
        lines.append(f"Control {c.kind}{source}: " + (", ".join(parts) or "not judged"))
    return "\n".join(lines)


def write_prompts(task, task_path: Path, noun: str) -> None:
    """Write a judge prompt for each control and kind, next to the task.

    Args:
        task: Score task containing controls and evaluation windows.
        task_path: Path of the main score task file.
        noun: Singular unit noun to insert into judge prompts.

    Examples:
        >>> from types import SimpleNamespace
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> from openinterpretability.agents.judge import TaskWindow
        >>> windows = [TaskWindow(text="in May", tokens=["in", " May"])]
        >>> task = SimpleNamespace(controls=[empty], detection=windows, fuzzing=[])
        >>> tmp = getfixture("tmp_path")
        >>> write_prompts(task, tmp / "score.task.json", "neuron")
        >>> [path.name for path in tmp.iterdir()]
        ['score.control-empty.detection.prompt.md']
    """
    from openinterpretability.agents.judge import DetectionAnswer, ExplanationJudge, FuzzingAnswer

    models = {"detection": DetectionAnswer, "fuzzing": FuzzingAnswer}
    builders = {
        "detection": ExplanationJudge.detection_prompt,
        "fuzzing": ExplanationJudge.fuzzing_prompt,
    }
    for control in task.controls:
        for kind in KINDS:
            windows = getattr(task, kind)
            if not windows:
                continue
            text = builders[kind](control.explanation, windows, noun)
            answer = answer_path(task_path, control, kind)
            rendered = ExplanationJudge.render_prompt(models[kind], text, answer)
            prompt_path(task_path, control, kind).write_text(rendered)


def read_answers(task, task_path: Path) -> list[ControlScore]:
    """Read the judge's answers to each control's prompts (step two of ``--emit-task``).

    Args:
        task: Score task containing controls and evaluation windows.
        task_path: Path of the main score task file.

    Returns:
        Each control with its answers, in the order of ``task.controls``.

    Examples:
        >>> from types import SimpleNamespace
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> from openinterpretability.agents.judge import TaskWindow
        >>> windows = [TaskWindow(text="in May", tokens=["in", " May"])]
        >>> task = SimpleNamespace(controls=[empty], detection=windows, fuzzing=[])
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "score.control-empty.detection.json").write_text('{"active": []}')
        >>> [c.detection_judged for c in read_answers(task, tmp / "score.task.json")]
        [[False]]
    """
    from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer, answered

    out = []
    for control in task.controls:
        judged = {}
        for kind, model, field in (
            ("detection", DetectionAnswer, "active"),
            ("fuzzing", FuzzingAnswer, "correct"),
        ):
            windows = getattr(task, kind)
            if not windows:
                judged[kind] = []
                continue
            answer = model.model_validate_json(answer_path(task_path, control, kind).read_text())
            judged[kind] = answered(getattr(answer, field), len(windows), f"{control.kind} {kind}")
        out.append(unscored(control, judged["detection"], judged["fuzzing"]))
    return out


def judge_controls(judge, task, noun: str) -> list[ControlScore]:
    """Ask an LLM judge each control's questions (the one-step ``open-interpretability score``).

    Args:
        judge: Judge client that scores detection and fuzzing windows.
        task: Score task containing controls and evaluation windows.
        noun: Singular unit noun for judge prompts.

    Returns:
        Each control with its answers, in the order of ``task.controls``.

    Examples:
        >>> from types import SimpleNamespace
        >>> empty = ControlTask(kind="empty", explanation="")
        >>> from openinterpretability.agents.judge import TaskWindow
        >>> windows = [TaskWindow(text="in May", tokens=["in", " May"])]
        >>> task = SimpleNamespace(controls=[empty], detection=windows, fuzzing=[])
        >>> judge = SimpleNamespace(detect=lambda *asked: SimpleNamespace(active=[]))
        >>> [c.detection_judged for c in judge_controls(judge, task, "neuron")]
        [[False]]
    """
    from openinterpretability.agents.judge import answered

    out = []
    for control in task.controls:
        det = judge.detect(control.explanation, task.detection, noun)
        fuz = judge.fuzz(control.explanation, task.fuzzing, noun) if task.fuzzing else None
        out.append(
            unscored(
                control,
                answered(det.active, len(task.detection), "detection"),
                answered(fuz.correct, len(task.fuzzing), "fuzzing") if fuz else [],
            )
        )
    return out
