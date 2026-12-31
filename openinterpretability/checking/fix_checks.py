"""Checks of fix records in ``wiki/fixes/`` (issue #13182).

``check_registry`` runs these checks. Each record must validate as a
:class:`~openinterpretability.core.records.fix_records.FixRecord`. It must be at the path that its
model, fix id and stamp give. Its plan must be what
:func:`~openinterpretability.fix.frontier.choose` gives again from its stored points. So
the check re-derives the choice and runs no model. Its chosen patch must be in
``wiki/patches/``. A ``fixed`` record needs a patch whose verdict is ``fixed`` (#5220
§9.1). Only records (``.json``) and their signatures (``.json.sig``) belong in the folder.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from openinterpretability.core.records.explanation_records import FUTURE_SLACK
from openinterpretability.core.records.fix_records import FIXES_WIKI, FixRecord, record_path
from openinterpretability.fix.frontier import choose
from openinterpretability.patches.schema import PatchError
from openinterpretability.patches.store import PatchStore

SIGNATURE = ".json.sig"


def plan_problem(record: FixRecord) -> str | None:
    """What is wrong with the record's plan, or None when its points give it again.

    Args:
        record: The fix record.

    Returns:
        A one-line problem, or None.

    Examples:
        >>> from openinterpretability.core.records.fix_records import FixPlan, PlanPoint
        >>> pts = [PlanPoint(name="a", generality=0.9, interference=0.1)]
        >>> plan = FixPlan(points=pts, frontier=["a"], knee="a", floor=0.8, chosen="a")
        >>> plan_problem(FixRecord.model_construct(plan=plan)) is None
        True
        >>> plan_problem(FixRecord.model_construct(plan=plan.model_copy(update={"knee": None})))
        "the points give the knee 'a', not None"
    """
    plan = record.plan
    rows = [{"setting": p.name, "generality": p.generality, "interference": p.interference,
             "control": p.control} for p in plan.points]  # fmt: skip
    again = choose(rows, plan.floor)
    for key in ("frontier", "knee", "chosen"):
        if again[key] != getattr(plan, key):
            return f"the points give the {_noun(key)} {again[key]!r}, not {getattr(plan, key)!r}"
    return None


def _noun(key: str) -> str:
    """The word for a plan key in a problem's text.

    Args:
        key: ``frontier``, ``knee`` or ``chosen``.

    Examples:
        >>> _noun("chosen"), _noun("knee")
        ('choice', 'knee')
    """
    return "choice" if key == "chosen" else key


def patch_problem(wiki_dir: Path, record: FixRecord) -> str | None:
    """What is wrong with the record's chosen fix and its patch, or None.

    Args:
        wiki_dir: Root wiki directory that holds ``patches/``.
        record: The fix record.

    Returns:
        A one-line problem, or None.
    """
    chosen = record.chosen
    if chosen is not None and chosen.setting != record.plan.chosen:
        return f"the chosen fix is {chosen.setting!r}, but the plan chose {record.plan.chosen!r}"
    if chosen is None or chosen.patch_id is None:
        return "a fixed record needs a sealed patch" if record.status == "fixed" else None
    store = PatchStore(wiki_dir, f"{record.problem.model_name}@any")
    try:
        patch = store.get(chosen.patch_id)
    except PatchError as error:
        return f"its patch {chosen.patch_id[:12]} can't be read: {error}"
    if record.status == "fixed" and patch.verdict != "fixed":
        return f"it is fixed, but its patch {patch.id[:12]} is {patch.verdict}"
    return None


def check_fixes(wiki_dir: Path, report, scope: set[Path] | None = None) -> None:
    """Add a problem to ``report`` for each fix record that fails a check.

    Args:
        wiki_dir: Root wiki directory that holds ``fixes/``.
        report: Check report that collects every failure through ``report.add``.
        scope: Optional set of file paths to check. ``None`` checks every file.
    """
    root = wiki_dir / FIXES_WIKI
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_dir() or (scope is not None and path not in scope):
            continue
        if path.name.endswith(SIGNATURE):
            continue  # the check of signed records reads signatures (checks.py)
        if path.suffix != ".json":
            report.add(path, f"only fix records (.json) and signatures belong in {FIXES_WIKI}/")
            continue
        try:
            record = FixRecord.model_validate_json(path.read_bytes())
        except ValidationError as error:
            report.add(path, f"not a valid fix record: {error.errors()[0]['msg']}")
            continue
        if record_path(wiki_dir, record) != path:
            report.add(path, f"should be at {record_path(wiki_dir, record)}")
        # The site shows the newest version. A future stamp would stay newest (#5173).
        now = datetime.now(UTC)
        if record.written > now + FUTURE_SLACK:  # pragma: no mutate, equivalent: one instant
            report.add(path, f"it is stamped {record.stamp}, which is in the future")
        # Re-derive the choice from the stored points. No model runs here.
        for problem in (plan_problem(record), patch_problem(wiki_dir, record)):
            if problem:
                report.add(path, problem)
