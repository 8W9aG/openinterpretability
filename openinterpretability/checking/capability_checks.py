"""Checks of capability scores in ``wiki/capability/`` (#15061).

``check_registry`` runs these checks. Each record must validate as a
:class:`~openinterpretability.core.records.capability_records.CapabilityScore`, which derives the
score and its interval again from the items' results. It must be at the path that its
benchmark, model, patch and stamp give, and use the pinned data of a benchmark that is
defined. Every configured model and every fix that is ``fixed`` must have a score. No model
runs here.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from openinterpretability.capability.definitions import BENCHMARKS
from openinterpretability.capability.needed import command, fixed_patches, missing, pin
from openinterpretability.checking.fix_checks import SIGNATURE
from openinterpretability.core.records.capability_records import (
    CAPABILITY_WIKI,
    CapabilityScore,
    load_scores,
    record_path,
)
from openinterpretability.core.records.explanation_records import FUTURE_SLACK
from openinterpretability.planning.planner import configured_models

DTYPE = "float32"  # of every score: half precision alone moves Pythia-70m by 4 points


def pin_problem(record: CapabilityScore) -> str | None:
    """What is wrong with the record's benchmark or precision, or None.

    A record of an earlier rule is still valid: its ``rule_id`` is not the present one.

    Args:
        record: The score.

    Returns:
        A one-line problem, or None.

    Examples:
        >>> used = pin(BENCHMARKS["lambada-openai"]).model_copy(update={"name": "other"})
        >>> pin_problem(CapabilityScore.model_construct(benchmark=used))
        "no capability benchmark is named 'other'"
    """
    used = record.benchmark
    if used.name not in BENCHMARKS:
        return f"no capability benchmark is named {used.name!r}"
    want = pin(BENCHMARKS[used.name])
    if used.rule_id == want.rule_id and used != want:
        return f"its data or its rule is not what {used.name} pins for {used.rule_id}"
    if record.environment.dtype != DTYPE:
        return f"it ran in {record.environment.dtype}, not in {DTYPE}"
    return None


def check_capability(wiki_dir: Path, report, scope: set[Path] | None = None) -> None:
    """Add a problem to ``report`` for each bad or missing capability score.

    A missing score is a problem in every run, not only when ``scope`` holds a score. The
    change that needs a score adds a model or a fix, not a score. A wiki with no
    ``capability/`` is left alone.

    Args:
        wiki_dir: Root wiki directory that holds ``capability/``.
        report: Check report that collects every failure through ``report.add``.
        scope: Optional set of file paths to check. ``None`` checks every file.

    Examples:
        >>> check_capability(Path("no-such-wiki"), report=None)  # no folder, so no problem
    """
    root = wiki_dir / CAPABILITY_WIKI
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_dir() or (scope is not None and path not in scope):
            continue
        if path.name.endswith(SIGNATURE):
            continue  # the check of signed records reads signatures (checks.py)
        if path.suffix != ".json":
            report.add(path, f"only scores (.json) and signatures belong in {CAPABILITY_WIKI}/")
            continue
        try:
            record = CapabilityScore.model_validate_json(path.read_bytes())
        except ValidationError as error:
            report.add(path, f"not a valid capability score: {error.errors()[0]['msg']}")
            continue
        if record_path(wiki_dir, record) != path:
            report.add(path, f"should be at {record_path(wiki_dir, record)}")
        # The site shows the newest score. A future stamp would stay newest (#5173).
        now = datetime.now(UTC)
        if record.written > now + FUTURE_SLACK:  # pragma: no mutate, equivalent: one instant
            report.add(path, f"it is stamped {path.stem}, which is in the future")
        if problem := pin_problem(record):
            report.add(path, problem)
    needs = missing(load_scores(wiki_dir), configured_models(), fixed_patches(wiki_dir))
    for benchmark, model, patch_id in needs:
        what = f"{model} with patch {patch_id[:12]}" if patch_id else model
        fix = command(benchmark, model, patch_id)
        report.add(root, f"{what} has no score on {benchmark}: run {fix}")
