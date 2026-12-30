"""Which capability scores the registry must have, and which of them are missing (#15061).

Every configured model needs a score on every benchmark. So does the chosen patch of every
fix whose newest version is ``fixed``. ``open-interpretability check`` fails while one is
missing, so a new model or a new fix can't land without its score.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from openinterpretability.capability.definitions import BENCHMARKS, CapabilityBenchmark
from openinterpretability.core.records.capability_records import (
    PATCH_ID_LENGTH,
    BenchmarkPin,
    Scores,
)
from openinterpretability.core.records.fix_records import FIXES_WIKI, FixRecord

Subject = tuple[str, str | None]  # a model, and a patch or None


def pin(benchmark: CapabilityBenchmark) -> BenchmarkPin:
    """The part of a benchmark's definition that its records keep.

    Args:
        benchmark: The benchmark.

    Returns:
        The pin.

    Examples:
        >>> pin(BENCHMARKS["lambada-openai"]).rule_id
        'last-word-top1-v1'
    """
    return BenchmarkPin(**{name: getattr(benchmark, name) for name in BenchmarkPin.model_fields})


def fixed_patches(wiki_dir: Path) -> list[Subject]:
    """The model and chosen patch of each fix whose newest version is ``fixed``.

    Args:
        wiki_dir: Root wiki directory that holds ``fixes/``.

    Returns:
        The patches, in the order of their fixes' folders.

    Examples:
        >>> fixed_patches(Path("no-such-wiki"))
        []
    """
    found = []
    for folder in sorted((wiki_dir / FIXES_WIKI).glob("*/*")):
        versions = []
        for path in folder.glob("*.json"):
            try:
                versions.append(FixRecord.model_validate_json(path.read_bytes()))
            except ValidationError:
                continue  # check_fixes reports it
        if not versions:
            continue
        fix = max(versions, key=lambda record: record.written)
        if fix.status == "fixed" and fix.chosen is not None and fix.chosen.patch_id:
            found.append((fix.problem.model_name, fix.chosen.patch_id))
    return found


def missing(
    scores: Scores, models: Iterable[str], patches: Iterable[Subject]
) -> list[tuple[str, str, str | None]]:
    """The scores that are not there: each with its benchmark, model and patch.

    A score counts only when it used the benchmark's present data and rule. A patch also needs
    a base model's score with the same settings, or the site has nothing to compare it with.

    Args:
        scores: The scores that exist.
        models: The configured models.
        patches: The model and the patch of each fix that needs a score.

    Returns:
        The missing scores, models first.

    Examples:
        >>> [name for name, _, _ in missing(Scores([]), ["org/m"], [])]
        ['lambada-openai', 'arc-easy', 'arc-easy-stop']
    """
    subjects = [*((m, None) for m in models), *patches]
    return [
        (name, model, patch_id)
        for name, benchmark in BENCHMARKS.items()
        for model, patch_id in subjects
        if not (
            scores.change(pin(benchmark), model, patch_id)
            if patch_id  # pragma: no mutate, equivalent: a score always has a change from itself
            else scores.newest(pin(benchmark), model)
        )
    ]


def command(benchmark: str, model: str, patch_id: str | None) -> str:
    """The command that measures one score.

    Args:
        benchmark: The benchmark's name.
        model: The model's name.
        patch_id: The patch, or None.

    Returns:
        The command line.

    Examples:
        >>> command("b", "org/m", "0123456789abcdef")
        'open-interpretability capability run --benchmark b --model org/m --patch 0123456789ab'
    """
    line = f"open-interpretability capability run --benchmark {benchmark} --model {model}"
    return f"{line} --patch {patch_id[:PATCH_ID_LENGTH]}" if patch_id else line
