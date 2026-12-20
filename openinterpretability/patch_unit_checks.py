"""Checks of the patch unit summaries in ``wiki/patch-units/`` (#15079).

``check_registry`` runs these checks. Each summary must validate, belong to a stored patch,
be at that patch's path, and hold an entry for each weight edit whose units can be found.
Each stored patch must have a summary. No tensor is read here.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from openinterpretability.core.patch_units import PATCH_UNITS_WIKI, PatchUnits, units_path
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import PatchError
from openinterpretability.patches.store import PatchStore, patches_dir
from openinterpretability.patches.units import resolvable


def units_problem(wiki_dir: Path, path: Path) -> str | None:
    """What is wrong with the summary at ``path``, or None.

    Args:
        wiki_dir: Root wiki directory.
        path: A file under ``patch-units/``.

    Returns:
        A one-line problem, or None.

    Examples:
        >>> units_problem(Path("wiki"), Path("wiki/patch-units/notes.txt"))
        'not at patch-units/<model slug>/<patch id>.json'
    """
    if path.suffix != ".json" or path.parent.parent != wiki_dir / PATCH_UNITS_WIKI:
        return f"not at {PATCH_UNITS_WIKI}/<model slug>/<patch id>.json"
    try:
        found = PatchUnits.model_validate_json(path.read_bytes())
    except ValidationError as error:
        return f"not a valid unit summary: {error.errors()[0]['msg']}"
    if found.patch != path.stem:
        return f"it is the summary of patch {found.patch[:12]}"
    store = PatchStore(wiki_dir, f"{path.parent.name}@any")
    if not store.path(found.patch).exists():
        return "its patch is not in the store"
    try:
        ops = replay(found.patch, store.get)
    except PatchError as error:
        return f"its patch can't be replayed: {error}"
    if [entry.op for entry in found.ops] != [ref for ref, op in ops if resolvable(op)]:
        return "it does not cover the weight edits of its patch"
    return None


def check_patch_units(wiki_dir: Path, report, scope: set[Path] | None = None) -> None:
    """Add a problem to ``report`` for each bad or missing summary.

    A wiki with no ``patch-units/`` is left alone. A missing summary is a problem in every
    run, because the change that needs one adds a patch, not a summary.

    Args:
        wiki_dir: Root wiki directory.
        report: Check report that collects every failure through ``report.add``.
        scope: Optional set of file paths to check. ``None`` checks every file.

    Examples:
        >>> check_patch_units(Path("no-such-wiki"), report=None)  # no folder, so no problem
    """
    root = wiki_dir / PATCH_UNITS_WIKI
    if not root.exists():
        return
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if scope is None or path in scope:
            if problem := units_problem(wiki_dir, path):
                report.add(path, problem)
    for path in sorted(patches_dir(wiki_dir).glob("*/*.json")):
        slug = path.parent.name
        if not units_path(wiki_dir, slug, path.stem).exists():
            model = slug.replace("--", "/")
            report.add(path, "no summary of the units it changes: run open-interpretability "
                             f"patch units {path.stem[:12]} --model {model}")  # fmt: skip
