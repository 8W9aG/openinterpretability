"""Write a fix plan's draft fix record, and seal its chosen patch (#13182).

``open-interpretability fix record`` and the end of ``fix plan`` call :func:`write_fix`.
It reads the plan's folder: ``summary.json`` (the points, frontier, knee and choice) and
the chosen fit's draft. It seals that draft into ``wiki/patches/``, with its interference
summary as evidence. It looks up the best explanation of each train prompt
(#5220 §9.6). Then it writes a signed fix record in ``draft`` status
(:mod:`openinterpretability.core.fix_records`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from openinterpretability.core.explanation_records import best, load_all
from openinterpretability.core.fix_records import (
    ChosenFix,
    Failure,
    FixPlan,
    FixProblem,
    FixRecord,
    PatchedOutput,
    PlanPoint,
    PromptEvidence,
    now,
    record_path,
)
from openinterpretability.core.identifiers import model_slug
from openinterpretability.fix.family import Family, read_family
from openinterpretability.patches.schema import ENCODING, Patch, PatchError
from openinterpretability.patches.store import PatchStore


def evidence(wiki_dir: Path, model_name: str, prompts: list[str]) -> list[PromptEvidence]:
    """Each prompt, with its best explanation record and that record's coverage.

    The explanation of a prompt at any position counts. The best is the one with the
    highest prompt coverage (:func:`~openinterpretability.core.explanation_records.best`).

    Args:
        wiki_dir: Root wiki directory that holds ``explanations/``.
        model_name: The base model.
        prompts: The prompts that the fix trained on.

    Returns:
        One entry for each prompt, in order.

    Examples:
        >>> evidence(Path("no-such-wiki"), "org/m", ["p"])
        [PromptEvidence(prompt='p', explanation=None, coverage=None)]
    """
    found: dict[str, list] = {}
    for (slug, pid), pairs in load_all(wiki_dir).items():
        if slug == model_slug(model_name):
            for _, rec in pairs:
                found.setdefault(rec.prompt, []).append((pid, rec))
    out = []
    for prompt in prompts:
        pairs = found.get(prompt, [])
        top = best([rec for _, rec in pairs])
        if top is None:
            out.append(PromptEvidence(prompt=prompt))
            continue
        pid = next(p for p, rec in pairs if rec is top)
        out.append(PromptEvidence(prompt=prompt, explanation=f"{pid}/{top.id}",
                                  coverage=top.prompt_coverage))  # fmt: skip
    return out


def seal_chosen(wiki_dir: Path, draft: Path, interference: dict | None, sign: bool) -> str:
    """Seal the chosen draft into the patch store, with its interference summary.

    Args:
        wiki_dir: Root wiki directory that holds ``patches/``.
        draft: The chosen fit's draft file.
        interference: The summary of its interference report, or None.
        sign: Whether to sign the patch record.

    Returns:
        The sealed patch's id.
    """
    # Python reads and writes UTF-8 by default on every platform here (PEP 538, 540).
    text = draft.read_text(encoding=ENCODING)  # pragma: no mutate, equivalent: see above
    patch = Patch.model_validate_json(text)
    found = dict(patch.evidence)
    if interference is not None:
        found["interference"] = interference
    sealed = patch.model_copy(update={"evidence": found}).sealed()
    PatchStore(wiki_dir, sealed.base).write(sealed, sign=sign)
    return sealed.id


def plan_of(summary: dict) -> FixPlan:
    """The fix plan of a plan's summary.

    Args:
        summary: ``summary.json`` of a fix plan, as ``fix.frontier.choose`` gives it.

    Returns:
        The plan.

    Examples:
        >>> s = {"points": [{"name": "a", "generality": 0.9, "interference": 0.1,
        ...                  "control": False}], "frontier": ["a"], "knee": "a",
        ...      "floor": 0.8, "chosen": "a", "chosen_draft": None}
        >>> plan_of(s).chosen
        'a'
    """
    return FixPlan(points=[PlanPoint(**p) for p in summary["points"]],
                   frontier=summary["frontier"], knee=summary["knee"], floor=summary["floor"],
                   chosen=summary["chosen"])  # fmt: skip


def problem_of(family_path: Path, family: Family, model_name: str, revision: str) -> FixProblem:
    """The problem: the model, the family file with its hash, and its first train failure.

    Args:
        family_path: The family file.
        family: The family read from it.
        model_name: The base model.
        revision: The base model's revision.

    Raises:
        ValueError: The family has no train failure.

    Returns:
        The problem.
    """
    if not family.train:
        raise ValueError(f"{family_path} has no train failure")
    first = family.train[0]
    return FixProblem(model_name=model_name, model_revision=revision,
                      family=family_path.as_posix(),
                      family_sha256=hashlib.sha256(family_path.read_bytes()).hexdigest(),
                      example=Failure(prompt=first.prompt, right=first.right,
                                      copied=first.copied))  # fmt: skip


def write_fix(plan_dir: Path, family_path: Path, model_name: str, wiki_dir: Path,
              sign: bool = True) -> Path:  # fmt: skip
    """Seal the plan's chosen patch, and write the plan's draft fix record.

    Args:
        plan_dir: The plan's folder, with ``summary.json``.
        family_path: The family file that the plan used.
        model_name: The base model.
        wiki_dir: Root wiki directory to write to.
        sign: Whether to sign the patch and the record.

    Raises:
        PatchError: The chosen draft is for another model.
        FileExistsError: A version of this fix with the same stamp exists. Records are
            write-once.

    Returns:
        The fix record's path.
    """
    from openinterpretability import __version__
    from openinterpretability.signing import auto_sign

    summary = json.loads((plan_dir / "summary.json").read_text(encoding="utf-8"))
    plan = plan_of(summary)
    revision, chosen = "main", None
    if plan.chosen is not None:
        patch_id = None
        if summary.get("chosen_draft"):
            draft = Path(summary["chosen_draft"])
            # UTF-8 is the default on every platform here (PEP 538, 540), as in seal_chosen.
            text = draft.read_text(encoding=ENCODING)  # pragma: no mutate, equivalent
            base = Patch.model_validate_json(text).base
            name, _, revision = base.partition("@")
            if name != model_name:
                raise PatchError(f"the chosen draft is for {base}, not {model_name}")
            patch_id = seal_chosen(wiki_dir, draft, summary.get("chosen_interference"), sign)
        outputs = [PatchedOutput(**o) for o in summary.get("chosen_outputs") or []]
        chosen = ChosenFix(setting=plan.chosen, patch_id=patch_id,
                           interference=summary.get("chosen_interference"),
                           outputs=outputs)  # fmt: skip
    family = read_family(family_path)
    record = FixRecord(problem=problem_of(family_path, family, model_name, revision), plan=plan,
                       chosen=chosen,
                       evidence=evidence(wiki_dir, model_name, [i.prompt for i in family.train]),
                       package_version=__version__, written=now())  # fmt: skip
    path = record_path(wiki_dir, record)
    if path.exists():
        raise FileExistsError(f"{path} exists, and records are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Python reads and writes UTF-8 by default on every platform here (PEP 538, 540).
    text = record.model_dump_json(indent=1) + "\n"
    path.write_text(text, encoding="utf-8")  # pragma: no mutate, equivalent: see above
    if sign:
        auto_sign(path)
    return path
