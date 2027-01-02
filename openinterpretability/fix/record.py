"""Write a fix plan's draft fix record, and seal its chosen patch (#13182).

``open-interpretability fix record`` and the end of ``fix plan`` call :func:`write_fix`.
It reads the plan's folder: ``summary.json`` (the points, frontier, knee and choice) and
the chosen fit's draft. It seals that draft into ``wiki/patches/``, with its interference
summary as evidence. It looks up the best explanation of each train prompt
(#5220 §9.6). It takes each train prompt's answers before and after the fix from the
summary (#13533). Then it writes a signed fix record in ``draft`` status
(:mod:`openinterpretability.core.records.fix_records`).

``open-interpretability fix answers`` calls :func:`add_answers`. It measures the answers
for a record that was written before #13533, and writes them as a new version.

``open-interpretability fix explain`` calls :func:`add_explanations`. It explains each
prompt of :func:`explained_sample` on the patched model. It links each prompt's best
explanation record again, and writes a new version (#13533).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.records.explanation_records import best, load_all
from openinterpretability.core.records.fix_records import (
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
from openinterpretability.fix.family import Family, read_family
from openinterpretability.patches.schema import ENCODING, Patch, PatchError
from openinterpretability.patches.store import PatchStore

EXPLAINED_SAMPLE = 50  # the train prompts explained before and after a fix (#13533)
SAMPLE_SEED = 13533  # the seed of that sample: the issue that set it


def explained_sample(prompts: list[str], size: int = EXPLAINED_SAMPLE,
                     seed: int = SAMPLE_SEED) -> list[str]:  # fmt: skip
    """A seeded random sample of ``prompts``, in their order.

    ``fix explain`` explains these prompts on the patched model. ``explain-family --record``
    takes the same prompts for the base model (#13533).

    Args:
        prompts: The fix record's evidence prompts.
        size: The sample's size. With no more prompts than this, all of them.
        seed: The seed of the draw.

    Returns:
        The sampled prompts, in the order of ``prompts``.

    Examples:
        >>> explained_sample(["a", "b", "c"], size=3)
        ['a', 'b', 'c']
        >>> explained_sample(["a", "b", "c", "d"], size=2, seed=0)
        ['b', 'd']
        >>> explained_sample(list("abcdefghij"), size=3)
        ['b', 'c', 'e']
    """
    keep = sorted(random.Random(seed).sample(range(len(prompts)), min(size, len(prompts))))
    return [prompts[i] for i in keep]


def evidence(wiki_dir: Path, model_name: str, prompts: list[str],
             answers: list[dict] | None = None) -> list[PromptEvidence]:  # fmt: skip
    """Each prompt, with its answers, its best explanation record and that record's coverage.

    The explanation of a prompt at any position counts. The best is the one with the
    highest prompt coverage (:func:`~openinterpretability.core.records.explanation_records.best`).

    Args:
        wiki_dir: Root wiki directory that holds ``explanations/``.
        model_name: The base model.
        prompts: The prompts that the fix trained on.
        answers: The answers of :func:`~openinterpretability.fix.measures.train_answers`,
            or None. A prompt with no answer keeps None answers.

    Returns:
        One entry for each prompt, in order.

    Examples:
        >>> evidence(Path("no-such-wiki"), "org/m", ["p"])[0].explanation is None
        True
        >>> a = [{"prompt": "p", "target": " a", "before": " b", "after": " a"}]
        >>> evidence(Path("no-such-wiki"), "org/m", ["p", "q"], a)[0].after
        ' a'
    """
    found: dict[str, list] = {}
    for (slug, pid), pairs in load_all(wiki_dir).items():
        if slug == model_slug(model_name):
            for _, rec in pairs:
                found.setdefault(rec.prompt, []).append((pid, rec))
    said = {a["prompt"]: a for a in answers or []}
    out = []
    for prompt in prompts:
        answer = said.get(prompt, {"prompt": prompt})
        pairs = found.get(prompt, [])
        top = best([rec for _, rec in pairs])
        if top is None:
            out.append(PromptEvidence(**answer))
            continue
        pid = next(p for p, rec in pairs if rec is top)
        out.append(PromptEvidence(**answer, explanation=f"{pid}/{top.id}",
                                  coverage=top.prompt_coverage))  # fmt: skip
    return out


def seal_chosen(wiki_dir: Path, draft: Path, interference: dict | None, sign: bool) -> str:
    """Seal the chosen draft into the patch store, with its interference summary.

    A stack is sealed as a child of its base (#15079). The base draft is sealed first. The
    stack then records it as its parent, and holds only the new arm's ops. Applying the child
    installs the same ops in the same order as the draft. Two cases seal the stack whole: the
    base draft isn't beside it, or the base's ops don't start the stack's ops.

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
    patch = _on_base(wiki_dir, draft, Patch.model_validate_json(text), sign)
    found = dict(patch.evidence)
    if interference is not None:
        found["interference"] = interference
    sealed = patch.model_copy(update={"evidence": found}).sealed()
    PatchStore(wiki_dir, sealed.base).write(sealed, sign=sign)
    return sealed.id


def _on_base(wiki_dir: Path, draft: Path, patch: Patch, sign: bool) -> Patch:
    """``patch`` as a child of its stack's base, which this seals. Else ``patch`` itself.

    Args:
        wiki_dir: Root wiki directory that holds ``patches/``.
        draft: The stack's draft file. ``fix/stack.py`` keeps the base draft beside it.
        patch: The draft's patch.
        sign: Whether to sign the base's record.
    """
    stack = patch.message.get("stack")
    base = draft.parent / stack[0] if stack else None
    if patch.parents or base is None or not base.is_file():
        return patch
    first = Patch.model_validate_json(base.read_text(encoding=ENCODING))
    size = len(first.ops)
    if first.base != patch.base or first.ops != patch.ops[:size] or size == len(patch.ops):
        return patch
    parent = seal_chosen(wiki_dir, base, None, sign)
    return patch.model_copy(update={"parents": [parent], "ops": patch.ops[size:]})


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

    Returns:
        The fix record's path. :func:`write_version` raises ``FileExistsError`` when a
        version of this fix with the same stamp exists.
    """
    from openinterpretability import __version__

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
    found = evidence(wiki_dir, model_name, [i.prompt for i in family.train],
                     summary.get("train_answers"))  # fmt: skip
    record = FixRecord(problem=problem_of(family_path, family, model_name, revision), plan=plan,
                       chosen=chosen, evidence=found, package_version=__version__,
                       written=now())  # fmt: skip
    return write_version(wiki_dir, record, sign)


def write_version(wiki_dir: Path, record: FixRecord, sign: bool = True) -> Path:
    """Write one version of a fix record, and sign it.

    Args:
        wiki_dir: Root wiki directory to write to.
        record: The record.
        sign: Whether to sign the record.

    Raises:
        FileExistsError: A version of this fix with the same stamp exists. Records are
            write-once.

    Returns:
        The record's path.
    """
    from openinterpretability.checking.signing import sign_written

    path = record_path(wiki_dir, record)
    if path.exists():
        raise FileExistsError(f"{path} exists, and records are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Python reads and writes UTF-8 by default on every platform here (PEP 538, 540).
    text = record.model_dump_json(indent=1) + "\n"
    path.write_text(text, encoding="utf-8")  # pragma: no mutate, equivalent: see above
    if sign:
        sign_written(path)
    return path


def add_answers(path: Path, runner, wiki_dir: Path) -> Path:
    """Write a new version of the fix record at ``path``, with each train prompt's answers.

    This fills the answers of #13533 into a record that was written before them. It runs
    the base model, and the base model with the record's sealed patch, on the family's
    train prompts. The new version keeps every other part of the record.

    Args:
        path: The fix record's file.
        runner: The loaded base model, with ``model`` and ``tokenizer``.
        wiki_dir: Root wiki directory that holds ``patches/``, and to write to.

    Raises:
        ValueError: The record has no sealed patch, or its family file has changed.

    Returns:
        The new version's path.
    """
    from openinterpretability import __version__
    from openinterpretability.fix.measures import train_answers
    from openinterpretability.patches.history import replay

    record, target = _patched_record(path, wiki_dir, "fixed answers")
    family_path = Path(record.problem.family)
    if hashlib.sha256(family_path.read_bytes()).hexdigest() != record.problem.family_sha256:
        raise ValueError(f"{family_path} has changed since {path} was written")
    ops = replay(target.patch.id, target.lookup)
    answers = train_answers(runner.model, runner.tokenizer, read_family(family_path).train, ops)
    said = {a["prompt"]: a for a in answers}
    found = [e.model_copy(update=said.get(e.prompt)) for e in record.evidence]
    new = record.model_copy(update={"evidence": found, "package_version": __version__,
                                    "written": now()})  # fmt: skip
    return write_version(wiki_dir, new)


def _patched_record(path: Path, wiki_dir: Path, what: str):
    """Read the fix record at ``path``, and resolve its sealed patch.

    Args:
        path: The fix record's file.
        wiki_dir: Root wiki directory that holds ``patches/``.
        what: What the patch is needed for, for the error.

    Raises:
        ValueError: The record has no sealed patch.

    Returns:
        ``(record, target)``: the record and its patch (``patches.session.resolve``).
    """
    from openinterpretability.patches.session import resolve

    # Python reads UTF-8 by default on every platform here (PEP 538, 540).
    text = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: see above
    record = FixRecord.model_validate_json(text)
    chosen = record.chosen
    if chosen is None or chosen.patch_id is None:
        raise ValueError(f"{path} has no sealed patch, so its {what} can't be measured")
    return record, resolve(chosen.patch_id, wiki_dir, record.problem.model_name)


def add_explanations(path: Path, runner, wiki_dir: Path, texts: list[str],
                     mean_tokens: int) -> Path:  # fmt: skip
    """Write a new version of the fix record at ``path``, with the explanations of #13533.

    Each prompt in :func:`explained_sample` gets the patched model's coverage and top units
    (:func:`~openinterpretability.fix.measures.patched_explanations`). Each prompt gets its
    best explanation record again (:func:`evidence`), so the records written since the
    last version count. The new version keeps every other part of the record.

    Args:
        path: The fix record's file.
        runner: The loaded base model, with ``model`` and ``tokenizer``.
        wiki_dir: Root wiki directory that holds ``patches/`` and ``explanations/``, and to
            write to.
        texts: The corpus of the unit means.
        mean_tokens: The corpus tokens for each unit's mean.

    Returns:
        The new version's path. A record with no sealed patch gives the ``ValueError`` of
        :func:`_patched_record`.
    """
    from openinterpretability import __version__
    from openinterpretability.fix.measures import patched_explanations

    record, target = _patched_record(path, wiki_dir, "patched explanations")
    prompts = [e.prompt for e in record.evidence]
    model = record.problem.model_name
    sample = explained_sample(prompts, size=EXPLAINED_SAMPLE)  # read now, for the tests
    found = patched_explanations(runner, model, target, sample, wiki_dir, texts, mean_tokens)
    said = {f["prompt"]: f for f in found}
    linked = evidence(wiki_dir, model, prompts)
    out = [
        e.model_copy(update={"explanation": link.explanation, "coverage": link.coverage}
                     | said.get(e.prompt, {}))
        for e, link in zip(record.evidence, linked, strict=True)  # pragma: no mutate, equivalent
    ]  # fmt: skip
    new = record.model_copy(update={"evidence": out, "package_version": __version__,
                                    "written": now()})  # fmt: skip
    return write_version(wiki_dir, new)
