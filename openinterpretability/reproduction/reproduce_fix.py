"""Reproduce a fix record: measure its chosen patch again, and compare (#13621).

``reproduce`` reaches :func:`check_path` for a record under ``wiki/fixes/``, as it reaches
``reproduce_explanation.check_path`` for an explanation. The check:

1. reads the chosen patch from the store. Each tensor's bytes must match its hash, and the
   patch's id must match its contents (``patches.store.read_patch``);
2. runs the patch on the family's train prompts, and compares each prompt's answers before
   and after the fix with the record's ``evidence``. They must be the same tokens;
3. measures the record's reproduction block again
   (:func:`openinterpretability.fix.reproduction.measure`) on its own inputs. The counts and
   each keep must be the same. The token KL must agree within the protocol's tolerance
   (``fix.reproduction.KL_RTOL``, ``KL_ATOL``).

A record written before #13621 has no reproduction block. It is NOT REPRODUCIBLE, unless
its answers differ, which fails it. A new record with no block fails.
"""

from __future__ import annotations

from pathlib import Path

from openinterpretability.core.records.fix_records import FIXES_WIKI, FixRecord

FIX_DTYPE = "float32"  # fix plans measure in float32 (fix.plan)
NO_BLOCK = "it was written before fix records kept a reproduction block (#13621)"


def is_fix(path: Path) -> bool:
    """True when ``path`` is a fix record, under ``wiki/fixes/<model>/<fix id>/``.

    Args:
        path: File path to check.

    Returns:
        Whether the path's folders are those of a fix record.

    Examples:
        >>> is_fix(Path("wiki/fixes/m/abc/20261216T000000Z.json"))
        True
        >>> is_fix(Path("wiki/explanations/m/abc/20261216T000000Z.json"))
        False
    """
    return FIXES_WIKI in Path(path).parts[-4:-3]


def kl_close(recorded: float, reproduced: float) -> bool:
    """True when a re-measured token KL agrees with the recorded one.

    Args:
        recorded: The record's token KL.
        reproduced: The token KL measured again.

    Returns:
        Whether the difference is inside ``fix.reproduction.KL_ATOL + KL_RTOL × recorded``.

    Examples:
        >>> kl_close(0.01, 0.0100999), kl_close(0.01, 0.0101101)
        (True, False)
        >>> kl_close(0.0, 0.00001), kl_close(0.0, 0.0000101)
        (True, False)
    """
    from openinterpretability.fix.reproduction import KL_ATOL, KL_RTOL

    return abs(recorded - reproduced) <= KL_ATOL + KL_RTOL * abs(recorded)


def answer_mismatches(record: FixRecord, answers: list[dict]) -> list[str]:
    """Each prompt whose recorded answers differ from ``answers``.

    Args:
        record: The fix record.
        answers: ``fix.measures.train_answers`` on the record's family and patch.

    Returns:
        One line per difference. A prompt with no recorded answers is not compared.

    Examples:
        >>> from openinterpretability.core.records.fix_records import PromptEvidence
        >>> rec = FixRecord.model_construct(evidence=[
        ...     PromptEvidence(prompt="q"), PromptEvidence(prompt="p", before=" a", after=" b")])
        >>> answer_mismatches(rec, [{"prompt": "p", "before": " a", "after": " c"}])
        ["p: after the fix: recorded ' b', reproduced ' c'"]
        >>> answer_mismatches(rec, [])
        ['p: the family has no such train prompt']
    """
    said = {a["prompt"]: a for a in answers}
    out = []
    for e in record.evidence:
        if e.before is None or e.after is None:
            continue
        found = said.get(e.prompt)
        if found is None:
            out.append(f"{e.prompt}: the family has no such train prompt")
            continue
        for what, side in (("before the fix", "before"), ("after the fix", "after")):
            if getattr(e, side) != found[side]:
                out.append(f"{e.prompt}: {what}: recorded {getattr(e, side)!r}, "
                           f"reproduced {found[side]!r}")  # fmt: skip
    return out


def block_mismatches(block, found) -> list[str]:
    """Each measure of ``found`` that differs from the reproduction block ``block``.

    Args:
        block: The record's :class:`~openinterpretability.core.records.fix_records.FixReproduction`.
        found: :func:`openinterpretability.fix.reproduction.measure`'s result.

    Returns:
        One line per difference.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> block = NS(heldout_right=3, heldout=4, unseen_right=2, unseen=4, token_kl=0.01,
        ...            keeps=[NS(experiment="m/L0/N1-positive/1", passes=True)])
        >>> found = NS(heldout_right=3, heldout=4, unseen_right=1, unseen=4, token_kl=0.01,
        ...            keeps=[NS(experiment="m/L0/N1-positive/1", passes=False)])
        >>> print("\\n".join(block_mismatches(block, found)))
        unseen_right: recorded 2, reproduced 1
        keep of m/L0/N1-positive/1: recorded True, reproduced False
        >>> block_mismatches(block, block)
        []
    """
    out = []
    for name in ("heldout_right", "heldout", "unseen_right", "unseen"):
        if getattr(block, name) != getattr(found, name):
            out.append(f"{name}: recorded {getattr(block, name)}, "
                       f"reproduced {getattr(found, name)}")  # fmt: skip
    if not kl_close(block.token_kl, found.token_kl):
        out.append(f"token_kl: recorded {block.token_kl}, reproduced {found.token_kl}")
    now = {k.experiment: k.passes for k in found.keeps}
    for k in block.keeps:
        if now.get(k.experiment) != k.passes:
            out.append(f"keep of {k.experiment}: recorded {k.passes}, "
                       f"reproduced {now.get(k.experiment)}")  # fmt: skip
    return out


def unsampled_flips(record: FixRecord) -> list[str]:
    """What the keep sample leaves out: a flipped pole, or a pole of the seeded draw.

    The keep sample must hold every flipped pole (``fix.reproduction.keep_sample``). It
    must use the protocol's seed and size, and hold at least that many poles of the pool.

    Args:
        record: The fix record, with a reproduction block.

    Returns:
        One line per problem.

    Examples:
        >>> from openinterpretability.core.records.fix_records import ChosenFix, FixReproduction
        >>> from openinterpretability.fix.reproduction import KEEP_SEED, KEEP_SIZE
        >>> block = FixReproduction.model_construct(keeps=[], keep_seed=KEEP_SEED,
        ...                                         keep_size=KEEP_SIZE, keep_pool=0)
        >>> chosen = ChosenFix.model_construct(interference={"flipped": ["m/L0/N1-positive"]},
        ...                                    reproduction=block)
        >>> unsampled_flips(FixRecord.model_construct(chosen=chosen))
        ['the keep sample leaves out m/L0/N1-positive, which the interference report flipped']
        >>> other = block.model_copy(update={"keep_pool": 2, "keep_seed": 1, "keep_size": 1})
        >>> chosen = chosen.model_copy(update={"reproduction": other})
        >>> print("\\n".join(unsampled_flips(FixRecord.model_construct(chosen=chosen))[:3]))
        keep_seed: recorded 1, the protocol says 13621
        keep_size: recorded 1, the protocol says 50
        the keep sample has 0 poles, less than the 1 of its draw
    """
    from openinterpretability.fix.reproduction import KEEP_SEED, KEEP_SIZE, flipped_poles

    block = record.chosen.reproduction
    pairs = (("keep_seed", block.keep_seed, KEEP_SEED), ("keep_size", block.keep_size, KEEP_SIZE))
    out = [f"{name}: recorded {got}, the protocol says {want}"
           for name, got, want in pairs if got != want]  # fmt: skip
    drawn = min(block.keep_size, block.keep_pool)
    if len(block.keeps) < drawn:
        out.append(f"the keep sample has {len(block.keeps)} poles, less than the {drawn} "
                   "of its draw")  # fmt: skip
    sampled = {k.experiment.rsplit("/", 1)[0] for k in block.keeps}
    flipped = flipped_poles(record)
    return out + [f"the keep sample leaves out {slug}, which the interference report flipped"
                  for slug in flipped if slug not in sampled]  # fmt: skip


def check_path(reproducer, path: Path) -> tuple[str, list[str], list[str]]:
    """(status, mismatches, warnings) for the fix record at ``path``.

    ``reproducer`` is ``cli_reproduce_helpers._Reproducer``: its allow-list, corpora,
    runners and the records new since the base ref.

    Args:
        reproducer: Reproducer holding runners, corpora, and new-record paths.
        path: Path to the fix record's JSON file.

    Returns:
        ``REPRODUCED``, ``FAILED`` or ``NOT REPRODUCIBLE: <why>``, then the mismatches and
        the warnings.
    """
    from pydantic import ValidationError

    try:
        raw = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
        record = FixRecord.model_validate_json(raw)
    except ValidationError:
        return "FAILED", ["invalid fix record"], []
    new = path.resolve() in reproducer.new
    chosen = record.chosen
    if chosen is None or chosen.patch_id is None:
        # CI must measure a new record again, or the record must be signed: `reproduce`
        # skips a signed record. A new unsigned record with no patch has nothing to measure.
        if new:
            return "FAILED", ["a new fix record with no sealed patch must be signed"], []
        return "NOT REPRODUCIBLE: it has no sealed patch", [], []
    # A new record is checked in full. An old one can still fail on its answers.
    if chosen.reproduction is None and new:
        return "FAILED", [f"a new fix record must be reproducible: {NO_BLOCK}"], []
    # A fix written on the main branch says "main". The allow-list takes None for it.
    revision = record.problem.model_revision
    revision = None if revision == "main" else revision
    reason = reproducer.model_refusal(record.problem.model_name, revision)
    if reason:
        return "FAILED", [reason], []
    try:
        problems = _measured(reproducer, path, record, revision)
    except ValueError as exc:
        return "FAILED", [str(exc)], []
    if problems or chosen.reproduction is not None:
        return ("FAILED" if problems else "REPRODUCED"), problems, []
    return f"NOT REPRODUCIBLE: {NO_BLOCK}", [], ["its answers are the same"]


def _measured(reproducer, path: Path, record: FixRecord, revision) -> list[str]:
    """Load the model and the patch, measure again, and list each difference.

    Args:
        reproducer: Reproducer holding runners and corpora.
        path: Path to the fix record's JSON file.
        record: The fix record.
        revision: The model revision, or None for ``main``.

    Raises:
        ValueError: An input can't be had, or doesn't match its hash.
    """
    from openinterpretability.fix.family import read_family
    from openinterpretability.fix.measures import train_answers
    from openinterpretability.fix.reproduction import sha256_of
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.session import resolve

    # The record is wiki/fixes/<model>/<fix id>/<stamp>.json, and its file paths are from
    # the repository root, above wiki/.
    wiki_dir = Path(path).resolve().parents[3]
    root = wiki_dir.parent
    family = root / record.problem.family
    if not family.is_file() or sha256_of(family) != record.problem.family_sha256:
        raise ValueError(f"its family file {record.problem.family} is missing or has changed")
    # Reading the patch checks its id, and loading each tensor checks the tensor's hash.
    target = resolve(record.chosen.patch_id, wiki_dir, record.problem.model_name)
    ops = replay(target.patch.id, target.lookup)
    runner = reproducer.load(record.problem.model_name, revision, FIX_DTYPE, None)
    answers = train_answers(runner.model, runner.tokenizer, read_family(family).train, ops)
    problems = answer_mismatches(record, answers)
    block = record.chosen.reproduction
    if block is not None:
        problems += unsampled_flips(record)
        problems += block_mismatches(block, _remeasure(reproducer, runner, record, ops, wiki_dir))
    return problems


def _remeasure(reproducer, runner, record: FixRecord, ops, wiki_dir: Path):
    """:func:`openinterpretability.fix.reproduction.measure` on the block's own inputs.

    Args:
        reproducer: Reproducer holding the scan corpora.
        runner: The loaded base model.
        record: The fix record, with a reproduction block.
        ops: The chosen patch's replayed ops.
        wiki_dir: The registry, in the repository root.

    Raises:
        ValueError: An input can't be had, or doesn't match its hash.
    """
    from openinterpretability.corpora.corpus_rebuild import corpus_texts
    from openinterpretability.fix.reproduction import measure, read_experiments, sha256_of
    from openinterpretability.fix.wordings import read_wordings
    from openinterpretability.interference.keep import text_windows

    block, root = record.chosen.reproduction, wiki_dir.parent
    wordings = root / block.wordings
    if not wordings.is_file() or sha256_of(wordings) != block.wordings_sha256:
        raise ValueError(f"its wordings file {block.wordings} is missing or has changed")
    texts = corpus_texts(block.corpus_sha256, block.corpus_source, reproducer.scan_corpora,
                         "token-KL corpus")  # fmt: skip
    batches = text_windows(runner.tokenizer, texts, block.tokens)
    records = read_experiments(wiki_dir, [k.experiment for k in block.keeps])
    w = read_wordings(root / record.problem.family, wordings)
    return measure(runner, ops, w, block.fold, batches, records)
