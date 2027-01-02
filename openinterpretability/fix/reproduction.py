"""The chosen patch's own measures, which ``reproduce`` measures again (#13621).

A fix record's plan points average each setting over its folds and replicates. So no number
in the plan is the chosen patch's own, and nothing in it can be measured again exactly.
:func:`measure` measures the chosen patch alone, on inputs that CI can read:

- **generality**: the counts of right answers on the original wording's held-out failures,
  and on the failures of the other fold;
- **token KL**: KL(base ‖ patched) on the first tokens of a corpus that CI has or can build
  again (``corpus_rebuild.corpus_texts``);
- **keeps**: the keep test (:mod:`openinterpretability.interference.keep`) of a seeded
  sample of the VERIFIED poles. The sample also holds each pole that the report flipped.

``open-interpretability fix reproducible`` writes the result into a new version of the
record (:func:`add_reproduction`). ``reproduce`` calls :func:`measure` with the record's own
inputs, and compares (:mod:`openinterpretability.reproduction.reproduce_fix`).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.core.records.fix_records import FixRecord, FixReproduction, KeepReading
from openinterpretability.interference.keep import SAMPLE_TOKENS

KEEP_SIZE = 50  # the VERIFIED poles in the keep sample, beside the flipped poles (#13621)
KEEP_SEED = 13621  # the seed of that sample: the issue that set it
KL_TOKENS = SAMPLE_TOKENS  # the corpus tokens of the token KL, as in the interference report
# The token KL must agree within KL_ATOL + KL_RTOL × |recorded|. Counts and pass/fail agree
# exactly. These are the protocol's, not the record's, so a record can't keep easier ones.
KL_RTOL, KL_ATOL = 0.01, 1e-5
FIT_FOLD = 0  # the chosen patch is the fit of fold 0 (fix.plan.chosen_draft)


def experiment_ref(record) -> str:
    """``<pole slug>/<experiment id>``: the experiment record that ``record`` is.

    Args:
        record: An experiment record with a verdict.

    Returns:
        The reference.
    """
    from openinterpretability.builder.archive.wiki import experiment_id

    return f"{record.submission.identifier.slug}/{experiment_id(record)}"


def flipped_poles(record: FixRecord) -> list[str]:
    """The pole slugs that the chosen patch's interference report flipped.

    Args:
        record: The fix record.

    Returns:
        The slugs. A record with no report has none.

    Examples:
        >>> from openinterpretability.core.records.fix_records import ChosenFix
        >>> chosen = ChosenFix.model_construct(interference={"flipped": ["m/L0/N1-positive"]})
        >>> flipped_poles(FixRecord.model_construct(chosen=chosen))
        ['m/L0/N1-positive']
        >>> flipped_poles(FixRecord.model_construct(chosen=ChosenFix.model_construct(
        ...     interference=None)))
        []
    """
    return list((record.chosen.interference or {}).get("flipped", []))


def keep_sample(experiments: list[str], flipped: list[str], size: int = KEEP_SIZE,
                seed: int = KEEP_SEED) -> list[str]:  # fmt: skip
    """A seeded sample of ``experiments``, and every one whose pole is in ``flipped``.

    Args:
        experiments: The ``<pole slug>/<experiment id>`` of each VERIFIED pole.
        flipped: The pole slugs that the interference report flipped.
        size: The sample's size. With no more experiments than this, all of them.
        seed: The seed of the draw.

    Returns:
        The chosen experiments, sorted.

    Examples:
        >>> pool = ["m/L0/N1-positive/1", "m/L0/N2-positive/1", "m/L0/N3-positive/1"]
        >>> keep_sample(pool, [], size=1, seed=0)
        ['m/L0/N2-positive/1']
        >>> keep_sample(pool, ["m/L0/N1-positive"], size=1, seed=0)
        ['m/L0/N1-positive/1', 'm/L0/N2-positive/1']
        >>> keep_sample(pool, [], size=9) == pool
        True
    """
    pool = sorted(experiments)
    drawn = set(random.Random(seed).sample(pool, min(size, len(pool))))
    wanted = set(flipped)
    return sorted(drawn | {e for e in pool if e.rsplit("/", 1)[0] in wanted})


def read_experiments(wiki_dir: Path, refs: list[str]) -> list:
    """The experiment record of each reference, with its errata's edits.

    The keep test reads a pole's standing record with its errata's edits
    (``keep.verified_records``), so this reads them in the same way.

    Args:
        wiki_dir: The registry.
        refs: ``<pole slug>/<experiment id>`` references.

    Returns:
        The records, in the order of ``refs``.

    Raises:
        ValueError: A reference names no record.
    """
    from openinterpretability.core.errata import corrected, load_errata
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.core.schemas import AuditRecord

    errata = load_errata(wiki_dir)
    out = []
    for ref in refs:
        path = experiments_dir(wiki_dir) / f"{ref}.json"
        if not path.is_file():
            raise ValueError(f"its keep sample names {ref}, which is not in the registry")
        out.append(corrected(AuditRecord.model_validate_json(path.read_bytes()), errata)[0])
    return out


@dataclass(frozen=True)
class Measured:
    """What :func:`measure` gives: the counts, the token KL and each keep."""

    heldout_right: int
    heldout: int
    unseen_right: int
    unseen: int
    token_kl: float
    keeps: list[KeepReading]


def measure(runner, ops, wordings, fold: int, batches, records: list) -> Measured:
    """Measure the patch ``ops`` on ``runner``: generality, token KL and keeps.

    Args:
        runner: The loaded base model, with ``model`` and ``tokenizer``.
        ops: The patch's replayed ops.
        wordings: The wordings (``fix.wordings.read_wordings``).
        fold: The fold that the patch trained on. The other fold is unseen.
        batches: The corpus windows of the token KL and of the keep test's scale ratios.
        records: The experiment records of the keep sample.

    Returns:
        The measures.
    """
    from openinterpretability.fix.measures import right_count
    from openinterpretability.fix.wordings import folds, unseen
    from openinterpretability.interference import behaviour, report
    from openinterpretability.interference.floors import Patched, Plain
    from openinterpretability.patches.apply import applied

    model, tokenizer = runner.model, runner.tokenizer
    wrong_h, _ = unseen(wordings, ["original"])
    wrong_u, _ = unseen(wordings, folds(list(wordings.wrong))[1 - fold])
    with applied(model, ops):
        heldout_right = right_count(model, tokenizer, wrong_h)
        unseen_right = right_count(model, tokenizer, wrong_u)
    # A side's name only labels its progress lines and cache keys.
    base = Plain(runner, "base")  # pragma: no mutate, equivalent: a label only
    changed = Patched(runner, ops, "changed")  # pragma: no mutate, equivalent: a label only
    sides = {"base": base, "changed": changed}
    kl = round(behaviour.token_kl(sides["base"], sides["changed"], batches), 8)
    readings = report._keep(sides, records, batches)
    keeps = [KeepReading(experiment=experiment_ref(r),
                         passes=readings[r.submission.identifier.slug]["changed"]["passes"])
             for r in records]  # fmt: skip
    return Measured(heldout_right, len(wrong_h), unseen_right, len(wrong_u), kl, keeps)


def sha256_of(path: Path) -> str:
    """The SHA-256 of the file at ``path``.

    Args:
        path: The file.

    Returns:
        The hex digest.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     (Path(d) / "f").write_bytes(b"")
        ...     sha256_of(Path(d) / "f")[:12]
        0
        'e3b0c44298fc'
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduction_of(runner, record: FixRecord, ops, wiki_dir: Path, wordings: Path,
                    corpus: tuple, tokens: int = KL_TOKENS) -> FixReproduction:  # fmt: skip
    """The record's reproduction block: :func:`measure` on its chosen patch, with its inputs.

    Args:
        runner: The loaded base model.
        record: The fix record.
        ops: The chosen patch's replayed ops.
        wiki_dir: The registry, for the VERIFIED poles.
        wordings: The wordings file, in the repository.
        corpus: ``(documents, SHA-256, CorpusSource or None)`` of the token-KL corpus.
        tokens: The corpus tokens of the token KL.

    Returns:
        The block.
    """
    from openinterpretability.fix.wordings import read_wordings
    from openinterpretability.interference.keep import text_windows, verified_records

    texts, sha, source = corpus
    model = record.problem.model_name
    flipped = flipped_poles(record)
    pool = [experiment_ref(r) for r in verified_records(wiki_dir, model)]
    refs = keep_sample(pool, flipped)
    batches = text_windows(runner.tokenizer, texts, tokens)
    found = measure(runner, ops, read_wordings(Path(record.problem.family), wordings), FIT_FOLD,
                    batches, read_experiments(wiki_dir, refs))  # fmt: skip
    return FixReproduction(
        wordings=wordings.as_posix(), wordings_sha256=sha256_of(wordings), fold=FIT_FOLD,
        heldout_right=found.heldout_right, heldout=found.heldout,
        unseen_right=found.unseen_right, unseen=found.unseen, corpus_sha256=sha,
        corpus_source=source, tokens=tokens, token_kl=found.token_kl, keep_seed=KEEP_SEED,
        keep_size=KEEP_SIZE, keep_pool=len(pool), keeps=found.keeps,
    )  # fmt: skip


def add_reproduction(path: Path, runner, wiki_dir: Path, wordings: Path, corpus: tuple,
                     tokens: int = KL_TOKENS) -> Path:  # fmt: skip
    """Write a new version of the fix record at ``path``, with its reproduction block.

    Args:
        path: The fix record's file.
        runner: The loaded base model.
        wiki_dir: Root wiki directory that holds ``patches/``, and to write to.
        wordings: The wordings file, in the repository.
        corpus: ``(documents, SHA-256, CorpusSource or None)`` of the token-KL corpus.
        tokens: The corpus tokens of the token KL.

    Raises:
        ValueError: The record has no sealed patch, or its family file has changed.

    Returns:
        The new version's path.
    """
    from openinterpretability import __version__
    from openinterpretability.core.records.fix_records import now
    from openinterpretability.fix.record import _patched_record, write_version
    from openinterpretability.patches.history import replay

    record, target = _patched_record(path, wiki_dir, "reproduction")
    if sha256_of(Path(record.problem.family)) != record.problem.family_sha256:
        raise ValueError(f"{record.problem.family} has changed since {path} was written")
    ops = replay(target.patch.id, target.lookup)
    block = reproduction_of(runner, record, ops, wiki_dir, wordings, corpus, tokens)
    chosen = record.chosen.model_copy(update={"reproduction": block})
    new = record.model_copy(update={"chosen": chosen, "package_version": __version__,
                                    "written": now()})  # fmt: skip
    return write_version(wiki_dir, new)
