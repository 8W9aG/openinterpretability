"""Wiring for archived records that predate it (`open-interpretability wiring-backfill`).

Archived records are write-once and many are signed, so their wiring is not written into
them. It goes to ``docs/analyses/wiring.jsonl``, one row per experiment. The site
builder shows it for any record that has no wiring of its own.

Both readings are taken as an audit takes them. The weights reading uses the unit alone.
The activations reading uses the prompts that the review should have fired on: the
counterfactuals' base prompts and the positive holdouts. Both use the record's
activation threshold, model revision and dtype.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from openinterpretability.core.schemas import AuditRecord, ReviewPolicy
from openinterpretability.core.strict import StrictModel
from openinterpretability.core.wiring import Wiring

DEFAULT_PATH = Path("docs/analyses/wiring.jsonl")


class WiringRow(StrictModel):
    """One archived experiment's wiring, keyed by its unit and experiment id."""

    slug: str
    experiment_id: str
    weights: Wiring | None = None
    activations: Wiring | None = None


def row_key(record: AuditRecord) -> tuple[str, str]:
    """The key of ``record``'s row: its unit's slug and experiment id.

    Args:
        record: Audit record to key by unit slug and experiment id.

    Returns:
        Pair ``(unit_slug, experiment_id)``.

    Examples:
        >>> from datetime import UTC, datetime
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(
        ...     submission=SimpleNamespace(identifier=SimpleNamespace(slug="gpt2/L0/N1-positive")),
        ...     verdict=SimpleNamespace(timestamp=datetime(2026, 11, 16, 12, 0, tzinfo=UTC)),
        ... )
        >>> row_key(rec)
        ('gpt2/L0/N1-positive', '20261116T120000Z')
    """
    from openinterpretability.builder.wiki import experiment_id

    return record.submission.identifier.slug, experiment_id(record)


def load_rows(path: Path | None = DEFAULT_PATH) -> dict[tuple[str, str], WiringRow]:
    """The rows in ``path`` by ``(slug, experiment_id)``; empty if it doesn't exist.

    Args:
        path: JSONL file path of backfilled wiring rows, or ``None``.

    Returns:
        Map from ``(slug, experiment_id)`` to :class:`WiringRow`, or empty when absent.

    Examples:
        >>> load_rows(getfixture("tmp_path") / "missing.jsonl")
        {}
    """
    return {(row.slug, row.experiment_id): row for row, _ in _read_rows(path)}


def packed_rows(path: Path | None) -> dict[tuple[str, str], str]:
    """Keep validated lines for the site, where each page needs only its own wiring.

    Args:
        path: The same backfill file as for :func:`load_rows`.

    Returns:
        Each row's original JSON, keyed like :func:`load_rows`.

    Examples:
        >>> path = getfixture("tmp_path") / "backfill.jsonl"
        >>> line = WiringRow(slug="m/L0/N1-positive", experiment_id="e1").model_dump_json()
        >>> _ = path.write_text(line)
        >>> packed_rows(path)[("m/L0/N1-positive", "e1")] == line
        True
    """
    return {(row.slug, row.experiment_id): line for row, line in _read_rows(path)}


def _read_rows(path: Path | None) -> Iterator[tuple[WiringRow, str]]:
    """Yield each validated row and the line it came from.

    Args:
        path: A backfill file, or None to skip backfilled wiring.
    """
    if path is None or not Path(path).exists():
        return
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield WiringRow.model_validate_json(line), line


def record_wiring(record: AuditRecord, rows: dict) -> tuple[Wiring | None, Wiring | None, bool]:
    """``(weights, activations, backfilled)``: the record's own wiring, else its row's.

    Args:
        record: Audit record to check for wiring before falling back to ``rows``.
        rows: Backfilled wiring rows by ``(slug, experiment_id)``.

    Returns:
        Tuple ``(weights, activations, backfilled)`` from ``record`` or ``rows``.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(
        ...     submission=SimpleNamespace(wiring="w"), verdict=SimpleNamespace(wiring=None)
        ... )
        >>> record_wiring(rec, {})
        ('w', None, False)
    """
    weights, activations = record.submission.wiring, record.verdict.wiring
    if weights is not None or activations is not None:
        return weights, activations, False
    row = rows.get(row_key(record))
    if row is None:
        return None, None, False
    if isinstance(row, str):
        row = WiringRow.model_validate_json(row)
    return row.weights, row.activations, True


def needs_backfill(record: AuditRecord) -> bool:
    """True when ``record`` has a verdict but no wiring of its own.

    Args:
        record: Audit record to check for a verdict without wiring.

    Returns:
        ``True`` when ``record`` has a verdict and neither submission nor verdict wiring.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(
        ...     submission=SimpleNamespace(wiring=None), verdict=SimpleNamespace(wiring=None)
        ... )
        >>> needs_backfill(rec)
        True
    """
    return (
        record.verdict is not None
        and record.submission.wiring is None
        and record.verdict.wiring is None
    )


def review_prompts(record: AuditRecord) -> list[str]:
    """The prompts an audit's activation wiring reads: those the unit should fire on.

    Args:
        record: Audit record that supplies counterfactual and positive-holdout prompts.

    Returns:
        Ordered list of counterfactual base prompts followed by positive-holdout prompts.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(counterfactuals=[SimpleNamespace(base_prompt="The dog")])
        >>> t1 = SimpleNamespace(kind="positive_holdout", prompt="A dog")
        >>> t2 = SimpleNamespace(kind="hard_negative", prompt="A cat")
        >>> v = SimpleNamespace(adversarial_test_results=[t1, t2])
        >>> review_prompts(SimpleNamespace(submission=sub, verdict=v))
        ['The dog', 'A dog']
    """
    prompts = [p.base_prompt for p in record.submission.counterfactuals]
    prompts += [
        t.prompt for t in record.verdict.adversarial_test_results if t.kind == "positive_holdout"
    ]
    return prompts


def wire(runner, record: AuditRecord) -> WiringRow:
    """Both readings for one archived record.

    Args:
        runner: Loaded model runner for weight and activation wiring.
        record: Archived audit record to compute wiring for.

    Returns:
        :class:`WiringRow` holding both weight and activation wiring readings.
    """
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError
    from openinterpretability.harness.readouts.wiring import weight_wiring
    from openinterpretability.harness.readouts.wiring_activations import activation_wiring
    from openinterpretability.harness.units import submission_unit

    sub, verdict = record.submission, record.verdict
    slug, eid = row_key(record)
    unit = submission_unit(sub)
    fraction = (verdict.policy or ReviewPolicy()).activation_threshold
    threshold = fraction * (sub.max_activation or 0.0)
    try:
        weights = weight_wiring(runner, unit)
        activations = (
            activation_wiring(runner, unit, review_prompts(record), threshold)
            if threshold > 0
            else None
        )
    except ArchitectureNotSupportedError:
        weights = activations = None
    return WiringRow(slug=slug, experiment_id=eid, weights=weights, activations=activations)


def backfill(
    records: Iterable[AuditRecord],
    load_runner: Callable[[AuditRecord], object],
    out: Path,
    *,
    limit: int | None = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Append a row to ``out`` for each record with no wiring and no row yet.

    Loads models in the order that records need them. Returns how many rows it wrote.

    Args:
        records: Audit records to check and backfill when wiring is missing.
        load_runner: Callback that loads the model runner for a record.
        out: Output JSONL file path for new wiring rows.
        limit: Optional cap on how many missing records to process.
        echo: Progress callback that prints a status line after each row.

    Returns:
        Number of newly backfilled rows written to ``out``.
    """
    done = load_rows(out)
    todo = [r for r in records if needs_backfill(r) and row_key(r) not in done]
    todo.sort(key=lambda r: _runner_key(r))
    if limit is not None:
        todo = todo[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    runner, loaded = None, None
    for n, record in enumerate(todo, 1):
        if _runner_key(record) != loaded:
            runner, loaded = load_runner(record), _runner_key(record)
        row = wire(runner, record)
        _release_cached_memory()
        with out.open("a") as f:
            f.write(row.model_dump_json() + "\n")
        echo(f"[{n}/{len(todo)}] {row.slug} {row.experiment_id}")
    return len(todo)


def _release_cached_memory() -> None:
    """Give the accelerator allocator's cached blocks back.

    Each record's prompts have their own shapes. So on MPS, the cache otherwise grows
    record by record until the machine swaps (73 GB after ~640 records).
    """
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _runner_key(record: AuditRecord) -> tuple:
    """Return what loading a record's model depends on.

    That is the name, revision, dtype, and whether heads need eager attention.

    Args:
        record: Audit record whose model, revision, dtype, and attention mode form the key.
    """
    from openinterpretability.harness.units import attn_implementation

    sub = record.submission
    prov = sub.provenance
    return (
        sub.identifier.model_name,
        (prov.model_revision if prov else None) or "",
        (prov.dtype if prov else None) or "float32",
        attn_implementation(sub.identifier) or "",
    )


def sort_rows(path: Path) -> None:
    r"""Rewrite ``path`` in a stable order, so reruns that append don't churn the diff.

    Args:
        path: JSONL wiring file path to sort in place.

    Examples:
        >>> p = getfixture("tmp_path") / "wiring.jsonl"
        >>> r1 = WiringRow(slug="b", experiment_id="2").model_dump_json()
        >>> r2 = WiringRow(slug="a", experiment_id="1").model_dump_json()
        >>> _ = p.write_text(f"{r1}\n{r2}\n")
        >>> sort_rows(p)
        >>> list(load_rows(p))
        [('a', '1'), ('b', '2')]
    """
    rows = sorted(load_rows(path).values(), key=lambda r: (r.slug, r.experiment_id))
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
