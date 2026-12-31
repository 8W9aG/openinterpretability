"""Private unit selection, manifest, label check, and scoring helpers for :mod:`.benchmark`."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.core.schemas import AuditRecord, ReviewPolicy
from openinterpretability.core.stats import effective_counts

if TYPE_CHECKING:
    from openinterpretability.benchmarks.benchmark import Unit


def _eligible(records: Sequence[AuditRecord]) -> bool:
    """Return whether the unit's first record is a randomly drawn native MLP neuron pole.

    Args:
        records: Audit records for one unit, ordered oldest first.
    """
    first = records[0].submission
    prov = first.provenance
    return first.identifier.kind == "mlp_neuron_pole" and bool(prov and prov.selection == "random")


def _unit_probes(slug: str, records: Sequence[AuditRecord]) -> list[dict]:
    """Every distinct probe text over ``records``, dropping texts whose labels disagree.

    Args:
        slug: Canonical unit slug written into each probe row.
        records: Audit records for that unit, ordered oldest first.
    """
    from openinterpretability.benchmarks import benchmark

    seen: dict[str, dict] = {}
    conflicts: set[str] = set()
    for record in records:
        for text, active, kind in benchmark.probe_labels(record):
            row = {
                "unit": slug,
                "text": text,
                "active": active,
                "kind": kind,
                "record": experiment_id(record),
            }
            if text in seen and seen[text]["active"] != active:
                conflicts.add(text)
            seen.setdefault(text, row)
    return [row for text, row in seen.items() if text not in conflicts]


def _explanation(slug: str, records: Sequence[AuditRecord]) -> dict:
    """The registry's baseline for a unit: its newest VERIFIED explanation, else its newest.

    Args:
        slug: Canonical unit slug stored in the explanation row.
        records: Audit records for that unit, ordered oldest first.
    """
    verified = [r for r in records if r.verdict.status == "VERIFIED"]
    best = (verified or list(records))[-1]
    return {
        "unit": slug,
        "explanation": best.submission.natural_language_explanation,
        "status": best.verdict.status,
        "record": experiment_id(best),
    }


def _unit(slug: str, records: Sequence[AuditRecord], split: str) -> Unit:
    """Build one benchmark unit summary from its archive records.

    Args:
        slug: Canonical unit slug.
        records: Audit records for that unit, ordered oldest first.
        split: Assigned benchmark split name (``"dev"`` or ``"test"``).
    """
    from openinterpretability.benchmarks import benchmark

    newest = records[-1].submission
    ident = newest.identifier
    policy = records[-1].verdict.policy or ReviewPolicy()
    scale = newest.max_activation
    return benchmark.Unit(
        unit=slug,
        model=ident.model_name,
        model_revision=newest.provenance.model_revision if newest.provenance else None,
        layer=ident.layer,
        neuron=ident.neuron_idx,
        pole=ident.pole,
        split=split,
        records=[experiment_id(r) for r in records],
        scale=scale,
        threshold=None if scale is None else round(policy.activation_threshold * scale, 6),
        first_token_floor=newest.first_token_floor,
    )


def _manifest(version, test_fraction, min_per_class, skipped, units, dev_probes) -> dict:
    """Build the benchmark manifest dictionary for a frozen version.

    Args:
        version: Version identifier of the frozen benchmark (e.g., ``"v1"``).
        test_fraction: Target share of eligible units assigned to the test split.
        min_per_class: Minimum active and inactive probe counts required per unit.
        skipped: Counts of excluded units keyed by skip reason.
        units: Selected benchmark units across both splits.
        dev_probes: Collected probe rows belonging to the dev split.
    """
    from openinterpretability.benchmarks import benchmark

    return {
        "name": benchmark.NAME,
        "version": version,
        "license": benchmark.LICENSE,
        "selection": {
            "unit_kind": "mlp_neuron_pole",
            "first_record_selection": "random",
            "min_probes_per_label": min_per_class,
            "skipped_units": skipped,
        },
        "split": {"test_fraction": test_fraction, "salt": version},
        "units": {s: sum(u.split == s for u in units) for s in ("dev", "test")},
        "units_per_model": _per_model(units),
        "dev_probes": len(dev_probes),
        "newest_record": max((u.records[-1] for u in units), default=None),
        # Leave test-label fields empty until `seal` hashes the private test-labels file.
        "test_labels_sha256": None,
        "test_probes": None,
    }


def _per_model(units: Sequence[Unit]) -> dict[str, dict[str, int]]:
    """Count dev and test units per model name, sorted by model.

    Args:
        units: Selected benchmark units to tally by model and split.
    """
    out: dict[str, dict[str, int]] = {}
    for u in units:
        counts = out.setdefault(u.model, {"dev": 0, "test": 0})
        counts[u.split] += 1
    return dict(sorted(out.items()))


def _check_test_labels(rows: Sequence[dict], units: dict[str, Unit], minimum: int) -> None:
    """Validate that private test labels cover every test unit with enough probes per class.

    Args:
        rows: Private test-label rows loaded from the labels file.
        units: Benchmark units keyed by slug.
        minimum: Minimum count of active and inactive probes required per test unit.
    """
    counts: dict[str, list[int]] = {}
    for row in rows:
        unit = units.get(row["unit"])
        if unit is None or unit.split != "test":
            raise ValueError(f"{row['unit']}: not a test unit of this version")
        counts.setdefault(row["unit"], [0, 0])[bool(row["active"])] += 1
    missing = sorted(u.unit for u in units.values() if u.split == "test" and u.unit not in counts)
    if missing:
        raise ValueError(f"{len(missing)} test units have no labels, e.g. {missing[0]}")
    thin = sorted(slug for slug, c in counts.items() if min(c) < minimum)
    if thin:
        raise ValueError(f"{len(thin)} test units have under {minimum} probes of a label: {thin}")


def _class_rate(
    probes: Sequence[dict],
    predicted: Sequence[bool],
    active: bool,
    cluster_threshold: float,
):
    """Compute de-duplicated effective counts for one true probe class.

    Args:
        probes: Measured probe rows for one unit, aligned with ``predicted``.
        predicted: Judge active/inactive predictions aligned with ``probes``.
        active: True class label to evaluate (``True`` for active, ``False`` for inactive).
        cluster_threshold: Similarity threshold for collapsing near-duplicate probes.
    """
    rows = [
        (p["text"], predicted[i] == active) for i, p in enumerate(probes) if p["active"] is active
    ]
    return effective_counts([t for t, _ in rows], [ok for _, ok in rows], cluster_threshold)


def _mean(values: Sequence[float]) -> float | None:
    """Return the rounded arithmetic mean of ``values``, or ``None`` when empty.

    Args:
        values: Numeric scores to average.
    """
    return round(sum(values) / len(values), 6) if values else None


def _bootstrap(values: Sequence[float], seed: int) -> list[float] | None:
    """Return a 95% percentile bootstrap interval over ``values``, or ``None`` when empty.

    Args:
        values: Per-unit scores to resample with replacement.
        seed: Seed for the bootstrap random number generator.
    """
    from openinterpretability.benchmarks import benchmark

    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values)
        for _ in range(benchmark.BOOTSTRAP_SAMPLES)
    )
    return [round(means[int(0.025 * len(means))], 6), round(means[int(0.975 * len(means))], 6)]
