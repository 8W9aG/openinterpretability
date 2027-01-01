"""Calibrate causal scrubbing on the stored VERIFIED and REJECTED records (#8747).

Causal scrubbing (#3210, ``openinterpretability/harness/patching/scrubbing.py``) is a diagnostic.
This script finds whether it separates VERIFIED records from REJECTED ones. If it does,
it could become a gate. For each neuron-pole record with judged detection windows, it
runs ``causal_scrub`` on the stored windows with the stored seed. It makes no LLM call
and writes no registry record. It appends one row per record:

    uv run python scripts/scrubbing_calibration.py run --device mps \\
        --out docs/analyses/scrubbing-calibration.jsonl
    uv run python scripts/scrubbing_calibration.py summarise \\
        docs/analyses/scrubbing-calibration.jsonl

A row names its record, so a reader can find it in ``wiki/experiments/``.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import click

EXPERIMENTS = Path("wiki/experiments")
RECORDS = "*/L*/N*/*.json"  # <model>/L<layer>/N<neuron>-<pole>/<experiment>.json
GROUPS = ("VERIFIED", "REJECTED")
# The measures that the summary compares. For each one, a lower value is the better
# explanation, so the AUROC is the chance that a VERIFIED row is below a REJECTED row.
# ``same_not_below`` is 1 when the same-label KL is not below the other-label KL, else 0.
MEASURES = ("same_over_different", "simulated_over_different", "same_not_below", "same_kl",
            "simulated_kl", "different_kl")  # fmt: skip
BOOTSTRAP_DRAWS = 2000
TINY = 1e-12  # keeps a ratio finite when the other-label KL is 0
# Before #15505, ``CausalScrub`` rounded each KL to 6 decimals. From this other-label KL on,
# that rounding changed a ratio by at most 1%, so the effect of the pole was measurable.
MEASURABLE = 1e-4


def eligible(data: dict) -> bool:
    """Find if a record can be scrubbed and is in one of the two groups.

    Args:
        data: The parsed record.

    Returns:
        True for a neuron-pole record whose verdict is VERIFIED or REJECTED and whose
        stored detection windows have at least one judge's answer.

    >>> w = {"judged": True}
    >>> rec = {"submission": {"identifier": {"neuron_idx": 3}},
    ...        "verdict": {"status": "VERIFIED", "explanation_scores": {
    ...            "detection_windows": [w]}}}
    >>> eligible(rec)
    True
    >>> eligible({**rec, "verdict": {**rec["verdict"], "status": "NEEDS_REVISION"}})
    False
    """
    verdict = data.get("verdict")
    if not isinstance(verdict, dict) or verdict.get("status") not in GROUPS:
        return False
    if "neuron_idx" not in data.get("submission", {}).get("identifier", {}):
        return False
    scores = verdict.get("explanation_scores")
    if not isinstance(scores, dict):
        return False
    return any(w.get("judged") is not None for w in scores.get("detection_windows") or [])


def records(root: Path) -> list[tuple[Path, str]]:
    """List the eligible records under ``root``, in model order and then path order.

    Args:
        root: Directory of the registry's experiment records.

    Returns:
        (path, model name) pairs, so that each model loads once.
    """
    found = []
    for path in sorted(root.glob(RECORDS)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if eligible(data):
            found.append((path, data["submission"]["identifier"]["model_name"]))
    return sorted(found, key=lambda item: (item[1], str(item[0])))


def ratio(numerator: float, denominator: float) -> float:
    """Divide two KLs, with a floor on the denominator.

    Args:
        numerator: The same-label or simulated KL.
        denominator: The other-label KL.

    Returns:
        The ratio. A value below 1 means the other label's value changes the output more.

    >>> ratio(1.0, 4.0)
    0.25
    >>> ratio(0.0, 0.0)
    0.0
    """
    return numerator / max(denominator, TINY)


def row(path: Path, root: Path, model: str, status: str, scrub) -> dict:
    """Build the output row of one record.

    Args:
        path: The record's path.
        root: Directory of the registry's experiment records.
        model: The record's model name.
        status: The record's verdict, VERIFIED or REJECTED.
        scrub: The ``CausalScrub`` result, or ``None`` when no target could be scrubbed.

    Returns:
        A JSON-ready dict. Its KL fields are ``None`` when ``scrub`` is ``None``.

    Examples:
        >>> r = row(Path("w/m/L1/N2-positive/e.json"), Path("w"), "m", "VERIFIED", None)
        >>> r["pole"], r["experiment"], r["same_kl"]
        ('m/L1/N2-positive', 'e', None)
    """
    base = {
        "record": path.as_posix(), "pole": path.parent.relative_to(root).as_posix(),
        "experiment": path.stem, "model": model, "verdict": status,
    }  # fmt: skip
    if scrub is None:
        return {**base, "targets": 0, "same_kl": None, "different_kl": None,
                "simulated_kl": None}  # fmt: skip
    return {
        **base, "targets": scrub.targets, "judged_active": scrub.judged_active,
        "judged_inactive": scrub.judged_inactive, "same_kl": scrub.same_kl,
        "different_kl": scrub.different_kl, "simulated_kl": scrub.simulated_kl,
    }  # fmt: skip


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Find the Mann–Whitney area under the ROC curve from ranks, with ties counted half.

    It gives the same value as ``harness.judge_scores.auroc``, but sorts once, so that
    thousands of bootstrap samples of a thousand rows stay fast.

    Args:
        scores: The predictor values.
        labels: True for the class that should score higher.

    Returns:
        The area, or ``None`` when a class has no member.

    Examples:
        >>> auroc([0.9, 0.8, 0.1], [True, False, False])
        1.0
        >>> auroc([1.0, 1.0], [True, False])
        0.5
        >>> auroc([1.0], [True]) is None
        True
    """
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # the mean rank of a run of ties
        i = j + 1
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    rank_sum = sum(r for r, y in zip(ranks, labels, strict=True) if y)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def measure(r: dict, name: str) -> float:
    """Read one measure of a row that has a scrubbing result.

    Args:
        r: An output row whose KL fields are set.
        name: A name in ``MEASURES``.

    Returns:
        The measure's value.

    Examples:
        >>> r = {"same_kl": 1.0, "different_kl": 2.0, "simulated_kl": 0.5}
        >>> measure(r, "same_over_different"), measure(r, "simulated_over_different")
        (0.5, 0.25)
        >>> measure(r, "same_not_below"), measure(r, "different_kl")
        (0.0, 2.0)
    """
    if name == "same_over_different":
        return ratio(r["same_kl"], r["different_kl"])
    if name == "simulated_over_different":
        return ratio(r["simulated_kl"], r["different_kl"])
    if name == "same_not_below":
        return float(r["same_kl"] >= r["different_kl"])
    return float(r[name])


def separation(rows: Sequence[dict], name: str, measure_fn=measure) -> float | None:
    """Find the AUROC of a measure for VERIFIED rows against REJECTED rows.

    Args:
        rows: Output rows with a scrubbing result.
        name: A name in ``MEASURES``.
        measure_fn: Callable ``(row, name) -> float``; defaults to :func:`measure`.

    Returns:
        The chance that a VERIFIED row has the lower value. 0.5 is chance. ``None`` when
        a group has no row.

    >>> rows = [{"verdict": "VERIFIED", "same_kl": 0.1, "different_kl": 1, "simulated_kl": 0},
    ...         {"verdict": "REJECTED", "same_kl": 0.9, "different_kl": 1, "simulated_kl": 0}]
    >>> separation(rows, "same_over_different")
    1.0
    """
    # A lower value predicts VERIFIED, so the score is the negated measure.
    scores = [-measure_fn(r, name) for r in rows]
    return auroc(scores, [r["verdict"] == "VERIFIED" for r in rows])


def bootstrap_ci(rows: Sequence[dict], name: str, draws: int = BOOTSTRAP_DRAWS,
                 seed: int = 0, measure_fn=measure) -> tuple[float, float] | None:  # fmt: skip
    """Find a 95% interval of the AUROC, with the poles resampled.

    One pole can have many records. Resampling the poles, not the records, keeps the
    repeated records of one pole from narrowing the interval.

    Args:
        rows: Output rows with a scrubbing result.
        name: A name in ``MEASURES``.
        draws: The number of bootstrap samples.
        seed: The seed of the resampling.
        measure_fn: Callable ``(row, name) -> float``; defaults to :func:`measure`.

    Returns:
        The 2.5th and 97.5th percentiles, or ``None`` when no sample has both groups.

    >>> rows = [{"pole": str(i), "verdict": v, "same_kl": s, "different_kl": 1,
    ...          "simulated_kl": 0} for i, (v, s) in enumerate(
    ...          [("VERIFIED", 0.1), ("VERIFIED", 0.2), ("REJECTED", 0.8), ("REJECTED", 0.9)])]
    >>> bootstrap_ci(rows, "same_over_different", draws=50)
    (1.0, 1.0)
    """
    by_pole: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_pole[r["pole"]].append(r)
    poles = sorted(by_pole)
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = [r for p in rng.choices(poles, k=len(poles)) for r in by_pole[p]]
        value = separation(sample, name, measure_fn=measure_fn)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]


def median(values: Sequence[float]) -> float:
    """Find the median of a list that is not empty.

    Args:
        values: The values.

    Returns:
        The middle value, or the mean of the two middle values.

    >>> median([3.0, 1.0, 2.0]), median([1.0, 2.0])
    (2.0, 1.5)
    """
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def share_below(rows: Sequence[dict]) -> float | None:
    """Find the share of rows whose same-label KL is below the other-label KL.

    Args:
        rows: Output rows with a scrubbing result.

    Returns:
        The share, rounded to 3 decimals, or ``None`` when ``rows`` is empty.

    Examples:
        >>> share_below([{"same_kl": 0.0, "different_kl": 1.0},
        ...              {"same_kl": 1.0, "different_kl": 1.0}])
        0.5
        >>> share_below([]) is None
        True
    """
    if not rows:
        return None
    return round(sum(r["same_kl"] < r["different_kl"] for r in rows) / len(rows), 3)


def summary(rows: Iterable[dict], draws: int = BOOTSTRAP_DRAWS) -> list[dict]:
    """Summarise the rows for each model, and for all models together.

    Args:
        rows: The output rows. Rows with no scrubbing result are counted, not measured.
        draws: The number of bootstrap samples for each interval.

    Returns:
        One dict per model and one for ``all``. Each dict has the group counts and the
        median ratios. It has the share of rows whose same-label KL is below the
        other-label KL: of all rows, of the rows with no tie, and of the rows with a
        measurable effect. It also has the AUROC and its interval for each measure.
    """
    rows = list(rows)
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    out = []
    for model, group in [*sorted(by_model.items()), ("all", rows)]:
        # A row with no target has no KL, so it is counted but not measured.
        scrubbed = [r for r in group if r["targets"]]
        entry: dict = {"model": model, "records": len(group), "scrubbed": len(scrubbed)}
        for status in GROUPS:
            mine = [r for r in scrubbed if r["verdict"] == status]
            key = status.lower()
            entry[f"{key}_n"] = len(mine)
            entry[f"{key}_poles"] = len({r["pole"] for r in mine})
            # Rounding makes ties among tiny KLs, so the share is also given without them.
            untied = [r for r in mine if r["same_kl"] != r["different_kl"]]
            measurable = [r for r in mine if r["different_kl"] >= MEASURABLE]
            entry[f"{key}_ties"] = len(mine) - len(untied)
            entry[f"{key}_measurable"] = len(measurable)
            for suffix, subset in (("", mine), ("_untied", untied), ("_measurable", measurable)):
                entry[f"{key}_same_below_different{suffix}"] = share_below(subset)
            for name in MEASURES[:2]:
                entry[f"{key}_median_{name}"] = (
                    round(median([measure(r, name) for r in mine]), 4) if mine else None
                )
        for name in MEASURES:
            value = separation(scrubbed, name)
            ci = bootstrap_ci(scrubbed, name, draws) if value is not None else None
            entry[f"auroc_{name}"] = None if value is None else round(value, 3)
            entry[f"ci_{name}"] = None if ci is None else [round(c, 3) for c in ci]
        out.append(entry)
    return out


def scrub_record(path: Path, runner):
    """Scrub one record's stored detection windows.

    Args:
        path: The record's path.
        runner: The ``NeuronHookRunner`` of the record's model.

    Returns:
        The record's verdict and the ``CausalScrub`` result, which can be ``None``.
    """
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.patching.scrubbing import causal_scrub
    from openinterpretability.harness.units import submission_unit

    record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
    scores = record.verdict.explanation_scores
    unit = submission_unit(record.submission)
    return record.verdict.status, causal_scrub(runner, unit, scores.detection_windows,
                                               scores.seed)  # fmt: skip


@click.group()
def cli() -> None:
    """Calibrate causal scrubbing on the stored records (#8747)."""


@cli.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
@click.option("--model", "models", multiple=True, help="Only these models (repeatable).")
def run(out: Path, device: str, dtype: str, models: tuple[str, ...]) -> None:
    """Scrub every eligible record, and append one row per record to ``out``.

    A record that ``out`` has already is skipped, so a stopped run continues. Only one
    model is in memory at a time.

    Args:
        out: JSONL path to append the output rows to.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.
        models: When given, only records of these models.
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.schemas import AuditRecord

    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["record"] for line in out.read_text(encoding="utf-8").splitlines()}
    todo = [(p, m) for p, m in records(EXPERIMENTS)
            if p.as_posix() not in done and (not models or m in models)]  # fmt: skip
    click.echo(f"{len(todo)} records to scrub ({len(done)} done already)")
    loaded, runner, start = None, None, time.monotonic()
    for i, (path, model) in enumerate(todo, start=1):
        if model != loaded:
            runner = None  # release the last model before the next one loads
            ident = AuditRecord.model_validate_json(
                path.read_text(encoding="utf-8")
            ).submission.identifier
            loaded, runner = model, _load_unit_runner(ident, device, dtype)
        status, scrub = scrub_record(path, runner)
        result = row(path, EXPERIMENTS, model, status, scrub)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        elapsed = time.monotonic() - start
        eta = elapsed / i * (len(todo) - i)
        click.echo(f"[{i}/{len(todo)}] {result['pole']} {status} same={result['same_kl']} "
                   f"diff={result['different_kl']} sim={result['simulated_kl']} "
                   f"(ETA {eta / 60:.1f} min)")  # fmt: skip


@cli.command()
@click.argument("rows_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Also write the summary as JSON here.")  # fmt: skip
@click.option("--draws", default=BOOTSTRAP_DRAWS, show_default=True,
              help="Bootstrap samples for each interval.")  # fmt: skip
def summarise(rows_path: Path, out: Path | None, draws: int) -> None:
    """Print the separation of VERIFIED and REJECTED records for each model.

    Args:
        rows_path: The JSONL rows that ``run`` wrote.
        out: When given, a JSON path for the summary.
        draws: The number of bootstrap samples for each interval.
    """
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    result = summary((json.loads(line) for line in lines if line.strip()), draws)
    text = json.dumps(result, indent=2)
    click.echo(text)
    if out is not None:
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli()
