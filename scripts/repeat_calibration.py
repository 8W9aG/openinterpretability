"""Calibrate the repeat check's threshold (issue #8912).

``openinterpretability/loops/repeat_check.py`` refuses a hypothesis whose explanation is too
close to an explanation that a review already REJECTED on the same unit. This script
measures the cosines that set the threshold, from the registry's records:

* ``later``: for each attempt with an earlier REJECTED attempt on its unit, the highest
  cosine to those attempts. This is what the check sees.
* ``other units``: the cosines of random pairs of explanations from different units. Two
  explanations of different units are not repeats, so the threshold must sit above
  nearly all of them.

It prints percentiles of both and the share of each at or above some thresholds. It also
prints the cosines of the near-copies that the issue names.

    uv run python scripts/repeat_calibration.py --wiki-dir wiki
"""

from __future__ import annotations

import random
from pathlib import Path

import click
import torch

from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.harness.explanation_scores import DEFAULT_EMBEDDING_MODEL, embed
from openinterpretability.loops.repeat_check import REPEAT_THRESHOLD

PAIRS = 200_000  # random pairs of explanations from different units
SEED = 0
QUANTILES = (0.5, 0.9, 0.99, 0.999, 0.9999)
CUTS = (0.8, 0.85, 0.9, 0.95)  # the thresholds whose shares are printed
N594 = "EleutherAI--pythia-70m/L3/N594-positive"
# The near-copies on N594 that issue #8912 names: each pair has the same idea twice.
NEAR_COPIES = (
    ("20261203T125912Z", "20261203T132622Z"),
    ("20261203T180434Z", "20261203T183440Z"),
)


def read_units(wiki_dir: Path) -> dict[str, list[tuple[str, str, str]]]:
    """Return each unit's attempts, oldest first: (experiment ID, verdict, explanation).

    Args:
        wiki_dir: The registry root that holds ``experiments/``.

    Returns:
        The attempts by unit slug. A file that is not a reviewed record is skipped.
    """
    units: dict[str, list[tuple[str, str, str]]] = {}
    root = experiments_dir(wiki_dir)
    for path in sorted(root.glob("**/*.json")):
        try:
            record = AuditRecord.model_validate_json(path.read_bytes())
        except ValueError:
            continue  # not an audit record
        if record.verdict is None:
            continue
        slug = path.parent.relative_to(root).as_posix()
        text = record.submission.natural_language_explanation
        units.setdefault(slug, []).append((path.stem, record.verdict.status, text))
    return units


def later_attempts(units, vectors, index) -> tuple[list[tuple[str, str, str, float]], int]:
    """Return each later attempt's highest cosine to an earlier REJECTED one on its unit.

    An attempt with the same explanation, word for word, as an earlier one is a second
    review of one submission (``independent_review``, ``replicate``). It runs
    ``open-interpretability review``, not ``audit``, so the check never sees it. It is
    left out and counted.

    Args:
        units: Each unit's attempts, oldest first, from :func:`read_units`.
        vectors: The unit-length embedding of each attempt's explanation.
        index: The row of ``vectors`` for each (slug, experiment ID).

    Returns:
        ``(rows, copies)``: a row (slug, experiment ID, verdict, cosine) for each later
        attempt, and the number of attempts left out.
    """
    rows, copies = [], 0
    for slug, attempts in units.items():
        rejected: list[int] = []
        seen: set[str] = set()
        for ident, status, text in attempts:
            i = index[slug, ident]
            if text in seen:
                copies += 1
                continue
            seen.add(text)
            if rejected:
                rows.append((slug, ident, status, float((vectors[rejected] @ vectors[i]).max())))
            if status == "REJECTED":
                rejected.append(i)
    return rows, copies


def verdicts_by_band(rows) -> str:
    """Return the verdicts of the later attempts in each band of cosine, on one line.

    Args:
        rows: The rows from :func:`later_attempts`. The bands end at each of ``CUTS``.

    Returns:
        Each band with the count of each verdict in it.
    """
    edges = (0.0, *CUTS, 1.01)
    parts = []
    for low, high in zip(edges, edges[1:], strict=False):
        band = [status for *_, status, cosine in rows if low <= cosine < high]
        counts = ", ".join(f"{s} {band.count(s)}" for s in sorted(set(band)))
        parts.append(f"[{low:.2f}, {min(high, 1):.2f}): {counts or 'none'}")
    return "; ".join(parts)


def quantiles(values: torch.Tensor) -> str:
    """Return the percentiles of ``values`` on one line.

    Args:
        values: The cosines.

    Returns:
        Each of ``QUANTILES`` with its value.
    """
    cuts = torch.quantile(values, torch.tensor(QUANTILES, dtype=values.dtype))
    return ", ".join(f"p{q * 100:g} {c:.3f}" for q, c in zip(QUANTILES, cuts.tolist(), strict=True))


@click.command()
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--model", "model_name", default=DEFAULT_EMBEDDING_MODEL, show_default=True)
def main(wiki_dir: Path, model_name: str) -> None:
    """Print the cosines that set ``REPEAT_THRESHOLD``.

    Args:
        wiki_dir: The registry root.
        model_name: The sentence encoder, the one that the check uses.
    """
    units = read_units(wiki_dir)
    rows = [(slug, *attempt) for slug, attempts in units.items() for attempt in attempts]
    click.echo(f"{len(rows)} attempts on {len(units)} units")
    vectors = embed(model_name, [text for *_, text in rows])
    index = {(slug, ident): i for i, (slug, ident, *_) in enumerate(rows)}
    later, copies = later_attempts(units, vectors, index)
    later_t = torch.tensor([cosine for *_, cosine in later])
    # The null: random pairs from different units, which are never repeats.
    rng = random.Random(SEED)
    left, right = [], []
    while len(left) < PAIRS:
        a, b = rng.randrange(len(rows)), rng.randrange(len(rows))
        if rows[a][0] != rows[b][0]:
            left.append(a)
            right.append(b)
    other = (vectors[left] * vectors[right]).sum(-1)
    click.echo(f"other units ({PAIRS} pairs): {quantiles(other)}")
    click.echo(f"{copies} attempts repeat an earlier explanation word for word (left out)")
    click.echo(f"later attempts ({len(later)}), highest cosine to a REJECTED one: ")
    click.echo(f"  {quantiles(later_t)}")
    click.echo(f"verdicts by that cosine: {verdicts_by_band(later)}")
    # What each threshold would refuse: later attempts, against pairs that are no repeats.
    for cut in sorted({*CUTS, REPEAT_THRESHOLD}):
        share_later = float((later_t >= cut).float().mean())
        share_other = float((other >= cut).float().mean())
        click.echo(f"at {cut:.3f}: {share_later:.2%} of later attempts, {share_other:.4%} of pairs")
    for a, b in NEAR_COPIES:
        if (N594, a) in index and (N594, b) in index:
            cos = float(vectors[index[N594, a]] @ vectors[index[N594, b]])
            click.echo(f"N594 {a} / {b}: {cos:.3f}")
    for ident, status, cosine in (row[1:] for row in later if row[0] == N594):
        click.echo(f"N594 {ident} {status}: highest cosine to a REJECTED one {cosine:.3f}")


if __name__ == "__main__":
    main()
