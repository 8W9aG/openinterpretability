"""Replay one unit's attempts through the repeat check and the planner (issue #8912).

For each attempt on the unit, oldest first, it prints:

* the verdict;
* the result of the repeat check (``openinterpretability.loops.repeat_check``):

  * ``review``: the explanation is an earlier one, word for word. That is a second
    review of one submission, which ``audit`` never sees.
  * ``exempt``: the attempt revises a NEEDS_REVISION record, or it is a sister study.
  * Otherwise, the highest cosine to an earlier REJECTED explanation. At
    ``REPEAT_THRESHOLD`` or more, the line says ``REFUSED``.

* what the planner (``planner.candidates_for``) offers on the unit after the attempt,
  and its exhaustion reason (#8947).

    uv run python scripts/redraw_history.py --wiki-dir wiki
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import click

from openinterpretability.core.errata import load_errata
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.harness.explanation_scores import DEFAULT_EMBEDDING_MODEL, embed
from openinterpretability.loops.repeat_check import EXEMPT, REJECTED, REPEAT_THRESHOLD
from openinterpretability.planning.planner import candidates_for
from openinterpretability.planning.planner_states import states_of, studied

N594 = "EleutherAI--pythia-70m/L3/N594-positive"


def read_attempts(wiki_dir: Path, slug: str) -> list[tuple[Path, AuditRecord]]:
    """Return the unit's reviewed records with their paths, oldest first.

    Args:
        wiki_dir: The registry root that holds ``experiments/``.
        slug: The unit's slug.

    Returns:
        The (path, record) pairs. A file that is not a reviewed record is skipped.
    """
    pairs = []
    for path in sorted((experiments_dir(wiki_dir) / slug).glob("*.json")):
        try:
            record = AuditRecord.model_validate_json(path.read_bytes())
        except ValueError:
            continue  # not an audit record
        if record.verdict is not None:
            pairs.append((path, record))
    return pairs


def repeat_checks(pairs, vectors) -> list[str]:
    """Return the repeat check's result for each attempt, as the replay prints it.

    Args:
        pairs: The unit's (path, record) pairs, oldest first.
        vectors: The unit-length embedding of each attempt's explanation, in that order.

    Returns:
        ``review``, ``exempt``, ``-`` (no earlier REJECTED attempt), or the highest cosine
        to an earlier REJECTED attempt, with `` REFUSED`` when it reaches the threshold.
    """
    results, seen, rejected = [], set(), []
    status = {path.stem: record.verdict.status for path, record in pairs}
    for i, (_, record) in enumerate(pairs):
        sub = record.submission
        text = sub.natural_language_explanation
        superseded = Path(sub.supersedes).stem if sub.supersedes else None
        if text in seen:
            results.append("review")
        elif sub.sister_of or status.get(superseded) == EXEMPT:
            results.append("exempt")
        elif not rejected:
            results.append("-")
        else:
            cosine = float((vectors[rejected] @ vectors[i]).max())
            results.append(f"{cosine:.3f}" + (" REFUSED" if cosine >= REPEAT_THRESHOLD else ""))
        seen.add(text)
        if record.verdict.status == REJECTED:
            rejected.append(i)
    return results


def offers(pairs, errata, slugs: set[str], now: datetime) -> list[tuple[str, str]]:
    """Return what the planner offers on the unit after each attempt, and its exhaustion.

    Args:
        pairs: The unit's (path, record) pairs, oldest first.
        errata: The registry's errata (``load_errata``).
        slugs: The studied units (``planner_states.studied``), for the opposite pole.
        now: The time of the draw, for the decay of the weights.

    Returns:
        One (kinds, exhaustion reason or ``""``) pair per attempt.
    """
    rows = []
    for i in range(1, len(pairs) + 1):
        state = next(iter(states_of(pairs[:i], errata).values()))
        kinds = sorted({c.kind for c in candidates_for(state, slugs, [], now)})
        rows.append((", ".join(kinds) or "none", state.exhausted or ""))
    return rows


@click.command()
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--slug", default=N594, show_default=True)
@click.option("--model", "model_name", default=DEFAULT_EMBEDDING_MODEL, show_default=True)
def main(wiki_dir: Path, slug: str, model_name: str) -> None:
    """Print the replay of one unit's attempts.

    Args:
        wiki_dir: The registry root.
        slug: The unit's slug.
        model_name: The sentence encoder, the one that the repeat check uses.
    """
    pairs = read_attempts(wiki_dir, slug)
    if not pairs:
        raise click.ClickException(f"no reviewed record for {slug}")
    vectors = embed(model_name, [r.submission.natural_language_explanation for _, r in pairs])
    checks = repeat_checks(pairs, vectors)
    root = experiments_dir(wiki_dir)
    folders = {p.parent.relative_to(root).as_posix() for p in root.glob("**/*.json")}
    slugs = studied(dict.fromkeys(folders), wiki_dir)  # with the units that a scan stopped on
    now = pairs[-1][1].verdict.timestamp or datetime.now(UTC)
    rows = offers(pairs, load_errata(wiki_dir), slugs, now)
    click.echo(f"{len(pairs)} attempts on {slug}; repeat threshold {REPEAT_THRESHOLD}")
    for n, row in enumerate(zip(pairs, checks, rows, strict=True), 1):
        (path, record), check, (kinds, why) = row
        status = record.verdict.status
        click.echo(f"{n:>2} {path.stem} {status:<14} repeat {check:<14} then {kinds}  {why}")


if __name__ == "__main__":
    main()
