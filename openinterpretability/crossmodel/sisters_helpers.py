"""Private data, row, and view helpers for :mod:`openinterpretability.crossmodel.sisters`."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.crossmodel.sisters import SisterRow

# A linked pole that isn't a sister reaches an agent's prompt only from this correlation:
# weaker links mostly join unrelated features (r ≈ 0.1 between a preposition pole and a
# body-region pole), and would mislead more than help.
MIN_PROMPT_PEARSON = 0.5

INTRO = (
    "Neurons in other models whose activity over the corpus correlates with this pole's "
    "(`open-interpretability sisters`: r is the Pearson correlation of the two poles' "
    "strengths where both models have read the same text; a sister is a mutual best match, "
    "each the other's best partner, above what a random rotation of the layer reaches), "
    "and what this registry's experiments concluded about them. A correlated neuron may "
    "encode a related feature rather than the same one."
)
ADVICE = {
    "proposer": "Treat them as leads: ground the hypothesis in this pole's own evidence above.",
    "reviewer": "Where the hypothesis and a correlated neuron's explanation differ, write "
    "probes that tell them apart; where they agree, the shared account may still be too "
    "broad or too narrow.",
}


def _verified_poles_by_model(
    records: Sequence[AuditRecord], errata: Sequence, model_names: set[str]
) -> dict[str, dict]:
    """Return ``{model_name: {slug: (identifier, revisions)}}`` from one tree build.

    Args:
        records: Audit records used to build the model tree once.
        errata: Errata entries applied when computing pole standings.
        model_names: Target model names to collect VERIFIED poles for.
    """
    from openinterpretability.builder.registry.tree import build_tree

    revisions: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        prov = r.submission.provenance
        revisions[r.submission.identifier.slug][prov.model_revision if prov else None] += 1
    out: dict[str, dict] = {name: {} for name in model_names}
    for model in build_tree(records, errata):
        if model.name not in out:
            continue
        for layer in model.layers:
            for node in layer.units:
                for standing in node.standings.values():
                    if node.is_neuron and standing.verified:
                        ident = standing.lead.record.submission.identifier
                        out[model.name][ident.slug] = (ident, revisions[ident.slug])
    return out


def _pinned(revisions) -> str | None:
    """Return the most common non-null revision from ``revisions``.

    Args:
        revisions: Counter mapping revision strings or ``None`` to counts.
    """
    pinned = [(n, r) for r, n in revisions.items() if r is not None]
    return max(pinned)[1] if pinned else None


def _jobs(todo, verified_by_model: dict, done: set, echo: Callable[[str], None]):
    """Return a search job for each pair in ``todo`` with poles that have no row yet.

    Args:
        todo: Sequence of ``(model, other)`` pairs.
        verified_by_model: ``{model: {slug: (identifier, revisions)}}`` of VERIFIED poles.
        done: The ``(slug, other)`` pairs that already have a row.
        echo: Progress logging callable receiving status lines.

    Returns:
        The jobs, and ``{id(job): {unit: slug}}``.
    """
    from openinterpretability.harness.sister_passes import Job

    jobs, slugs = [], {}
    for model_name, other in todo:
        verified = verified_by_model[model_name]
        poles = {s: v for s, v in verified.items() if (s, other) not in done}
        if not poles:
            continue
        revision = _pinned(sum((revisions for _, revisions in poles.values()), Counter()))
        units = {(i.layer, i.neuron_idx, i.pole): slug for slug, (i, _) in poles.items()}
        echo(f"{len(units)} VERIFIED poles of {model_name} against {other}")
        jobs.append(Job((model_name, revision), (other, None), list(units), other_name=other))
        slugs[id(jobs[-1])] = units
    return jobs, slugs


def _common(job, corpus: str, corpus_sha256: str) -> dict:
    """The fields that every row of one pair shares.

    Args:
        job: Completed search job holding metadata and counts.
        corpus: Corpus name stored in each row.
        corpus_sha256: SHA-256 hash of the corpus.
    """
    return {
        "other": job.other[0],
        "model_revision": job.source_revision or job.source[1],
        "other_revision": job.other_revision or job.other[1],
        "corpus": corpus,
        "corpus_sha256": corpus_sha256,
        "tokens": job.tokens,
        "coverage": round(job.tokens / max(job.readable, 1), 4),
        "layers": job.source_layers,
        "other_layers": job.other_layers,
    }


def _row(slug: str, prefix: str, found, common: dict) -> SisterRow:
    """Make a :class:`SisterRow` from one pole's result of ``find_sisters``.

    ``find_sisters`` is :func:`~openinterpretability.harness.sisters.find_sisters`. ``prefix`` is
    the source model's slug.

    Args:
        slug: Pole slug in the source model.
        prefix: Slug prefix of the source model.
        found: Search result object for this pole.
        common: Shared metadata fields for the row.
    """
    from openinterpretability.crossmodel.sisters import SisterMatch, SisterRow

    matches = [
        SisterMatch(
            layer=m.layer,
            neuron_idx=m.neuron_idx,
            pole=m.pole,
            pearson=round(m.pearson, 4),
            back_slug=f"{prefix}/L{found.back[i].layer}/N{found.back[i].neuron_idx}-{found.back[i].pole}",
            back_pearson=round(found.back[i].pearson, 4),
        )
        for i, m in enumerate(found.matches)
    ]
    key = "rotated_estimate" if found.estimate else "rotated"
    return SisterRow(slug=slug, matches=matches, **{key: round(found.rotated, 4)}, **common)


def _write_sister_rows(out: Path, job, units: dict, corpus: str, corpus_sha256: str) -> None:
    """Append the rows of one complete search job to ``out``, and flush them to the disk.

    Args:
        out: Output JSONL path to append the rows to.
        job: Completed search job holding found matches.
        units: Mapping from each of the job's units to its pole slug.
        corpus: Corpus name stored in each output row.
        corpus_sha256: SHA-256 hash of the corpus stored in each row.
    """
    common = _common(job, corpus, corpus_sha256)
    prefix = model_slug(job.source[0])
    rows = sorted(units.items(), key=lambda u: u[1])
    with out.open("a") as f:
        f.writelines(
            _row(slug, prefix, job.found[u], common).model_dump_json() + "\n" for u, slug in rows
        )


def _outgoing_views(slug: str, rows: dict, studied: set, tests: dict) -> list[dict]:
    """Build outgoing sister row view dicts for ``slug``.

    Args:
        slug: Pole slug to build outgoing match views for.
        rows: Mapping from pole slug to its outgoing sister rows.
        studied: Set of neuron page hrefs present in the registry.
        tests: Mapping from sister-study pair to status.
    """
    from openinterpretability.builder.hrefs import sister_match_href
    from openinterpretability.crossmodel.sisters import pole_href

    out = []
    for row in rows.get(slug, []):
        matches = []
        for m in row.matches:
            href = pole_href(m.slug(row.other))
            matches.append(
                {
                    "m": m,
                    "href": href if href in studied else None,
                    "mutual": m.back_slug == slug,
                    "tested": tests.get((m.slug(row.other), slug)),
                }
            )
        match = row.sister and sister_match_href(slug, row.sister.slug(row.other))
        out.append({"row": row, "matches": matches, "sister": row.sister, "match": match})
    return out


def _incoming_views(slug: str, named_by: dict, studied: set, tests: dict) -> list[dict]:
    """Build incoming sister row view dicts for poles that name ``slug`` as a match.

    Args:
        slug: Pole slug to build incoming match views for.
        named_by: Mapping from pole slug to rows that match it.
        studied: Set of neuron page hrefs present in the registry.
        tests: Mapping from sister-study pair to status.
    """
    from openinterpretability.builder.hrefs import sister_match_href
    from openinterpretability.crossmodel.sisters import pole_href

    back = []
    for row in named_by.get(slug, []):
        m = next(m for m in row.matches if m.slug(row.other) == slug)
        href = pole_href(row.slug)
        tested = tests.get((slug, row.slug))
        mine = row.sister is not None and row.sister.slug(row.other) == slug
        match = mine and sister_match_href(slug, row.slug)  # its page (#6639)
        back.append({"row": row, "m": m, "href": href if href in studied else None,
                     "tested": tested, "match": match})  # fmt: skip
    return back


def _linked(slug: str, rows: dict, named_by: dict) -> list[tuple[str, float, bool]]:
    """Return ``(other pole's slug, r, sister)`` for each pole linked to ``slug``.

    Only links strong enough to show an agent are included. That is a sister either way,
    or a match with r of at least :data:`MIN_PROMPT_PEARSON`.

    Args:
        slug: Pole slug to collect linked poles for.
        rows: Mapping from pole slug to outgoing sister rows.
        named_by: Mapping from pole slug to incoming sister rows.
    """
    out = []
    for row in rows.get(slug, []):
        for m in row.matches:
            sister = row.sister is m
            if sister or m.pearson >= MIN_PROMPT_PEARSON:
                out.append((m.slug(row.other), m.pearson, sister))
    for row in named_by.get(slug, []):
        m = next(m for m in row.matches if m.slug(row.other) == slug)
        sister = row.sister is m
        if sister or m.pearson >= MIN_PROMPT_PEARSON:
            out.append((row.slug, m.pearson, sister))
    return out


def _records_of(wiki_dir: Path, slugs) -> list[AuditRecord]:
    """Return archived records of poles named by ``slugs``. Each slug is a folder.

    Args:
        wiki_dir: Wiki directory holding the experiments folder.
        slugs: Pole slugs whose JSON records to load.
    """
    from openinterpretability.core.paths import experiments_dir

    root = experiments_dir(wiki_dir)
    return [
        AuditRecord.model_validate_json(p.read_bytes())
        for slug in sorted(slugs)
        for p in sorted((root / slug).glob("*.json"))
    ]
