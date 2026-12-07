"""Sister neurons across models (`open-interpretability sisters`).

This takes every VERIFIED neuron pole of a model. It finds the poles of another model
whose activity over the corpus correlates best with it. Each match has its own best
partner back in the first model, and a rotated-basis reference
(:mod:`openinterpretability.harness.sisters`). The models may tokenize differently. So they are
compared where both have read the same text. Rows go to
``docs/analyses/sister-neurons.jsonl``, one per pole and other model.

A *sister* is a mutual best match above the rotated reference: a candidate for the same
feature in both models. Whether the two do represent the same concept is a further
experiment: the pole's explanation tested on its sister. A row is observational evidence
for that. Reported, not gated.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from openinterpretability.core.fence import fence
from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.schemas import AuditRecord, Pole
from openinterpretability.core.strict import StrictModel

DEFAULT_PATH = Path("docs/analyses/sister-neurons.jsonl")

# Models searched for a model's sisters, besides the registry's other models. Each is a
# larger sibling of the same family, which the registry doesn't audit.
SIBLINGS = {"Qwen/Qwen2.5-0.5B": ("Qwen/Qwen2.5-1.5B",)}


class SisterMatch(StrictModel):
    """A pole of the other model, and how its activity correlates with the source pole's.

    ``back`` is its best partner among all of the source model's poles.
    """

    layer: int
    neuron_idx: int
    pole: Pole
    pearson: float
    back_slug: str
    back_pearson: float

    def slug(self, other: str) -> str:
        """This pole's slug in model ``other``."""
        return f"{model_slug(other)}/L{self.layer}/N{self.neuron_idx}-{self.pole}"


class SisterRow(StrictModel):
    """One VERIFIED pole against one other model.

    ``matches`` are its best-correlated poles there, strongest first. ``rotated`` is the
    best correlation that it reaches with a unit of a random rotation of the first
    match's layer. Rows since #8284 store ``rotated_estimate`` instead: the formula's
    estimate of that value (``harness/sister_reference.py``), which runs a little low.
    :attr:`reference` gives whichever the row has. ``tokens`` positions were paired.
    They are the share ``coverage`` of the source model's positions, with each text's
    first token left out.
    ``layers`` and ``other_layers`` are the two models' depths, so a pole's relative depth
    is known for a model the registry has no page for.
    ``rotation_seed`` is ``legacy`` on rows measured before #3699, else null (#9040).
    """

    slug: str
    other: str
    model_revision: str | None
    other_revision: str | None
    corpus: str
    corpus_sha256: str
    tokens: int
    coverage: float
    matches: list[SisterMatch]
    rotated: float | None = None
    rotated_estimate: float | None = None
    layers: int | None = None
    other_layers: int | None = None
    rotation_seed: Literal["legacy"] | None = None

    @property
    def reference(self) -> float:
        """The reference a sister must beat: the measured value, else the estimate."""
        return self.rotated if self.rotated is not None else (self.rotated_estimate or 0.0)

    @property
    def estimated(self) -> bool:
        """Whether :attr:`reference` is the formula's estimate, not a measured rotation."""
        return self.rotated is None

    @property
    def top(self) -> SisterMatch | None:
        """The best match, or ``None`` when there are no matches."""
        return self.matches[0] if self.matches else None

    @property
    def mutual(self) -> bool:
        """The best match's own best partner is this pole."""
        return self.top is not None and self.top.back_slug == self.slug

    @property
    def sister(self) -> SisterMatch | None:
        """The best match, if it is mutual and beats the rotated reference."""
        top = self.top
        return top if self.mutual and top.pearson > self.reference else None


def load_rows(path: Path | None = DEFAULT_PATH) -> dict[str, list[SisterRow]]:
    """The rows in ``path`` by pole slug; empty if it doesn't exist."""
    out: dict[str, list[SisterRow]] = defaultdict(list)
    if path is None or not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = SisterRow.model_validate_json(line)
            out[row.slug].append(row)
    return out


def sort_rows(path: Path) -> None:
    """Rewrite ``path`` in a stable order, so reruns that append don't churn the diff."""
    rows = sorted(
        (r for rows in load_rows(path).values() for r in rows), key=lambda r: (r.slug, r.other)
    )
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def verified_poles(records: Sequence[AuditRecord], errata: Sequence, model_name: str):
    """Return ``{slug: (identifier, revision)}`` for each VERIFIED pole of ``model_name``.

    Standing uses the site's rule, with ``errata`` applied. The revision is the model
    revision that the pole's records pin most often.
    """
    from openinterpretability.builder.tree import build_tree

    revisions: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        prov = r.submission.provenance
        revisions[r.submission.identifier.slug][prov.model_revision if prov else None] += 1
    out = {}
    for model in build_tree(records, errata):
        if model.name != model_name:
            continue
        for layer in model.layers:
            for node in layer.units:
                for standing in node.standings.values():
                    if node.is_neuron and standing.verified:
                        ident = standing.lead.record.submission.identifier
                        out[ident.slug] = (ident, revisions[ident.slug])
    return out


def _pinned(revisions) -> str | None:
    pinned = [(n, r) for r, n in revisions.items() if r is not None]
    return max(pinned)[1] if pinned else None


def pairs(models: Sequence[str]) -> list[tuple[str, str]]:
    """Every ordered pair of ``models``, and each with its :data:`SIBLINGS`."""
    out = [(a, b) for a in models for b in models if a != b]
    out += [(a, b) for a in models for b in SIBLINGS.get(a, ()) if b not in models]
    return sorted(out)


def sisters(
    records: Sequence[AuditRecord],
    load_runner: Callable[[str, str | None], object],
    out: Path,
    texts: Sequence[str],
    todo: Sequence[tuple[str, str]],
    *,
    corpus: str,
    corpus_sha256: str,
    errata: Sequence,
    k: int = 5,
    echo: Callable[[str], None] = print,
) -> dict[tuple[str, str], int]:
    """Append a row to ``out`` for each VERIFIED pole without one yet, for each pair.

    ``todo`` holds (model, other) pairs. The rows of a pair are for ``other``. One search
    covers every pair (:mod:`openinterpretability.harness.sister_passes`), and ``load_runner`` is
    called once per model and stage. ``errata`` decide which poles stand VERIFIED, as on
    the site. Returns how many rows each pair got.
    """
    from openinterpretability.harness.sister_passes import Job, search
    from openinterpretability.harness.sister_reference import check_line

    done = {(r.slug, r.other) for rows in load_rows(out).values() for r in rows}
    jobs, slugs = [], {}
    for model_name, other in todo:
        verified = verified_poles(records, errata, model_name)
        poles = {s: v for s, v in verified.items() if (s, other) not in done}
        if not poles:
            continue
        revision = _pinned(sum((revisions for _, revisions in poles.values()), Counter()))
        units = {(i.layer, i.neuron_idx, i.pole): slug for slug, (i, _) in poles.items()}
        echo(f"{len(units)} VERIFIED poles of {model_name} against {other}")
        jobs.append(Job((model_name, revision), (other, None), list(units), other_name=other))
        slugs[id(jobs[-1])] = units
    if jobs:
        search(
            jobs, load_runner, texts, k=k, progress=lambda stage, n: echo(f"{stage}: {n} positions")
        )
        for job in jobs:
            if job.check is not None:
                echo(check_line(job.other[0], *job.check))
    out.parent.mkdir(parents=True, exist_ok=True)
    wrote = {pair: 0 for pair in todo}
    with out.open("a") as f:
        for job in jobs:
            common = _common(job, corpus, corpus_sha256)
            prefix = model_slug(job.source[0])
            for unit, slug in sorted(slugs[id(job)].items(), key=lambda u: u[1]):
                f.write(_row(slug, prefix, job.found[unit], common).model_dump_json() + "\n")
            wrote[(job.source[0], job.other[0])] = len(job.units)
    return wrote


def _common(job, corpus: str, corpus_sha256: str) -> dict:
    """The fields that every row of one pair shares."""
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
    """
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


def by_match_slug(rows: dict[str, list[SisterRow]]) -> dict[str, list[SisterRow]]:
    """The rows naming each pole as a match, so the matched pole's page can link back."""
    out: dict[str, list[SisterRow]] = defaultdict(list)
    for rs in rows.values():
        for row in rs:
            for m in row.matches:
                out[m.slug(row.other)].append(row)
    return out


def pole_href(slug: str) -> str:
    """A pole slug's neuron page: ``M/L3/N7-positive`` → ``models/M/L3/N7.html``."""
    from openinterpretability.builder.tree import neuron_href

    model, layer, unit = slug.split("/")
    return neuron_href(model, int(layer[1:]), int(unit[1:].split("-")[0]))


def sister_view(
    model_slug_: str, neuron, rows: dict, named_by: dict, studied: set, tests: dict | None = None
) -> list[dict]:
    """Return each pole's matches for a neuron page.

    ``matches`` are its best-correlated poles in other models. ``named_by`` are the poles
    of other models that name it as one of theirs (from :func:`by_match_slug`). Each
    links to its page where the registry has one. Each also carries the verdict of a
    sister study between the two (``tests``, from :func:`sister_tests`), if any.
    """
    from openinterpretability.builder.hrefs import sister_match_href

    tests = tests or {}
    if not neuron.is_neuron:
        return []
    poles = []
    for pole in neuron.sides:
        slug = f"{model_slug_}/L{neuron.layer}/N{neuron.idx}-{pole}"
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
        back = []
        for row in named_by.get(slug, []):
            m = next(m for m in row.matches if m.slug(row.other) == slug)
            href = pole_href(row.slug)
            tested = tests.get((slug, row.slug))
            mine = row.sister is not None and row.sister.slug(row.other) == slug
            match = mine and sister_match_href(slug, row.slug)  # its page (#6639)
            back.append({"row": row, "m": m, "href": href if href in studied else None,
                         "tested": tested, "match": match})  # fmt: skip
        if out or back:
            poles.append({"pole": pole, "rows": out, "named_by": back})
    return poles


def pole_findings(records: Sequence[AuditRecord], errata: Sequence) -> dict[str, tuple[str, str]]:
    """Return ``{slug: (status, explanation)}`` for every studied neuron pole.

    That is its standing, with ``errata`` applied, and the explanation of the experiment
    that the standing rests on.
    """
    from openinterpretability.builder.tree import build_tree

    out = {}
    for model in build_tree(records, errata):
        for layer in model.layers:
            for node in layer.units:
                if not node.is_neuron:
                    continue
                for standing in node.standings.values():
                    sub = standing.lead.record.submission
                    out[sub.identifier.slug] = (standing.status, sub.natural_language_explanation)
    return out


# A linked pole that isn't a sister reaches an agent's prompt only from this correlation:
# weaker links mostly join unrelated features (r ≈ 0.1 between a preposition pole and a
# body-region pole), and would mislead more than help.
MIN_PROMPT_PEARSON = 0.5


def _linked(slug: str, rows: dict, named_by: dict) -> list[tuple[str, float, bool]]:
    """Return ``(other pole's slug, r, sister)`` for each pole linked to ``slug``.

    Only links strong enough to show an agent are included. That is a sister either way,
    or a match with r of at least :data:`MIN_PROMPT_PEARSON`.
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


def format_sisters(slug: str, rows: dict, findings: dict, role: str, exclude=()) -> str:
    """Return the prompt section on ``slug``'s studied sister neurons for ``role``.

    ``role`` is proposer or reviewer. The sisters are strongest first. ``exclude`` is
    left out: it is the pole that a sister study tests, whose explanation is the
    hypothesis. Returns "" if none is left.
    """
    best: dict[str, tuple[float, bool]] = {}
    for other, r, sister in _linked(slug, rows, by_match_slug(rows)):
        if other in exclude:
            continue
        if other in findings and (other not in best or r > best[other][0]):
            best[other] = (r, sister)
    lines = []
    for other, (r, sister) in sorted(best.items(), key=lambda kv: -kv[1][0]):
        status, explanation = findings[other]
        tag = f"r {r:+.2f}{', sister' if sister else ''}; {status}"
        lines.append(f"- {other} ({tag}): {explanation}")
    if not lines:
        return ""
    return f"{INTRO} {ADVICE[role]}\n" + fence("\n".join(lines)) + "\n"


def sister_context(
    identifier, wiki_dir: Path, role: str, path: Path = DEFAULT_PATH, exclude=()
) -> str:
    """Return :func:`format_sisters` for the unit that ``identifier`` names.

    It reads the rows in ``path``, and in ``wiki_dir`` only the records of the poles
    linked to the unit. Reading the whole archive took 2.4 GB and 30 s for 2,189 records.
    Returns "" for a unit that isn't a neuron pole.
    """
    rows = load_rows(path)
    if identifier.kind != "mlp_neuron_pole" or not rows or not Path(wiki_dir).exists():
        return ""
    linked = {other for other, _, _ in _linked(identifier.slug, rows, by_match_slug(rows))}
    from openinterpretability.core.errata import load_errata

    findings = pole_findings(_records_of(wiki_dir, linked), load_errata(wiki_dir))
    return format_sisters(identifier.slug, rows, findings, role, exclude)


def _records_of(wiki_dir: Path, slugs) -> list[AuditRecord]:
    """The archived records of the poles named by ``slugs``; a slug is its folder."""
    from openinterpretability.core.paths import experiments_dir

    root = experiments_dir(wiki_dir)
    return [
        AuditRecord.model_validate_json(p.read_bytes())
        for slug in sorted(slugs)
        for p in sorted((root / slug).glob("*.json"))
    ]


def load_sister_source(path: Path, unit) -> AuditRecord:
    """Return the archived record that ``audit --sister-of`` names, after checks.

    It must be a VERIFIED experiment on a neuron pole of a model other than ``unit``'s.
    Raises ValueError otherwise.
    """
    record = AuditRecord.model_validate_json(Path(path).read_text())
    ident = record.submission.identifier
    if record.verdict is None or record.verdict.status != "VERIFIED":
        raise ValueError(f"{path} is not a VERIFIED experiment")
    if ident.kind != "mlp_neuron_pole" or unit.kind != "mlp_neuron_pole":
        raise ValueError("sister studies are between neuron poles")
    if ident.model_name == unit.model_name:
        raise ValueError(f"{ident} is in {unit.model_name} too; a sister is in another model")
    return record


def sister_ref(record: AuditRecord) -> str:
    """``<pole slug>/<experiment id>``: what a submission's ``sister_of`` names."""
    from openinterpretability.builder.wiki import experiment_id

    return f"{record.submission.identifier.slug}/{experiment_id(record)}"


def sister_brief(source: AuditRecord) -> str:
    """The proposer's brief for a sister study: the explanation under test is fixed."""
    ident = source.submission.identifier
    return (
        f"This is a sister-neuron study. The hypothesis under test is fixed: the explanation "
        f"VERIFIED for {ident}, a pole whose activity correlates with "
        f"this one's (`open-interpretability sisters`). It is recorded as this submission's "
        f"explanation word for word, whatever you write, so the review tests whether it "
        f"carries over:\n\n"
        f"> {source.submission.natural_language_explanation}\n\n"
        f"Write `explanation` as exactly that text. Choose the activating tokens, mechanism and "
        f"counterfactuals that this explanation predicts for this pole, using the evidence "
        f"above; where the evidence disagrees with it, keep to the explanation anyway.\n"
    )


def sister_source_href(ref: str) -> str:
    """The page of the experiment a ``sister_of`` names."""
    from openinterpretability.builder.hrefs import experiment_href

    slug, experiment = ref.rsplit("/", 1)
    return experiment_href(slug, experiment)


def sister_tests(experiments) -> dict[tuple[str, str], str]:
    """Return ``{(sister's slug, source pole's slug): status}`` for each sister study.

    The status is the newest verdict. The keys are the pole that the study tested, and
    the pole whose explanation it tested.
    """
    newest: dict[tuple[str, str], object] = {}
    for e in experiments:
        ref = e.record.submission.sister_of
        if ref:
            key = (e.record.submission.identifier.slug, ref.rsplit("/", 1)[0])
            old = newest.get(key)
            if old is None or e.record.verdict.timestamp > old.record.verdict.timestamp:
                newest[key] = e
    return {key: e.record.verdict.status for key, e in newest.items()}
