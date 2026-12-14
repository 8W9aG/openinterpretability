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
from openinterpretability.sisters_helpers import (
    ADVICE as ADVICE,
)
from openinterpretability.sisters_helpers import (
    INTRO as INTRO,
)
from openinterpretability.sisters_helpers import (
    MIN_PROMPT_PEARSON as MIN_PROMPT_PEARSON,
)
from openinterpretability.sisters_helpers import (
    _common as _common,
)
from openinterpretability.sisters_helpers import (
    _incoming_views,
    _outgoing_views,
    _write_sister_rows,
)
from openinterpretability.sisters_helpers import (
    _linked as _linked,
)
from openinterpretability.sisters_helpers import (
    _pinned as _pinned,
)
from openinterpretability.sisters_helpers import (
    _records_of as _records_of,
)
from openinterpretability.sisters_helpers import (
    _row as _row,
)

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
        """This pole's slug in model ``other``.

        Args:
            other: Name of the matched model.
        """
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
    """Return rows in ``path`` grouped by pole slug, or an empty mapping if missing.

    Args:
        path: Path to the JSONL file, or ``None``.
    """
    out: dict[str, list[SisterRow]] = defaultdict(list)
    if path is None or not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = SisterRow.model_validate_json(line)
            out[row.slug].append(row)
    return out


def sort_rows(path: Path) -> None:
    """Rewrite ``path`` in a stable order, so reruns that append don't churn the diff.

    Args:
        path: Path to the JSONL file to sort in place.
    """
    rows = sorted(
        (r for rows in load_rows(path).values() for r in rows), key=lambda r: (r.slug, r.other)
    )
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def verified_poles(records: Sequence[AuditRecord], errata: Sequence, model_name: str):
    """Return ``{slug: (identifier, revision)}`` for each VERIFIED pole of ``model_name``.

    Standing uses the site's rule, with ``errata`` applied. The revision is the model
    revision that the pole's records pin most often.

    Args:
        records: Audit records used to build the model tree.
        errata: Errata entries applied when computing pole standings.
        model_name: Target model name to collect VERIFIED poles for.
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


def pairs(models: Sequence[str]) -> list[tuple[str, str]]:
    """Every ordered pair of ``models``, and each with its :data:`SIBLINGS`.

    Args:
        models: Model names to pair with each other and siblings.
    """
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

    Args:
        records: Audit records used to find VERIFIED poles.
        load_runner: Callable loading a runner for a model and revision.
        out: Output JSONL path to append new rows to.
        texts: Corpus texts shared across model comparisons.
        todo: Sequence of ``(model, other)`` pairs to process.
        corpus: Corpus name stored in each output row.
        corpus_sha256: SHA-256 hash of the corpus stored in each row.
        errata: Errata entries applied when checking pole standings.
        k: Number of top-correlated matches to store per pole.
        echo: Progress logging callable receiving status lines.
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
    return _write_sister_rows(out, todo, jobs, slugs, corpus, corpus_sha256)


def by_match_slug(rows: dict[str, list[SisterRow]]) -> dict[str, list[SisterRow]]:
    """The rows naming each pole as a match, so the matched pole's page can link back.

    Args:
        rows: Mapping from pole slug to its sister rows.
    """
    out: dict[str, list[SisterRow]] = defaultdict(list)
    for rs in rows.values():
        for row in rs:
            for m in row.matches:
                out[m.slug(row.other)].append(row)
    return out


def pole_href(slug: str) -> str:
    """A pole slug's neuron page: ``M/L3/N7-positive`` → ``models/M/L3/N7.html``.

    Args:
        slug: Pole slug formatted as ``model/L<layer>/N<idx>-<pole>``.
    """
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

    Args:
        model_slug_: Slug of the model to render.
        neuron: Neuron tree node to build view data for.
        rows: Mapping from pole slug to its outgoing sister rows.
        named_by: Mapping from pole slug to rows that match it.
        studied: Set of neuron page hrefs present in the registry.
        tests: Optional mapping from sister-study pair to status.
    """
    tests = tests or {}
    if not neuron.is_neuron:
        return []
    poles = []
    for pole in neuron.sides:
        slug = f"{model_slug_}/L{neuron.layer}/N{neuron.idx}-{pole}"
        out = _outgoing_views(slug, rows, studied, tests)
        back = _incoming_views(slug, named_by, studied, tests)
        if out or back:
            poles.append({"pole": pole, "rows": out, "named_by": back})
    return poles


def pole_findings(records: Sequence[AuditRecord], errata: Sequence) -> dict[str, tuple[str, str]]:
    """Return ``{slug: (status, explanation)}`` for every studied neuron pole.

    That is its standing, with ``errata`` applied, and the explanation of the experiment
    that the standing rests on.

    Args:
        records: Audit records used to build the model tree.
        errata: Errata entries applied when computing standings.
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


def format_sisters(slug: str, rows: dict, findings: dict, role: str, exclude=()) -> str:
    """Return the prompt section on ``slug``'s studied sister neurons for ``role``.

    ``role`` is proposer or reviewer. The sisters are strongest first. ``exclude`` is
    left out: it is the pole that a sister study tests, whose explanation is the
    hypothesis. Returns "" if none is left.

    Args:
        slug: Pole slug whose linked sisters to format.
        rows: Mapping from pole slug to sister rows.
        findings: Mapping from pole slug to ``(status, explanation)``.
        role: Agent role, either ``proposer`` or ``reviewer``.
        exclude: Pole slugs omitted from the formatted output.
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

    Args:
        identifier: Unit identifier to build sister context for.
        wiki_dir: Wiki directory holding archived records and errata.
        role: Agent role, either ``proposer`` or ``reviewer``.
        path: Path to the sister-neurons JSONL file.
        exclude: Pole slugs omitted from the formatted output.
    """
    rows = load_rows(path)
    if identifier.kind != "mlp_neuron_pole" or not rows or not Path(wiki_dir).exists():
        return ""
    linked = {other for other, _, _ in _linked(identifier.slug, rows, by_match_slug(rows))}
    from openinterpretability.core.errata import load_errata

    findings = pole_findings(_records_of(wiki_dir, linked), load_errata(wiki_dir))
    return format_sisters(identifier.slug, rows, findings, role, exclude)


def load_sister_source(path: Path, unit) -> AuditRecord:
    """Return the archived record that ``audit --sister-of`` names, after checks.

    It must be a VERIFIED experiment on a neuron pole of a model other than ``unit``'s.
    Raises ValueError otherwise.

    Args:
        path: Path to the source experiment JSON record.
        unit: Target unit identifier for the sister study.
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
    """``<pole slug>/<experiment id>``: what a submission's ``sister_of`` names.

    Args:
        record: Audit record to format as a ``sister_of`` reference.
    """
    from openinterpretability.builder.wiki import experiment_id

    return f"{record.submission.identifier.slug}/{experiment_id(record)}"


def sister_brief(source: AuditRecord) -> str:
    """The proposer's brief for a sister study: the explanation under test is fixed.

    Args:
        source: Verified source audit record for the sister study.
    """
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
    """The page of the experiment a ``sister_of`` names.

    Args:
        ref: Reference string formatted as ``<pole slug>/<experiment id>``.
    """
    from openinterpretability.builder.hrefs import experiment_href

    slug, experiment = ref.rsplit("/", 1)
    return experiment_href(slug, experiment)


def sister_tests(experiments) -> dict[tuple[str, str], str]:
    """Return ``{(sister's slug, source pole's slug): status}`` for each sister study.

    The status is the newest verdict. The keys are the pole that the study tested, and
    the pole whose explanation it tested.

    Args:
        experiments: Experiment objects to scan for sister-study verdicts.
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
