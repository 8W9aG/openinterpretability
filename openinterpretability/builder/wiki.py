"""Experiment registry and wiki: one record and one Markdown page per experiment.

Layout under ``wiki/``::

    README.md                                   home: every experiment, newest first
    experiments/<model>/L<l>/N<n>-<pole>/README.md      neuron page: its experiment history
    experiments/<model>/L<l>/<dictionary>/F<f>/README.md   dictionary feature page
    experiments/<model>/L<l>/H<h>/...                   the same for an attention head
    experiments/<model>/L<l>/N<n>-<pole>/<id>.md        one experiment (write-once)
    experiments/<model>/L<l>/N<n>-<pole>/<id>.json      its full audit record (write-once)

The experiment, not the neuron, is the unit of storage. The ``<id>.json`` archive is
the registry's only source of truth. A neuron can have any number of experiments. Each
adds new files, and none edits another's, so parallel experiments on one neuron never
conflict. A neuron's standing (latest or most conclusive verdict) is always derived from
its experiments, never stored. Each page's "Discussion" section is left for people and
agents to edit.

Indexes (the ``README.md`` files) are regenerated from the pages' front matter. They are
gitignored, never committed. Otherwise every experiment would edit the same index rows,
and parallel PRs would conflict.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from jinja2 import Environment, PackageLoader, StrictUndefined

from openinterpretability.core.draws import ChosenStop, UnauditableDraw, load_stops, stop_path
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import ActivatingExample, AuditRecord, ReviewPolicy

ExperimentKind = Literal["review", "reevaluation", "backfill"]

# Advice for each failed gate: what to change before the next submission.
GATE_ADVICE = {
    "enough_hard_negatives": "Re-run the review with more hard negatives (protocol minimum: "
    "{min_hard_negatives}).",
    "enough_holdouts": "Re-run the review with more positive holdouts (protocol minimum: "
    "{min_holdouts}).",
    "specificity": "The hypothesis is too broad: the hard negatives listed below fired. Narrow "
    "the claim to exclude them (skill: `interpretability-illusions-review`).",
    "sensitivity": "The hypothesis does not generalise: the holdouts listed below did not fire. "
    "Narrow the claim to what actually fires, or rescan with longer context and broader data "
    "(skill: `native-neuron-audit`).",
    "counterfactual_reproduction": "Predicted Δ did not reproduce. Re-measure the pairs and "
    "recalibrate the predictions, or replace pairs that test the wrong feature.",
    "lookahead_consistent": "The measured mechanism contradicts the claim. Revisit "
    "retrospective vs lookahead (skill: `vocab-projection-lookahead`).",
    "independent_review": "The proposer and reviewer used the same model, and this policy "
    "requires them to differ. Re-review with a different reviewer model.",
    "beats_confound_baseline": "A trivial baseline (token identity, position or 'never "
    "active') explains the probes at least as well as the hypothesis, or the scan predates "
    "confound profiling. Rescan with `open-interpretability audit` and sharpen the claim "
    "beyond the trigger tokens (skill: `interpretability-illusions-review`).",
    "not_default_on": "The unit is active on at least half of its scan's tokens, so no hard "
    "negative of a few words can stay inactive. It can't be audited as a detector; record "
    "it as default-on (docs/PROTOCOL.md §1).",
}


@dataclass(frozen=True)
class WikiEntry:
    """One experiment page and its front matter."""

    path: Path
    meta: dict


def experiment_id(record: AuditRecord) -> str:
    """The experiment's id: its verdict's UTC timestamp."""
    assert record.verdict is not None  # noqa: S101  (for the type checker)
    return record.verdict.timestamp.strftime("%Y%m%dT%H%M%SZ")


def unit_label(meta: dict) -> str:
    """``L3/N7+``, ``L5/H1``, ``L8/F40 (dictionary)`` or ``L2/S…``, from front matter."""
    if "head" in meta:
        return f"L{meta['layer']}/H{meta['head']}"
    if "feature" in meta:
        return f"L{meta['layer']}/F{meta['feature']} ({meta['dictionary']})"
    if "superposition" in meta:
        return f"L{meta['layer']}/S{meta['superposition']}"
    return f"L{meta['layer']}/N{meta['neuron']}{'+' if meta['pole'] == 'positive' else '−'}"


def neuron_dir(wiki_dir: Path, record: AuditRecord) -> Path:
    """The directory of the record's unit."""
    return experiments_dir(wiki_dir) / record.submission.identifier.slug


def home_link(slug: str) -> str:
    """The wiki home's README from a unit's directory, ``experiments/<slug>``."""
    return "../" * (len(slug.split("/")) + 1) + "README.md"


@cache
def _environment() -> Environment:
    # The wiki is Markdown, so HTML escaping would corrupt it. _cell makes values safe in
    # tables. The site's HTML templates escape (compiler._environment).
    env = Environment(  # noqa: S701
        loader=PackageLoader("openinterpretability.builder", "templates/wiki"),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        auto_reload=False,
    )
    env.filters["cell"] = _cell
    env.filters["num"] = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"
    env.filters["pct"] = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    return env


def _cell(value: object) -> str:
    """Make a value safe inside a Markdown table cell."""
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ⏎ ")


def _context(example: ActivatingExample, before: int = 12, after: int = 4) -> str:
    i = example.max_token_index
    text = (
        "".join(example.tokens[max(0, i - before) : i])
        + f"⟦{example.tokens[i]}⟧"
        + "".join(example.tokens[i + 1 : i + 1 + after])
    )
    return text.replace("```", "ʼʼʼ").replace("\n", "⏎")


def _front_matter(meta: dict) -> str:
    # JSON values are valid YAML, so the block renders on GitHub and parses without PyYAML.
    return "---\n" + "".join(f"{k}: {json.dumps(v)}\n" for k, v in meta.items()) + "---\n"


def _read_front_matter(path: Path) -> dict:
    lines = path.read_bytes().decode().splitlines()
    if not lines or lines[0] != "---":
        return {}
    meta = {}
    for line in lines[1:]:
        if line == "---":
            break
        key, _, value = line.partition(": ")
        meta[key] = json.loads(value)
    return meta


def write_experiment_page(
    record: AuditRecord,
    wiki_dir: Path,
    *,
    kind: ExperimentKind = "review",
    previous_status: str | None = None,
) -> Path | None:
    """Write the page for a completed experiment and refresh the indexes.

    Returns the page path, or ``None`` if the page already exists (pages are
    write-once) or the record has no verdict yet.
    """
    if record.verdict is None:
        return None
    page = neuron_dir(wiki_dir, record) / f"{experiment_id(record)}.md"
    archive_record(record, wiki_dir)
    if page.exists():
        return None

    meta = _page_meta(record, kind)
    body = _page_body(record, wiki_dir, meta, kind, previous_status)
    page.write_bytes((_front_matter(meta) + "\n" + body).encode())
    rebuild_indexes(wiki_dir)
    return page


def _unit_meta(ident) -> dict:
    """The front matter that names the unit within its layer."""
    if ident.kind == "attn_head":
        return {"head": ident.head_idx}
    if ident.kind == "dictionary_feature":
        return {"dictionary": ident.dictionary, "feature": ident.feature_idx}
    if ident.kind == "superposition":
        return {"superposition": ident.superposition_id}
    return {"neuron": ident.neuron_idx, "pole": ident.pole}


def _page_meta(record: AuditRecord, kind: ExperimentKind) -> dict:
    """The page's front matter."""
    sub, verdict = record.submission, record.verdict
    ident, policy = sub.identifier, verdict.policy
    unit = _unit_meta(ident)
    meta = {
        "experiment_id": experiment_id(record),
        "kind": kind,
        "slug": ident.slug,
        "model": ident.model_name,
        "layer": ident.layer,
        **unit,
        "status": verdict.status,
        "balanced_accuracy": verdict.confidence_score,
        "protocol_version": policy.protocol_version if policy else None,
        "timestamp": verdict.timestamp.isoformat(),
        "hypothesis": sub.natural_language_explanation,
        "proposer": sub.submitting_agent_model,
        "reviewer": verdict.reviewer_agent_model,
    }
    if sub.contributor:
        meta["proposer_contributor"] = sub.contributor
    if verdict.contributor:
        meta["reviewer_contributor"] = verdict.contributor
    if sub.supersedes:
        meta["supersedes"] = sub.supersedes
    if sub.sister_of:
        meta["sister_of"] = sub.sister_of
    return meta


def _page_body(record: AuditRecord, wiki_dir: Path, meta: dict, kind, previous_status) -> str:
    sub, verdict = record.submission, record.verdict
    metrics, policy = verdict.metrics, verdict.policy
    failed = [g for g, ok in (metrics.gates.items() if metrics else []) if not ok]
    advice = [GATE_ADVICE[g].format(**(policy.model_dump() if policy else {})) for g in failed]
    probe_kinds = {"hard_negative", "positive_holdout"}
    return (
        _environment()
        .get_template("experiment.md")
        .render(
            meta=meta,
            label=unit_label(meta),
            sub=sub,
            verdict=verdict,
            metrics=metrics,
            policy=policy,
            failed=failed,
            advice=advice,
            failed_probes=[
                t
                for t in verdict.adversarial_test_results
                if not t.passed and t.measured and t.kind in probe_kinds
            ],
            examples=[(e.max_activation, _context(e)) for e in sub.top_examples[:10]],
            kind=kind,
            previous_status=previous_status,
            record_link=archive_path(wiki_dir, record).name,
            self_reviewed=record.self_reviewed,
            home=home_link(sub.identifier.slug),
        )
    )


def newest_record(wiki_dir: Path, ident) -> str | None:
    """The id of the unit's newest experiment; ``None`` if the unit has no experiment."""
    records = sorted((experiments_dir(wiki_dir) / ident.slug).glob("*.json"))
    return records[-1].stem if records else None


def write_stop_page(draw: UnauditableDraw, wiki_dir: Path) -> Path:
    """Keep a scan's stop on a chosen unit as a record and a page, and refresh the indexes.

    Returns the page path. Records and pages are write-once, so a stop in the same second
    as an earlier one leaves that one as it is.
    """
    stop = ChosenStop(**dict(draw), latest_record=newest_record(wiki_dir, draw.identifier))
    path = stop_path(wiki_dir, stop)
    page = path.with_suffix(".md")
    if not page.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((stop.model_dump_json() + "\n").encode())
        meta = _stop_meta(stop)
        template = _environment().get_template("stop.md")
        body = template.render(
            stop=stop,
            meta=meta,
            label=unit_label(meta),
            policy=ReviewPolicy(),
            root=home_link(stop.identifier.slug).removesuffix("README.md"),
        )
        page.write_bytes((_front_matter(meta) + "\n" + body).encode())
    rebuild_indexes(wiki_dir)
    return page


def stop_page(wiki_dir: Path | str, stop: ChosenStop) -> Path:
    """The page next to ``stop``'s record."""
    return stop_path(Path(wiki_dir), stop).with_suffix(".md")


def stop_label(stop: ChosenStop) -> str:
    """The stopped unit within its layer, for example ``L3/N7+``."""
    return unit_label(_stop_meta(stop))


def _stop_meta(stop: ChosenStop) -> dict:
    """The stop page's front matter."""
    ident = stop.identifier
    return {
        "slug": ident.slug,
        "model": ident.model_name,
        "layer": ident.layer,
        **_unit_meta(ident),
        "outcome": stop.outcome,
        "active_share": stop.active_share,
        "protocol_version": stop.protocol_version,
        "timestamp": stop.timestamp.isoformat(),
        "latest_record": stop.latest_record,
    }


def archive_path(wiki_dir: Path, record: AuditRecord) -> Path:
    """Where the record's archived JSON goes."""
    return neuron_dir(wiki_dir, record) / f"{experiment_id(record)}.json"


def archive_record(record: AuditRecord, wiki_dir: Path) -> Path:
    """Store the record of a completed experiment next to its page (write-once).

    The record is slim unless ``OPENINTERPRETABILITY_OFFLOAD_EVIDENCE=0``: its bulky evidence goes
    to the evidence store, and the file holds references
    (:mod:`openinterpretability.core.evidence`).
    """
    from openinterpretability.core import evidence

    path = archive_path(wiki_dir, record)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        text = record.model_dump_json()
        if evidence.offload_enabled():
            text = json.dumps(evidence.split(json.loads(text)))
        path.write_bytes((text + "\n").encode())
    return path


def file_stamp(path: Path) -> tuple[int, int, int] | None:
    """The file's change time, size and inode, or None if there is no file.

    A file with the same stamp has the same contents, so a parse of it still holds.

    Args:
        path: The file.

    Returns:
        ``(mtime_ns, size, inode)``, or None when the file doesn't exist.
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def load_archive_paths(
    wiki_dir: Path,
    skip_missing: bool = False,
    keep=None,
    cache: dict | None = None,
    model: str | None = None,
) -> list[tuple[Path, AuditRecord]]:
    """Every archived experiment record with its path, oldest first.

    With ``skip_missing``, a record whose evidence can't be had is left out with a warning
    (#4530). The planner and ``explain`` use it, so one record merged before its evidence
    reached the dataset can't stop them. The site build and the checks keep the default and
    fail on it. ``keep(path, record)`` returns what to hold of each record as it loads: the
    site build holds it slim (``builder.slim.SlimArchive``, #4652).

    ``cache`` maps a path to its :func:`file_stamp` and what ``keep`` held of its record. A
    record whose file has the same stamp is not parsed again, and ``keep`` doesn't see it
    again. The paths that are gone leave the cache. Records are write-once, so a long run
    that reads the archive before each draw parses only the new records (#7391). With
    :class:`~openinterpretability.builder.slim.SlimArchive`, unchanged files load from
    :class:`~openinterpretability.builder.slim_cache.SlimDiskCache` instead of full JSON.
    When ``model`` is given, only that model's experiment directory is scanned.
    """
    import sys

    from openinterpretability.builder.slim_cache import SlimDiskCache
    from openinterpretability.core.evidence import EvidenceMissing
    from openinterpretability.core.identifiers import model_slug

    root = experiments_dir(wiki_dir)
    if model is not None:
        root = root / model_slug(model)
    pairs, seen = [], set()
    with SlimDiskCache.for_keep(keep) as disk:
        rows = disk.preload(root)
        for p in sorted(root.rglob("*.json")):
            seen.add(p)
            stamp = file_stamp(p) if (cache is not None or disk.active) else None
            hit = cache.get(p) if cache is not None else None
            try:
                if hit is not None and hit[0] == stamp:  # the same file: its parse still holds
                    held = hit[1]
                else:
                    held = disk.read_record(p, stamp, keep, rows)
                    if cache is not None:
                        cache[p] = (stamp, held)  # what keep held: a slim record (#7537)
                pairs.append((p, held))
            except EvidenceMissing as error:
                if not skip_missing:
                    raise
                print(f"warning: skipping {p}: {error}", file=sys.stderr)
    for gone in set(cache or ()) - seen:  # a pending record that the run took away again
        del cache[gone]
    return sorted(pairs, key=lambda pr: (pr[1].verdict.timestamp, pr[1].submission.identifier.slug))


def load_archive(wiki_dir: Path) -> list[AuditRecord]:
    """Every archived experiment record, oldest first."""
    return [record for _, record in load_archive_paths(wiki_dir)]


def load_entries(wiki_dir: Path) -> list[WikiEntry]:
    """Every experiment page with front matter, newest first."""
    root = experiments_dir(wiki_dir)
    entries = [
        WikiEntry(path, _read_front_matter(path))
        for path in root.rglob("*.md")
        if path.name != "README.md"
    ]
    return sorted((e for e in entries if e.meta), key=lambda e: e.meta["timestamp"], reverse=True)


def _neuron_index(env: Environment, slug: str, history: list, stops: list) -> str:
    latest = history[0].meta
    return env.get_template("neuron.md").render(
        slug=slug,
        latest=latest,
        label=unit_label(latest),
        history=history,
        stops=stops,
        home=home_link(slug),
    )


def _unindexed_stops(stops: dict[str, list[ChosenStop]], indexed) -> list[dict]:
    """Stops on units with no index of their own, newest first: only the home can link them."""
    rows = [
        {"stop": stop, "label": stop_label(stop), "link": stop_page(".", stop).as_posix()}
        for slug, unit_stops in stops.items()
        if slug not in indexed
        for stop in unit_stops
    ]
    return sorted(rows, key=lambda row: row["stop"].timestamp, reverse=True)


def rebuild_indexes(wiki_dir: Path) -> None:
    """Regenerate the gitignored README indexes from the pages' front matter."""
    wiki_dir = Path(wiki_dir)
    wiki_dir.mkdir(parents=True, exist_ok=True)
    entries = load_entries(wiki_dir)
    env = _environment()
    stops: dict[str, list[ChosenStop]] = {}
    for stop in load_stops(wiki_dir):
        stops.setdefault(stop.identifier.slug, []).append(stop)

    by_neuron: dict[str, list[WikiEntry]] = {}
    for entry in entries:
        by_neuron.setdefault(entry.meta["slug"], []).append(entry)
    for slug, history in by_neuron.items():
        index = experiments_dir(wiki_dir) / slug / "README.md"
        index.write_bytes(_neuron_index(env, slug, history, stops.get(slug, [])).encode())

    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry.meta["status"]] = counts.get(entry.meta["status"], 0) + 1
    rows = [
        {
            **e.meta,
            "label": unit_label(e.meta),
            "link": e.path.relative_to(wiki_dir).as_posix(),
            "neuron_link": e.path.parent.relative_to(wiki_dir).as_posix() + "/README.md",
        }
        for e in entries
    ]
    (wiki_dir / "README.md").write_bytes(
        env.get_template("index.md")
        .render(
            rows=rows,
            counts=counts,
            neurons=len(by_neuron),
            unindexed_stops=_unindexed_stops(stops, by_neuron),
        )
        .encode()
    )


def backfill(records: Sequence[AuditRecord], wiki_dir: Path) -> list[Path]:
    """Import reviewed records as experiments (record + page) if not yet present (idempotent)."""
    written = [write_experiment_page(record, wiki_dir, kind="backfill") for record in records]
    rebuild_indexes(wiki_dir)
    return [p for p in written if p is not None]
