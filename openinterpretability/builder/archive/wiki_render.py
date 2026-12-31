"""Private front-matter and Markdown rendering helpers for :mod:`.wiki`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.builder.pages.gate_advice import GATE_ADVICE
from openinterpretability.core.analysis.draws import ChosenStop
from openinterpretability.core.schemas import ActivatingExample, AuditRecord

if TYPE_CHECKING:
    from jinja2 import Environment

    from openinterpretability.builder.archive.wiki import ExperimentKind


def _cell(value: object) -> str:
    """Make a value safe inside a Markdown table cell.

    Args:
        value: Value to format for a Markdown table cell.
    """
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ⏎ ")


def _context(example: ActivatingExample, before: int = 12, after: int = 4) -> str:
    """Format a token window around an example's peak token for a Markdown block.

    Args:
        example: Activating example whose peak token to highlight.
        before: Number of tokens to include before the peak token.
        after: Number of tokens to include after the peak token.
    """
    i = example.max_token_index
    text = (
        "".join(example.tokens[max(0, i - before) : i])
        + f"⟦{example.tokens[i]}⟧"
        + "".join(example.tokens[i + 1 : i + 1 + after])
    )
    return text.replace("```", "ʼʼʼ").replace("\n", "⏎")


def _front_matter(meta: dict) -> str:
    """Serialize ``meta`` as a YAML-compatible JSON front-matter block.

    Args:
        meta: Key-value metadata pairs to write between ``---`` lines.
    """
    # JSON values are valid YAML, so the block renders on GitHub and parses without PyYAML.
    return "---\n" + "".join(f"{k}: {json.dumps(v)}\n" for k, v in meta.items()) + "---\n"


def _read_front_matter(path: Path) -> dict:
    """Read and parse the front matter of a Markdown page file.

    Args:
        path: Path to the Markdown page file.
    """
    from openinterpretability.builder.archive import wiki

    return wiki.front_matter(path.read_bytes().decode())


def _unit_meta(ident) -> dict:
    """The front matter that names the unit within its layer.

    Args:
        ident: Unit identifier whose kind selects the front-matter keys.
    """
    if ident.kind == "attn_head":
        return {"head": ident.head_idx}
    if ident.kind == "dictionary_feature":
        return {"dictionary": ident.dictionary, "feature": ident.feature_idx}
    if ident.kind == "superposition":
        return {"superposition": ident.superposition_id}
    return {"neuron": ident.neuron_idx, "pole": ident.pole}


def _page_meta(record: AuditRecord, kind: ExperimentKind) -> dict:
    """The page's front matter.

    Args:
        record: Reviewed audit record to summarize in front matter.
        kind: How the experiment came about, such as ``review`` or ``backfill``.
    """
    from openinterpretability.builder.archive import wiki

    sub, verdict = record.submission, record.verdict
    ident, policy = sub.identifier, verdict.policy
    unit = _unit_meta(ident)
    meta = {
        "experiment_id": wiki.experiment_id(record),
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
    # Omit optional provenance and lineage keys when absent so front matter stays compact.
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
    """Render the Markdown body of an experiment page.

    Args:
        record: Reviewed audit record to render.
        wiki_dir: Registry root used to link the archived JSON record.
        meta: Front-matter mapping already built for the page.
        kind: How the experiment came about, such as ``review`` or ``backfill``.
        previous_status: The unit's verdict before this experiment, or None.
    """
    from openinterpretability.builder.archive import wiki

    sub, verdict = record.submission, record.verdict
    metrics, policy = verdict.metrics, verdict.policy
    failed = [g for g, ok in (metrics.gates.items() if metrics else []) if not ok]
    advice = [GATE_ADVICE[g].format(**(policy.model_dump() if policy else {})) for g in failed]
    probe_kinds = {"hard_negative", "positive_holdout"}
    # Look up ``_environment`` on the ``wiki`` module so tests can replace it.
    return (
        wiki._environment()
        .get_template("experiment.md")
        .render(
            meta=meta,
            label=wiki.unit_label(meta),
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
            record_link=wiki.archive_path(wiki_dir, record).name,
            self_reviewed=record.self_reviewed,
            home=wiki.home_link(sub.identifier.slug),
        )
    )


def _stop_meta(stop: ChosenStop) -> dict:
    """The stop page's front matter.

    Args:
        stop: Recorded stop on a chosen unit.
    """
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


def _neuron_index(env: Environment, slug: str, history: list, stops: list) -> str:
    """Render one unit's Markdown index page.

    Args:
        env: Jinja2 environment holding the wiki templates.
        slug: Unit directory slug under ``experiments/``.
        history: Experiment page entries for the unit, newest first.
        stops: Recorded stops on the unit.
    """
    from openinterpretability.builder.archive import wiki

    latest = history[0].meta
    return env.get_template("neuron.md").render(
        slug=slug,
        latest=latest,
        label=wiki.unit_label(latest),
        history=history,
        stops=stops,
        home=wiki.home_link(slug),
    )


def _unindexed_stops(stops: dict[str, list[ChosenStop]], indexed) -> list[dict]:
    """Stops on units with no index of their own, newest first: only the home can link them.

    Args:
        stops: Mapping from unit slug to recorded stops on that unit.
        indexed: Slugs that already have their own unit index page.
    """
    from openinterpretability.builder.archive import wiki

    rows = [
        {"stop": stop, "label": wiki.stop_label(stop), "link": wiki.stop_page(".", stop).as_posix()}
        for slug, unit_stops in stops.items()
        if slug not in indexed
        for stop in unit_stops
    ]
    return sorted(rows, key=lambda row: row["stop"].timestamp, reverse=True)
