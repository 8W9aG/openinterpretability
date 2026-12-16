"""Compile every archived experiment into a static site under ``dist/``.

Pages follow the registry hierarchy: the index, then a page per model, layer and unit.
A neuron's page is ``models/<model>/L<layer>/N<idx>.html``, and a head's ``H<idx>.html``.
Each unit page lists all of its experiments, null results too, most conclusive first.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from labinacan.sensitive import is_offensive
from labinacan.site.parallel import in_background, render_in_parallel
from labinacan.site.pii import save_spans, scrub
from labinacan.site.render import Renderer, clean_owned, write_redirect
from pydantic import ValidationError

from openinterpretability import sisters as sister_lib
from openinterpretability.builder import charts, pieces
from openinterpretability.builder.agents import (
    agents_view,
    contributors_view,
    legacy_redirects,
)
from openinterpretability.builder.aligned import aligned_latents
from openinterpretability.builder.circuit_pages import render_circuits
from openinterpretability.builder.circuits import circuits_and_hubs, wiring_view
from openinterpretability.builder.dashboard import dashboard
from openinterpretability.builder.environment import (
    OWNED_PATHS,
    BuildReport,
    _base_environment,  # noqa: F401  (re-exported)
    _environment,
    _site_context,
)
from openinterpretability.builder.feeds import write_feeds
from openinterpretability.builder.fix_pages import by_model as fix_by_model
from openinterpretability.builder.head_sister_view import head_sister_view
from openinterpretability.builder.heat import HeatToken, token_heat
from openinterpretability.builder.model_facts import ModelFacts, model_page_extras, render_models
from openinterpretability.builder.neuronpedia_export import export_neuronpedia
from openinterpretability.builder.parquet_export import export_draws, export_registry
from openinterpretability.builder.pending import with_pages
from openinterpretability.builder.recent import recent_experiments
from openinterpretability.builder.registry_pii import scrub_experiments
from openinterpretability.builder.registry_stats import registry_stats  # noqa: F401  (re-exported)
from openinterpretability.builder.sections import render_reference_pages, stats_for_pages
from openinterpretability.builder.significance import P_USEFUL
from openinterpretability.builder.sister_pages import render_sister_pages, sister_graphs
from openinterpretability.builder.slim import SlimArchive, full_records, hand_over
from openinterpretability.builder.standing import (
    ROLES,  # noqa: F401  (re-exported)
    contested_units,
    reviewer_agreement,
)
from openinterpretability.builder.stopped import add_stopped, explore_focus, stopped_unit
from openinterpretability.builder.stops import stops_by_unit
from openinterpretability.builder.superpositions import add_members, count_pageless_neurons
from openinterpretability.builder.tree import (
    Experiment,
    build_tree,
    circuits_href,
    false_discovery,
    neuron_href,
)
from openinterpretability.core.draws import ChosenStop
from openinterpretability.core.errata import Erratum
from openinterpretability.core.exceptions import RegistryError
from openinterpretability.core.project import project_links
from openinterpretability.core.schemas import ActivatingExample, AuditRecord
from openinterpretability.wiring_backfill import record_wiring


def load_records(audits_dir: Path) -> list[AuditRecord]:
    """Load every ``*.json`` audit record under ``audits_dir`` (recursively).

    Args:
        audits_dir: Directory tree that holds JSON audit record files.
    """
    records = []
    for path in sorted(Path(audits_dir).rglob("*.json")):
        try:
            records.append(AuditRecord.model_validate_json(path.read_text()))
        except ValidationError as exc:
            raise RegistryError(f"{path}: invalid audit record\n{exc}") from exc
    return records


# Detection outcomes, the explanation's mistakes first.
OUTCOMES = {
    (True, False): "missed",
    (False, True): "false alarm",
    (True, True): "hit",
    (False, False): "correct rejection",
}


def _explanation_window(w, threshold: float, scale: float) -> dict:
    """Format one held-out judge window with token heat values and outcome label.

    Args:
        w: One detection or fuzzing window from ``ExplanationScores``.
        threshold: The activation threshold that marks peak tokens.
        scale: The positive normalization scale for token heat intensity.
    """
    peak = max(range(len(w.activations)), key=w.activations.__getitem__, default=None)
    marks = set(w.highlighted)
    # Clamp heat values to [0, 1] because out-of-distribution windows can exceed scan max.
    tokens = [
        HeatToken(
            tok.replace("\n", "↵"),
            round(min(1.0, max(0.0, act / scale)), 3),
            act or 0.0,
            i == peak and act >= threshold,
            i in marks,
        )
        for i, (tok, act) in enumerate(zip(w.tokens, w.activations, strict=True))
    ]
    outcome = OUTCOMES[(w.label, w.judged)] if w.judged is not None else "not judged"
    return {
        "w": w,
        "tokens": tokens,
        "outcome": outcome,
        "peak": max(w.activations, default=0),
        "offensive": is_offensive(w.text),
    }


def explanation_view(scores, scale: float) -> dict | None:
    """Held-out windows grouped by how the judge did, ready for the token heatmap.

    Args:
        scores: The verdict's ``ExplanationScores`` object, or None.
        scale: The pole's maximum scan activation used to normalize token heat.
    """
    if scores is None:
        return None
    scale = scale or 1.0
    # Order mistakes before successes so readers see where the explanation failed first.
    rank = {o: i for i, o in enumerate(OUTCOMES.values())}
    detection = sorted(
        (_explanation_window(w, scores.threshold, scale) for w in scores.detection_windows),
        key=lambda r: (rank.get(r["outcome"], len(rank)), -r["peak"]),
    )
    fuzzing = sorted(
        (_explanation_window(w, scores.threshold, scale) for w in scores.fuzzing_windows),
        key=lambda r: (r["w"].label == r["w"].judged, -r["peak"]),
    )
    counts = {o: sum(r["outcome"] == o for r in detection) for o in rank}
    return {"s": scores, "detection": detection, "fuzzing": fuzzing, "counts": counts}


def _experiment_view(
    e: Experiment, studied: set[str], rows: dict | None = None, circuit: str | None = None
) -> dict:
    """What an experiment's page shows.

    Args:
        e: The experiment node to render.
        studied: Unit page hrefs that the build writes, used to link neighbours.
        rows: Backfilled wiring rows (see :mod:`openinterpretability.wiring_backfill`), or None.
        circuit: Href to the unit's circuit or hub page, or None.
    """
    sub, verdict = e.record.submission, e.record.verdict
    weights, activations, backfilled = record_wiring(e.record, rows or {})
    ident = sub.identifier
    correlated = []
    for c in sub.correlated_neurons:  # neuron poles only
        href = neuron_href(ident.model_slug, ident.layer, c.neuron_idx)
        correlated.append({"c": c, "href": href if href in studied else None})
    return {
        "e": e,
        "sub": sub,
        "verdict": verdict,
        "ident": ident,
        "c": verdict.causal_metrics,
        "bars": charts.histogram_bars(sub.activation_histogram),
        "probes": charts.probe_chart(verdict, sub.max_activation),
        "causal": charts.causal_chart(verdict.causal_metrics, sub.counterfactuals),
        "vocab": charts.vocab_chart(sub.vocabulary_lens),
        "examples": [token_heat(ex, sub.max_activation or 0.0) for ex in sub.top_examples[:12]],
        "offensive_examples": [i for i, x in enumerate(sub.top_examples) if is_offensive(x.text)],
        "correlated": correlated,
        "scores": explanation_view(verdict.explanation_scores, sub.max_activation or 0.0),
        "wiring": [
            view
            for w in (weights, activations)
            if (view := wiring_view(w, ident.model_slug, studied)) is not None
        ],
        "wiring_backfilled": backfilled,
        "circuit": circuit,
        "sister_of": sub.sister_of
        and {"ref": sub.sister_of, "href": sister_lib.sister_source_href(sub.sister_of)},
    }


def pole_scans(neuron, n: int = 3) -> dict | None:
    """Both poles' top examples for a neuron page, side by side.

    The newest experiment that recorded its other pole supplies both, so they come from
    one scan. Without one (records from before both poles were scanned), each pole's
    newest experiment supplies its own, and a pole with none has no column.

    Args:
        neuron: The unit node whose pole top examples to collect.
        n: Maximum number of top activating examples to show per pole.
    """
    if not neuron.is_neuron:
        return None
    newest = sorted(neuron.experiments, key=lambda e: e.record.verdict.timestamp, reverse=True)
    # Prefer one shared scan with opposite_pole so both columns reflect the same sample.
    both = next((e for e in newest if e.record.submission.opposite_pole), None)
    found: dict[str, tuple[list[ActivatingExample], Experiment]] = {}
    if both is not None:
        sub = both.record.submission
        found[sub.identifier.pole] = (sub.top_examples, both)
        found[sub.opposite_pole.pole] = (sub.opposite_pole.top_examples, both)
    else:
        for e in newest:
            found.setdefault(e.side, (e.record.submission.top_examples, e))
    poles = []
    for pole in neuron.sides:
        examples, e = found.get(pole, ([], None))
        scale = max((ex.max_activation for ex in examples), default=0.0)
        poles.append(
            {
                "pole": pole,
                "max": scale,
                "examples": [token_heat(ex, scale, before=20, after=5) for ex in examples[:n]],
                "source": e,
            }
        )
    if not any(p["examples"] for p in poles):
        return None
    return {"poles": poles, "shared": both}


def compile_site(  # long-function: one line per build step, in the order they run
    records: Sequence[AuditRecord],
    output_dir: Path,
    *,
    site_title: str = "Open Interpretability",
    wiring_rows: dict | None = None,
    draws: Sequence = (),
    corpus_sources: dict | None = None,
    alignment_rows: dict | None = None,
    sister_rows: dict | None = None,
    head_sister_rows: dict | None = None,
    papers_dir: Path | None = None,
    posts_dir: Path | None = None,
    stops: Sequence[ChosenStop] = (),
    model_facts: dict[str, ModelFacts] | None = None,
    jobs: int = 1,
    errata: Sequence[Erratum] = (),
    users: dict[str, str] | None = None,
    coverage_rows: dict | None = None,
    paper_pdfs: bool = False,
    pending: Sequence = (),
    explanations: Sequence = (),  # builder/explanation_pages.load_views
    fixes: Sequence = (),  # builder/fix_pages.load_fixes
    circuits: dict | None = None,  # builder/circuit_units.load_circuit_data
    concept_map: dict | None = None,  # builder/concept_map_view.load_maps
    archive: SlimArchive | None = None,  # the records were loaded slim by it (slim.py)
) -> BuildReport:
    """Render every reviewed experiment in ``records``, normally the wiki archive.

    Args:
        records: Audit records to publish on the static site.
        output_dir: Destination folder for rendered HTML and data exports.
        site_title: Site title shown in page headers and feeds.
        wiring_rows: Backfilled wiring rows from ``wiring_backfill.load_rows``, or None.
        draws: Random draw rows from ``core.draws`` shown on unit pages.
        corpus_sources: Fallback corpus metadata from ``corpus.load_sources``, or None.
        alignment_rows: Aligned dictionary latents from ``crossref.load_rows``, or None.
        sister_rows: Neuron sister matches from ``sisters.load_rows``, or None.
        head_sister_rows: Head sister matches from ``head_sisters.by_source`` (#7683), or None.
        papers_dir: Directory of papers for the Research section, or None.
        posts_dir: Directory of posts for the Posts section (#4650), or None.
        stops: Chosen stop records from ``core.draws`` shown on unit pages.
        model_facts: Per-model metadata from ``builder.model_facts.load_model_facts``, or None.
        jobs: Number of worker processes for rendering unit pages and exports.
        errata: Errata from ``core.errata.load_errata`` applied to matching experiments.
        users: Map from record path to contributor handle for records without one.
        coverage_rows: Per-model coverage runs from ``builder.coverage.load_rows``, or None.
        paper_pdfs: Whether to include compiled paper PDFs in the output.
        pending: Open experiment PR rows from ``builder/pending.py``.
        explanations: Prompt explanation views from ``builder/explanation_pages.load_views``.
        fixes: Fix views from ``builder/fix_pages.load_fixes`` (#13182).
        circuits: Per-model circuit data from ``builder/circuit_units.load_circuit_data``.
        concept_map: Shared concept map data from ``builder/concept_map_view.load_maps``.
        archive: Slim archive handle when ``records`` were loaded slim (``slim.py``).
    """
    rows, output_dir = wiring_rows or {}, Path(output_dir)
    clean_owned(output_dir, OWNED_PATHS)
    output_dir.mkdir(parents=True, exist_ok=True)

    models = build_tree(records, errata, users, archive and archive.claims)
    add_stopped(models, (*draws, *stops))  # neurons that only stopped scans cover
    add_members(models)  # the neurons of each superposition, linked back to it
    experiments = [e for m in models for la in m.layers for n in la.units for e in n.experiments]
    report = BuildReport(output_dir, len(records), len(experiments))
    hand_over(records, experiments, archive and archive.paths)  # each slim record's file
    # Statistics read the true text: build_tree counts near-duplicate probes, and the queries
    # group readings by explanation. Only what the site publishes is scrubbed. The two
    # exports run in the background while the pages render (labinacan.site.parallel).
    stats_result = in_background(lambda: _true_text_stats(experiments, draws, corpus_sources), jobs)
    scrub_experiments(experiments)  # what the pages show: the record and its errata notes
    parquet = in_background(lambda: export_registry(experiments, output_dir, corpus_sources), jobs)
    export_draws(draws, output_dir)  # random draws no experiment could audit
    export_neuronpedia(experiments, output_dir, project_links()["repo_url"])

    studied = {n.href for m in models for layer in m.layers for n in (*layer.pages, *layer.stopped)}
    common = _site_context(site_title, corpus_sources, experiments, with_pages(pending, studied))
    common |= model_page_extras(coverage_rows or {}, explanations, circuits or {}, concept_map)
    common["fixes_by_model"] = fix_by_model(list(fixes))  # each model page's Fixes (#13526)
    render = Renderer(_environment(pieces.grid_scale(models)), output_dir, common, report, jobs)
    by_unit = stops_by_unit((*draws, *stops))
    stats = stats_for_pages(render, stats_result(), explanations, fixes)  # model pages use it
    sisters = (sister_rows or {}, sister_lib.sister_tests(experiments), head_sister_rows or {})
    for model in models:
        _render_model(render, model, rows, studied, alignment_rows or {}, sisters, by_unit)
    render_sister_pages(render, models, sister_rows or {}, experiments, studied)  # #6639
    model_rows = render_models(render, models, model_facts or {}, _render_model, (*draws, *stops))
    agents = _render_agents(render, experiments, output_dir, report)
    count_pageless_neurons(stats["totals"], models)  # stopped ones, and superposition members
    _render_index(render, models, agents, stats, (*draws, *stops))
    report.parquet = parquet()
    render_reference_pages(render, papers_dir, report, paper_pdfs, explanations, posts_dir, studied,
                           fixes)  # fmt: skip
    write_feeds(report, experiments, common, model_rows)  # sitemap, feed, robots and llms.txt
    _save_caches()
    return report


def _save_caches() -> None:
    """Keep the matches of new text and the significance of new records for the next build."""
    save_spans()
    P_USEFUL.save()


def _true_text_stats(experiments, draws, corpus_sources) -> dict:
    """The home page's totals and leaderboards, from true text. Leaderboards are scrubbed.

    Args:
        experiments: Unscrubbed experiments used to export temporary parquet statistics.
        draws: Random draw rows counted in the registry summary.
        corpus_sources: Fallback corpus metadata passed to ``export_registry``.
    """
    with TemporaryDirectory() as unpublished:
        true_text = export_registry(experiments, Path(unpublished), corpus_sources, with_json=False)
        return scrub(registry_stats(true_text, draws))


def _render_agents(render, experiments, output_dir, report) -> list:
    """Write the Agents and Users pages, each agent's and person's page, and redirects.

    Args:
        render: The site renderer callable.
        experiments: All reviewed experiments used to build agent and contributor views.
        output_dir: Destination folder where legacy agent redirect files are written.
        report: The build report that tracks written pages.
    """
    agents = agents_view(experiments)
    contributors = contributors_view(experiments)
    render("agents/index.html", "agents.html", agents=agents, contributors=contributors)
    for person in contributors:
        render(person.href, "user.html", user=person)
    for agent in agents:
        render(agent.href, "agent.html", agent=agent)
    for old, new in legacy_redirects(agents).items():
        write_redirect(output_dir / old, Path(new).name, report)
    return agents


def _render_index(render, models, agents, stats, draws) -> None:
    """Render the home page and, when present, the learned-baseline comparison page.

    Args:
        render: The site renderer callable.
        models: Built model tree nodes shown on the home page.
        agents: Canonical agent views for the home page leaderboard.
        stats: Registry statistics and learned-baseline rows for templates.
        draws: Combined draw and stop records used to compute exploration focus.
    """
    render(
        "index.html",
        "index.html",
        models=models,
        explore=explore_focus(models, draws),  # draws and stops: proven dead counts as verified
        stats=stats,
        dashboard=dashboard(stats["verdicts"], models),
        agents=agents,
        fdr=false_discovery(models),
        agreement=reviewer_agreement(models),
        contested=contested_units(models),
    )
    if stats["baseline"]:  # each model page with a baseline links to it (#3272, #5838)
        render("learned-baseline.html", "learned-baseline.html", stats=stats)


def _render_unit_page(
    layer,
    neuron,
    *,
    render: Renderer,
    model,
    rows: dict,
    studied: set,
    alignment: dict,
    sisters: tuple[dict, dict, dict],
    named_by: dict,
    circuit_of: dict,
    stops: dict,
) -> None:
    """Load one unit's full records, then render its experiment and unit pages.

    Args:
        layer: The layer node that contains ``neuron``.
        neuron: The unit node to render.
        render: The site renderer callable.
        model: The model node that owns ``layer``.
        rows: Backfilled wiring rows keyed by record identifier.
        studied: Unit page hrefs that the build writes.
        alignment: Aligned dictionary latent rows keyed by pole slug.
        sisters: ``(sister_rows, tests, head_rows)`` tuple for sister views.
        named_by: Reverse lookup from match slug to source sister rows.
        circuit_of: Map from unit href to its circuit or hub page href.
        stops: Stop records keyed by unit href.
    """
    sister_rows, tests, head_rows = sisters
    with full_records(neuron.experiments):  # only this unit's evidence in memory (#4652)
        circuit = circuit_of.get(neuron.href)
        for rank, e in enumerate(neuron.experiments, 1):
            view = _experiment_view(e, studied, rows, circuit)
            unit = {"model": model, "layer": layer, "neuron": neuron}
            render(e.href, "experiment.html", **unit, v=view, rank=rank)
        render(
            neuron.href,
            "superposition.html" if neuron.is_superposition else "neuron.html",  # #4006
            model=model,
            layer=layer,
            neuron=neuron,
            poles=pole_scans(neuron),
            aligned=aligned_latents(model, neuron, alignment, studied),
            sisters=sister_lib.sister_view(
                model.slug, neuron, sister_rows, named_by, studied, tests
            ),
            head_sisters=head_sister_view(model.slug, neuron, head_rows, studied),
            stops=stops.get(neuron.href, []),
        )


def _render_model(
    render: Renderer,
    model,
    rows: dict,
    studied: set,
    alignment: dict | None = None,
    sisters: tuple[dict, dict, dict] = ({}, {}, {}),
    stops: dict | None = None,
) -> None:
    """A model's page, its circuits page (if any), and its layer and unit pages.

    Args:
        render: The site renderer callable.
        model: The model node to render.
        rows: Backfilled wiring rows keyed by record identifier.
        studied: Unit page hrefs that the build writes.
        alignment: Aligned dictionary latent rows keyed by pole slug, or None.
        sisters: ``(sister_rows, tests, head_rows)`` tuple for sister views.
        stops: Stop records keyed by unit href, or None.
    """
    found, found_hubs = circuits_and_hubs(model, rows)
    sister_rows, _, head_rows = sisters
    named_by = sister_lib.by_match_slug(sister_rows)
    graphs = (sister_graphs(model, sister_rows, studied), sister_graphs(model, head_rows, studied))
    shown = {"circuits": found, "hubs": found_hubs, "circuits_page": circuits_href(model.slug),
             "sister_graphs": graphs[0], "head_sister_graphs": graphs[1]}  # fmt: skip
    render(model.href, "model.html", model=model, recent=recent_experiments(model), **shown)
    circuit_of = render_circuits(render, model, found, found_hubs, studied)
    for layer in model.layers:
        render(layer.href, "layer.html", model=model, layer=layer)
    unit_page = partial(
        _render_unit_page,
        render=render,
        model=model,
        rows=rows,
        studied=studied,
        alignment=alignment or {},
        sisters=sisters,
        named_by=named_by,
        circuit_of=circuit_of,
        stops=stops or {},
    )
    units = [(layer, neuron) for layer in model.layers for neuron in layer.pages]
    units += [(layer, stopped_unit(model, n)) for layer in model.layers for n in layer.stopped]
    render_in_parallel(render, unit_page, units)
