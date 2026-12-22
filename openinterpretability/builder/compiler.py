"""Compile every archived experiment into a static site under ``dist/``.

Pages follow the registry hierarchy: the index, then a page per model, layer and unit.
A neuron's page is ``models/<model>/L<layer>/N<idx>.html``, and a head's ``H<idx>.html``.
Each unit page lists all of its experiments, null results too, most conclusive first.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from labinacan.site.parallel import render_in_parallel
from labinacan.site.pii import save_spans
from labinacan.site.render import Renderer, clean_owned, write_redirect
from pydantic import ValidationError

from openinterpretability import sisters as sister_lib
from openinterpretability.builder import pieces
from openinterpretability.builder.agents import (
    agents_view,
    contributors_view,
    legacy_redirects,
)
from openinterpretability.builder.aligned import aligned_latents
from openinterpretability.builder.capability_pages import CapabilityView, render_benchmarks
from openinterpretability.builder.circuit_pages import render_circuits
from openinterpretability.builder.circuits import circuits_and_hubs
from openinterpretability.builder.dashboard import dashboard
from openinterpretability.builder.environment import (
    OWNED_PATHS,
    BuildReport,
    _base_environment,  # noqa: F401  (re-exported)
    _environment,
    _site_context,
)
from openinterpretability.builder.experiment_view import (  # noqa: F401  (re-exported)
    OUTCOMES,
    _experiment_view,
    _explanation_window,
    explanation_view,
)
from openinterpretability.builder.feeds import write_feeds
from openinterpretability.builder.fix_pages import by_model as fix_by_model
from openinterpretability.builder.head_sister_view import head_sister_view
from openinterpretability.builder.model_facts import ModelFacts, model_page_extras, render_models
from openinterpretability.builder.neuronpedia_export import export_neuronpedia
from openinterpretability.builder.page_cache import UnitPageCache, cache_dir, site_digest
from openinterpretability.builder.parquet_export import export_draws
from openinterpretability.builder.patch_pages import PatchSet, layers_of, render_patches
from openinterpretability.builder.pending import with_pages
from openinterpretability.builder.pole_scans import pole_scans
from openinterpretability.builder.recent import recent_experiments
from openinterpretability.builder.registry_apart import export_apart, stats_apart
from openinterpretability.builder.registry_pii import scrub_experiments
from openinterpretability.builder.registry_stats import registry_stats  # noqa: F401  (re-exported)
from openinterpretability.builder.row_cache import RowCache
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
    build_tree,
    circuits_href,
    false_discovery,
)
from openinterpretability.core.capability_records import Scores
from openinterpretability.core.draws import ChosenStop
from openinterpretability.core.errata import Erratum
from openinterpretability.core.exceptions import RegistryError
from openinterpretability.core.project import project_links
from openinterpretability.core.schemas import AuditRecord

# The number of unit pages that one set of forked page workers renders (#4805). A worker
# shares the build's memory pages until one of the two writes to a page. Then the kernel
# copies that page. Each full record that a worker loads writes to more shared pages, so a
# worker's private memory grows with each unit that it renders. So the build forks new
# workers after this number of units, and the old workers give their copies back. With 200
# in place of 500, the peak of the deploy build fell from 3.9 to 3.6 GiB, with no more time.
UNITS_PER_FORK = 200

import os as _os  # PROBE #4805, not for merge
import sys as _sys
import resource as _resource

_PROBE = {"pid": None, "n": 0, "steps": {}, "last": 0, "first": 0}


def _priv() -> int:
    try:
        with open("/proc/self/smaps_rollup") as f:
            return sum(int(l.split()[1]) for l in f if l.startswith(("Private_Dirty", "Private_Clean")))
    except OSError:
        return 0


def _mark(step: str) -> None:
    if _PROBE["pid"] != _os.getpid():
        now = _priv()
        _PROBE.update(pid=_os.getpid(), n=0, steps={}, last=now, first=now)
        print(f"PROBE {_os.getpid()} fork-start private={now // 1024} MiB", file=_sys.stderr, flush=True)
    if _PROBE["n"] >= 3 and _PROBE["n"] != 49: return
    faults = _resource.getrusage(_resource.RUSAGE_SELF).ru_minflt
    if _PROBE["n"] == 0: print(f"FAULT {_os.getpid()} {step} {faults}", flush=True)
    now = _priv()
    _PROBE["steps"][step] = _PROBE["steps"].get(step, 0) + now - _PROBE["last"]
    _PROBE["last"] = now


def _unit_done(href: str) -> None:
    _PROBE["n"] += 1
    n = _PROBE["n"]
    if n <= 3 or n % 50 == 0:
        steps = " ".join(f"{k}={v // 1024}" for k, v in _PROBE["steps"].items())
        grown = (_PROBE["last"] - _PROBE["first"]) // 1024
        print(f"PROBE {_os.getpid()} units={n} {href} grown={grown} MiB private={_PROBE['last'] // 1024} MiB steps(MiB): {steps}", file=_sys.stderr, flush=True)


def load_records(audits_dir: Path) -> list[AuditRecord]:
    """Load every ``*.json`` audit record under ``audits_dir`` (recursively).

    Args:
        audits_dir: Directory tree that holds JSON audit record files.

    Returns:
        The records, in path order.

    Raises:
        RegistryError: A file is not a valid record.

    Examples:
        >>> load_records(getfixture("tmp_path"))
        []
    """
    records = []
    for path in sorted(Path(audits_dir).rglob("*.json")):
        try:
            records.append(AuditRecord.model_validate_json(path.read_text()))
        except ValidationError as exc:
            raise RegistryError(f"{path}: invalid audit record\n{exc}") from exc
    return records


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
    patches: Sequence = (),  # builder/patch_views.load_patches
    scores: Scores | None = None,  # core/capability_records.load_scores
    circuits: dict | None = None,  # builder/circuit_units.load_circuit_data
    concept_map: dict | None = None,  # builder/concept_map_view.load_maps
    archive: SlimArchive | None = None,  # the records were loaded slim by it (slim.py)
    full: bool = False,  # render every unit page, and write the page cache again (#13791)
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
        patches: Patch views from ``builder/patch_views.load_patches`` (#15079).
        scores: Capability scores from ``core.capability_records.load_scores`` (#15061).
        circuits: Per-model circuit data from ``builder/circuit_units.load_circuit_data``.
        concept_map: Shared concept map data from ``builder/concept_map_view.load_maps``.
        archive: Slim archive handle when ``records`` were loaded slim (``slim.py``).
        full: Render every unit page, though the page cache holds it (``build --full``).

    Returns:
        The report: what the build wrote.
    """
    rows, output_dir = wiring_rows or {}, Path(output_dir)
    report = BuildReport(output_dir, len(records), 0)
    phase = report.phase  # each step's wall time and pages, printed by `build` (#13791)
    with phase("clean"):
        clean_owned(output_dir, OWNED_PATHS)
        output_dir.mkdir(parents=True, exist_ok=True)
    with phase("tree"):
        facts = getattr(archive, "facts", None)  # a BuildArchive's (build_archive.py, #4805)
        models = build_tree(records, errata, users, archive and archive.claims, facts)
        add_stopped(models, (*draws, *stops))  # neurons that only stopped scans cover
        add_members(models)  # the neurons of each superposition, linked back to it
    experiments = [e for m in models for la in m.layers for n in la.units for e in n.experiments]
    report.experiments_published = len(experiments)
    hand_over(records, experiments, archive and archive.paths)  # each slim record's file
    wiring = getattr(archive, "wiring", {})
    for experiment in experiments:
        experiment.circuit_wiring = wiring.get(experiment.loaded, ())
    # Statistics read the true text: build_tree counts near-duplicate probes, and the queries
    # group readings by explanation. Only what the site publishes is scrubbed. The two
    # run in spawned processes while the pages render: a fork held a copy of 1.5 GiB of the
    # tree (registry_apart.py, #4805).
    row_cache = RowCache.open()  # each record's evidence columns from earlier builds (#14151)
    with phase("start stats, scrub, exports"):
        stats_result = stats_apart(experiments, draws, corpus_sources, jobs)
        scrub_experiments(experiments)  # what the pages show: the record and its errata notes
        parquet = export_apart(experiments, output_dir, corpus_sources, jobs, row_cache)
        export_draws(draws, output_dir)  # random draws no experiment could audit
        export_neuronpedia(experiments, output_dir, project_links()["repo_url"])

    with phase("site context"):
        studied = {
            n.href for m in models for layer in m.layers for n in (*layer.pages, *layer.stopped)
        }
        shown_pending = with_pages(pending, studied)
        common = _site_context(site_title, corpus_sources, experiments, shown_pending)
        common |= model_page_extras(coverage_rows or {}, explanations, circuits or {}, concept_map)
        common["fixes_by_model"] = fix_by_model(list(fixes))  # each model page's Fixes (#13526)
        layers = layers_of(model_facts or {})
        common["patches"] = PatchSet(patches, fixes, studied, layers)  # #15079
        common["capability"] = CapabilityView(scores or Scores(()), fixes)  # #15061
    render = Renderer(_environment(pieces.grid_scale(models)), output_dir, common, report, jobs)
    folder = cache_dir()  # the unit pages of earlier builds (builder/page_cache.py)
    kept = folder and UnitPageCache(folder, site_digest(render.env, common), read=not full)
    by_unit = stops_by_unit((*draws, *stops))
    with phase("wait for stats, stats pages"):
        stats = stats_for_pages(render, stats_result(), explanations, fixes)  # model pages use it
    sisters = (sister_rows or {}, sister_lib.sister_tests(experiments), head_sister_rows or {})
    for model in models:
        with phase(f"model {model.slug}: its unit pages"):
            _render_model(render, model, rows, studied, alignment_rows or {}, sisters, by_unit,
                          kept)  # fmt: skip
    with phase("sister pages"):
        render_sister_pages(render, models, sister_rows or {}, experiments, studied)  # #6639
    with phase("models page, unstudied models"):
        model_rows = render_models(render, models, model_facts or {}, _render_model,
                                   (*draws, *stops))  # fmt: skip
    with phase("benchmark pages"):
        pages = {r["name"]: r["href"] for r in model_rows}
        render_benchmarks(render, common["capability"], pages)
    with phase("patch pages"):
        render_patches(render, common["patches"], pages)
    with phase("agents and users"):
        agents = _render_agents(render, experiments, output_dir, report)
    with phase("index"):
        count_pageless_neurons(stats["totals"], models)  # stopped ones, and superposition members
        _render_index(render, models, agents, stats, (*draws, *stops))
    with phase("wait for parquet"):
        report.parquet = parquet()
    with phase("reference pages"):
        render_reference_pages(render, papers_dir, report, paper_pdfs, explanations, posts_dir,
                               studied, fixes)  # fmt: skip
    with phase("feeds"):
        write_feeds(report, experiments, common, model_rows)  # sitemap, feed, robots, llms.txt
    with phase("save caches"):
        _save_caches()
        if kept:
            kept.prune()  # the files of units that this build did not render
    return report


def _save_caches() -> None:
    """Keep the matches of new text and the significance of new records for the next build."""
    save_spans()
    P_USEFUL.save()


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
    kept: UnitPageCache | None = None,
) -> None:
    """Write one unit's experiment and unit pages, from the page cache or by a render.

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
        kept: The page cache, or None to render with no cache.
    """
    sister_rows, tests, head_rows = sisters
    inputs = {"model": model, "layer": layer, "rows": rows, "studied": studied,
              "alignment": alignment, "sister_rows": sister_rows, "tests": tests,
              "head_rows": head_rows, "named_by": named_by, "circuit_of": circuit_of,
              "stops": stops}  # fmt: skip
    _mark("between")
    draw = partial(_draw_unit, render, neuron)
    if kept is None:
        draw(inputs)
    else:  # the cache records each lookup into the inputs (builder/page_cache.py)
        kept.render(neuron.href, neuron, inputs, render.output_dir, render.report, draw)
    _mark("after_draw_or_cache")
    _unit_done(neuron.href)


def _draw_unit(render: Renderer, neuron, inputs) -> None:
    """Load one unit's full records, then render its experiment and unit pages.

    Args:
        render: The site renderer callable.
        neuron: The unit node to render.
        inputs: The shared inputs by name, as ``_render_unit_page`` lists them.
    """
    model, layer, studied, rows = (inputs[k] for k in ("model", "layer", "studied", "rows"))
    circuit_of, stops, named_by = inputs["circuit_of"], inputs["stops"], inputs["named_by"]
    sister_rows, tests, head_rows = inputs["sister_rows"], inputs["tests"], inputs["head_rows"]
    alignment = inputs["alignment"]
    _mark("cache_lookup")
    with full_records(neuron.experiments):  # only this unit's evidence in memory (#4652)
        _mark("full_records_load")
        circuit = circuit_of.get(neuron.href)
        for rank, e in enumerate(neuron.experiments, 1):
            view = _experiment_view(e, studied, rows, circuit)
            _mark("view")
            unit = {"model": model, "layer": layer, "neuron": neuron}
            render(e.href, "experiment.html", **unit, v=view, rank=rank)
            _mark("template")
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
        _mark("unit_page")
    _mark("full_records_drop")


def _render_model(
    render: Renderer,
    model,
    rows: dict,
    studied: set,
    alignment: dict | None = None,
    sisters: tuple[dict, dict, dict] = ({}, {}, {}),
    stops: dict | None = None,
    kept: UnitPageCache | None = None,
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
        kept: The page cache of the unit pages, or None.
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
        kept=kept,
    )
    units = [(layer, neuron) for layer in model.layers for neuron in layer.pages]
    units += [(layer, stopped_unit(model, n)) for layer in model.layers for n in layer.stopped]
    if kept:  # each unit's cache file before the render, to count the kept units
        before = kept.stamps(neuron.href for _, neuron in units)
        kept.units.update(before)
    for start in range(0, len(units), UNITS_PER_FORK):  # new workers for each part (#4805)
        render_in_parallel(render, unit_page, units[start : start + UNITS_PER_FORK])
    if kept:  # the deploy log shows how many units the cache kept (#13791)
        render.report.notes.append(kept.tally(model.slug, before))
