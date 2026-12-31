"""``open-interpretability build``: compile the archived experiments into the static site."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import click

from openinterpretability.builder.registry.pending import open_experiments
from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.core.schemas import COMMITTED_SOURCES
from openinterpretability.crossmodel.head_sisters import DEFAULT_PATH as HEAD_SISTERS_PATH
from openinterpretability.crossmodel.sisters import DEFAULT_PATH as SISTERS_PATH


def _wiki_inputs(wiki_dir, states: dict) -> dict:
    """Return the non-experiment wiki inputs needed by ``compile_site``.

    ``states`` (``planner_states.states_of``) come from the records that the build loaded.

    Args:
        wiki_dir: Path to the experiment archive directory.
        states: Planner state mapping keyed by unit identifier.
    """
    from openinterpretability.builder.figures.concept_map_view import load_maps
    from openinterpretability.builder.pages.explanation_pages import load_views
    from openinterpretability.builder.pages.fix_pages import load_fixes
    from openinterpretability.builder.pages.patch_views import load_patches
    from openinterpretability.builder.registry.circuit_units import load_circuit_data
    from openinterpretability.core.analysis.draws import load_draws, load_stops
    from openinterpretability.core.errata import load_errata
    from openinterpretability.core.records.capability_records import load_scores
    from openinterpretability.crossmodel.circuit_sisters import DEFAULT_PATH as SISTER_CIRCUITS_PATH
    from openinterpretability.crossmodel.concept_map import MAPS_DIR

    return {
        "draws": load_draws(wiki_dir),  # random draws no experiment could audit
        "stops": load_stops(wiki_dir),
        "errata": load_errata(wiki_dir),
        "explanations": load_views(wiki_dir, states),  # each prompt's explanations, and if stale
        "fixes": load_fixes(wiki_dir),  # the newest version of each fix (#13182)
        "patches": load_patches(wiki_dir),  # each sealed patch, with its units (#15079)
        "scores": load_scores(wiki_dir),  # on the capability benchmarks (#15061)
        # registry circuits, their records, hub norms and their tasks in other models (#8561)
        "circuits": load_circuit_data(wiki_dir, sisters_path=SISTER_CIRCUITS_PATH),
        "concept_map": load_maps(MAPS_DIR),  # the shared concept map (#4422, #4586)
    }


def _load(wiki_dir: Path):
    """Return the slim archive, its records, the other inputs and the seconds they took.

    Each record is held slim as it loads (``builder.archive.build_archive``, #4652). The records
    are the one copy that the build holds: ``compile_site`` takes them over.

    Args:
        wiki_dir: Path to the experiment archive directory.
    """
    from openinterpretability.builder.archive.build_archive import BuildArchive, archived_units
    from openinterpretability.builder.archive.wiki import load_archive_paths
    from openinterpretability.builder.environment import mark_phase
    from openinterpretability.core.errata import load_errata
    from openinterpretability.planning.planner_states import states_of

    mark_phase("load records")  # for the peak memory of each phase (scripts/capped.sh, #4805)
    start = perf_counter()
    archive = BuildArchive(load_errata(wiki_dir), archived_units(wiki_dir))
    archive.compact = True
    pairs = load_archive_paths(wiki_dir, keep=archive)
    mark_phase("load the other inputs")
    # The slim records hold no probe results: the archive kept what they gave (#4805).
    inputs = _wiki_inputs(wiki_dir, states_of(pairs, archive.errata, facts=archive.facts))
    return archive, [record for _, record in pairs], inputs, perf_counter() - start


def _print_report(report, loaded: float, output_dir: Path) -> None:
    """Print what the build wrote, and where its time went, so each deploy log has it (#13791).

    Args:
        report: The ``BuildReport`` that ``compile_site`` returned.
        loaded: The seconds that loading the records took.
        output_dir: Destination directory of the built site.
    """
    click.echo(f"Published {report.experiments_published} experiments: {len(report.pages)} "
               f"pages, {report.parquet} → {output_dir}")  # fmt: skip
    click.echo(f"Loaded the records in {loaded:.1f}s. Build steps, slowest first:")
    click.echo(report.phase_table())
    for note in report.notes:  # such as each model's units that the page cache kept
        click.echo(note)


@cli.command()
@wiki_dir_option("Experiment archive (wiki/experiments/**/<id>.json).", exists=True)
@click.option(
    "--output-dir", default=Path("dist"), show_default=True, type=click.Path(path_type=Path)
)
@click.option(
    "--wiring",
    "wiring_path",
    default=Path("docs/analyses/wiring.jsonl"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Backfilled wiring (`open-interpretability wiring-backfill`) for records without "
    "their own; skipped if missing.",
)
@click.option(
    "--corpus-sources",
    "source_paths",
    multiple=True,
    default=[Path(name) for name in COMMITTED_SOURCES],
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Corpus sidecars that give the source of records which scanned their corpus "
    "(matched by SHA-256) without recording one, shown as inferred; skipped if missing.",
)
@click.option(
    "--alignment",
    "alignment_path",
    default=Path("docs/analyses/dictionary-alignment.jsonl"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Dictionary latents aligned with each neuron pole (`open-interpretability crossref`); "
    "skipped if missing.",
)
@click.option(
    "--sisters",
    "sisters_path",
    default=SISTERS_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Each VERIFIED pole's matches in other models (`open-interpretability sisters`); "
    "skipped if missing.",
)
@click.option(
    "--head-sisters",
    "head_sisters_path",
    default=HEAD_SISTERS_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Each VERIFIED head's matches in other models (`open-interpretability head-sisters`); "
    "skipped if missing.",
)
@click.option(
    "--coverage",
    "coverage_path",
    default=Path("docs/analyses/registry-coverage.jsonl"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Registry coverage rows (`open-interpretability coverage`) for the home page; "
    "skipped if missing.",
)
@click.option(
    "--papers",
    "papers_dir",
    default=Path("papers"),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="The papers of the Research section; the section is empty if missing.",
)
@click.option(
    "--posts",
    "posts_dir",
    default=Path("posts"),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="The posts of the Posts section; the section is empty if missing.",
)
@click.option(
    "--paper-pdfs/--no-paper-pdfs",
    default=True,
    show_default=True,
    help="Print a PDF of each paper with headless Chrome ($OPENINTERPRETABILITY_CHROME, else the "
    "usual paths). Skipped, with a note, when no Chrome is found.",
)
@click.option(
    "--jobs",
    type=click.IntRange(min=1),
    default=None,
    help="Worker processes that render the unit pages. Default: one per CPU. 1 renders in "
    "this process.",
)
@click.option(
    "--full",
    is_flag=True,
    help="Render every unit page, though the page cache holds it, and write the cache again "
    "(#13791).",
)
def build(  # noqa: PLR0913 (one option per input file)
    wiki_dir,
    output_dir,
    wiring_path,
    source_paths,
    alignment_path,
    sisters_path,
    head_sisters_path,
    coverage_path,
    papers_dir,
    posts_dir,
    paper_pdfs,
    jobs,
    full,
):
    """Compile every archived experiment into static pages and data/registry.parquet.

    \f
    Args:
        wiki_dir: Path to the experiment archive directory.
        output_dir: Destination directory for the built static site.
        wiring_path: Backfilled wiring JSONL for records without their own.
        source_paths: Corpus sidecar paths used to infer missing corpus sources.
        alignment_path: JSONL mapping neuron poles to dictionary latents.
        sisters_path: JSONL of verified pole matches across models.
        head_sisters_path: JSONL of verified attention head matches across models.
        coverage_path: Registry coverage JSONL displayed on the home page.
        papers_dir: Directory containing papers for the Research section.
        posts_dir: Directory containing posts for the Posts section.
        paper_pdfs: Print PDFs for papers with headless Chrome when true.
        jobs: Worker process count for rendering unit pages.
        full: Render every unit page with no use of the page cache.
    """
    from labinacan.site.parallel import default_jobs
    from labinacan.site.takedowns import activate, load_takedowns

    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.pages.head_sister_view import by_source
    from openinterpretability.builder.pages.model_facts import load_model_facts
    from openinterpretability.builder.registry.coverage import load_rows as load_coverage
    from openinterpretability.builder.registry.users import load_users
    from openinterpretability.checking.wiring_backfill import packed_rows
    from openinterpretability.core.project import project_links
    from openinterpretability.corpora.corpus import load_sources
    from openinterpretability.crossmodel.crossref import load_rows as load_alignment
    from openinterpretability.crossmodel.head_sisters import load_rows as load_head_sisters
    from openinterpretability.crossmodel.sisters import load_rows as load_sisters
    from openinterpretability.planning.planner import configured_models

    activate(load_takedowns(wiki_dir))  # before any text is scrubbed; workers fork after this
    archive, records, inputs, loaded = _load(wiki_dir)
    report = compile_site(
        records,
        output_dir,
        wiring_rows=packed_rows(wiring_path),
        corpus_sources=load_sources(source_paths),
        alignment_rows=load_alignment(alignment_path),
        sister_rows=load_sisters(sisters_path),
        head_sister_rows=by_source(load_head_sisters(head_sisters_path)),
        papers_dir=papers_dir,
        posts_dir=posts_dir,
        model_facts=load_model_facts(configured_models()),  # config.json only, no weights
        jobs=jobs or default_jobs(),
        users=load_users(project_links()["repo_url"], wiki_dir),
        coverage_rows=load_coverage(coverage_path),
        paper_pdfs=paper_pdfs,
        pending=open_experiments(),
        archive=archive,
        full=full,
        **inputs,
    )
    _print_report(report, loaded, output_dir)
