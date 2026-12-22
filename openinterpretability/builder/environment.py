"""Shared Jinja2 template environment and site context for static site builds (#8092)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from time import perf_counter

from jinja2 import ChoiceLoader, Environment, PackageLoader, StrictUndefined, select_autoescape
from labinacan.site.render import number_filters
from labinacan.site.structured_data import register as register_structured_data

from openinterpretability import __version__, record_schema
from openinterpretability.builder import charts, palette, pieces, statuses, structured_data
from openinterpretability.builder.agents import agent_href
from openinterpretability.builder.corpora import language_mix
from openinterpretability.builder.heat import heat_html, values_rows
from openinterpretability.builder.significance import evidence_strength
from openinterpretability.builder.standing import ROLES
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.explanation import is_broad
from openinterpretability.core.project import project_links
from openinterpretability.planner import configured_licenses

# Paths the builder (and the Pagefind step after it) owns inside the output dir.
# They are removed before each build so deleted records leave no stale pages.
OWNED_PATHS = ("index.html", "about.html", "404.html", "learned-baseline.html", "models",
               "agents", "users", "neurons", "research", "posts", "data", "pagefind",
               "schema", "fixes", "benchmarks", "patches")  # fmt: skip


# The environment variable that names the file where the build writes its current phase.
# scripts/capped.sh sets it, and keeps the peak memory of each phase (#4805).
PHASE_FILE_VARIABLE = "CAPPED_PHASE_FILE"


def mark_phase(name: str) -> None:
    """Write ``name`` to the file that ``CAPPED_PHASE_FILE`` names, if it is set (#4805).

    The write goes to a temporary file first, and then replaces the phase file. So a
    reader never sees a part of the name.

    Args:
        name: The phase that starts now.

    Examples:
        >>> import os, tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder) / "phase"
        ...     os.environ[PHASE_FILE_VARIABLE] = str(path)
        ...     mark_phase("tree")
        ...     del os.environ[PHASE_FILE_VARIABLE]
        ...     mark_phase("index")  # with no variable, nothing is written
        ...     path.read_text()
        'tree\\n'
    """
    if name in ("tree", "load records", "load the other inputs", "start stats, scrub, exports", "site context", "wait for stats, stats pages", "model EleutherAI--pythia-70m: its unit pages", "wait for parquet"):
        mem = [line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(("RssAnon:", "VmRSS:"))]
        print("PARENT", name, mem, flush=True)
    target = os.environ.get(PHASE_FILE_VARIABLE)
    if not target:
        return
    partial = Path(f"{target}.partial")
    partial.write_text(f"{name}\n")
    os.replace(partial, target)


@dataclass(frozen=True)
class Phase:
    """One step of a build: its name, its wall time and the pages that it wrote (#13791)."""

    name: str
    seconds: float
    pages: int


@dataclass
class BuildReport:
    """What a build wrote, and how long each of its steps took."""

    output_dir: Path
    records_loaded: int
    experiments_published: int
    pages: list[Path] = field(default_factory=list)
    parquet: Path | None = None
    phases: list[Phase] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # lines that `build` prints after the steps

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Record the wall time of the block, and the number of pages that it writes.

        Args:
            name: The step's name in :meth:`phase_table`.

        Yields:
            Nothing. The phase is recorded when the block ends, also when it raises.

        Examples:
            >>> report = BuildReport(Path("."), 0, 0)
            >>> with report.phase("index"):
            ...     report.pages.append(Path("index.html"))
            >>> [(p.name, p.pages) for p in report.phases]
            [('index', 1)]
        """
        mark_phase(name)  # for the peak memory of each phase in scripts/capped.sh (#4805)
        start, before = perf_counter(), len(self.pages)
        try:
            yield
        finally:
            self.phases.append(Phase(name, perf_counter() - start, len(self.pages) - before))
            mark_phase(f"after {name}")

    def phase_table(self) -> str:
        """Return one line for each phase, slowest first: seconds, share of the total, pages.

        Returns:
            The lines, joined by newlines, and last a line for the total.

        Examples:
            >>> report = BuildReport(Path("."), 0, 0)
            >>> report.phases += [Phase("a", 1.0, 0), Phase("b", 3.0, 7)]
            >>> print(report.phase_table())
                 3.0s   75%       7 pages  b
                 1.0s   25%       0 pages  a
                 4.0s  100%       7 pages  total
            >>> print(BuildReport(Path("."), 0, 0).phase_table())
                 0.0s    0%       0 pages  total
        """
        total = sum(p.seconds for p in self.phases)
        whole = Phase("total", total, sum(p.pages for p in self.phases))
        lines = []
        for p in [*sorted(self.phases, key=lambda p: -p.seconds), whole]:
            share = p.seconds / total if total else 0  # a build with no time shows 0%
            lines.append(f"{p.seconds:8.1f}s {share:5.0%} {p.pages:7d} pages  {p.name}")
        return "\n".join(lines)


@cache
def _base_environment() -> Environment:
    """The shared template environment, compiled once per process (#8092)."""
    env = Environment(
        loader=ChoiceLoader(
            [  # this repo's templates first, then labinacan's (#6628)
                PackageLoader("openinterpretability.builder", "templates"),
                PackageLoader("labinacan.site", "templates"),
            ]
        ),
        autoescape=select_autoescape(["html"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        auto_reload=False,
    )
    number_filters(env)  # pct, pct_fine, num, thousands and pval
    register_structured_data(env)  # json_ld, site_graph and the paper pages' tags (#6667)
    env.globals["registry_dataset"] = structured_data.registry_dataset
    env.globals["model_dataset"] = structured_data.model_dataset
    env.globals["experiment_dataset"] = structured_data.experiment_dataset
    env.globals["roles"] = ROLES
    env.globals["charts"] = charts  # page-level charts: the layer map
    env.globals["pieces"] = pieces  # the pieces bars of a model and of a layer
    env.globals["statuses"] = statuses  # unit statuses, their order and colours
    env.globals["is_broad"] = is_broad  # a VERIFIED unit active on most held-out text (#4545)
    env.globals["palette"] = palette  # the status and pole colours
    env.globals["agent_href"] = agent_href  # links from agent names to their pages
    env.globals["agent_name"] = canonical_agent  # one name per model, however it was recorded
    env.globals["evidence_strength"] = evidence_strength  # strong / moderate / weak bands
    env.globals["language_mix"] = language_mix  # a scan's tokens per language
    env.globals["heat_html"] = heat_html  # token heatmaps, built in Python for speed
    env.globals["values_rows"] = values_rows  # and the rows of their values tables
    env.globals["record_schema"] = record_schema.current().as_posix()  # records' schema (#3291)
    return env


def _environment(grid_scale: int = 1) -> Environment:
    """The templates' environment: their filters and globals.

    Args:
        grid_scale: The most studied neurons in any block of any status grid, the one scale
            of every model's grid (#5836).
    """
    env = _base_environment()
    env.globals["grid_scale"] = grid_scale  # the most studied neurons in any grid block
    return env


def _site_context(site_title: str, corpus_sources: dict | None, experiments, pending=()) -> dict:
    """What every page's template gets.

    Args:
        site_title: Site title shown across templates.
        corpus_sources: Fallback corpus metadata keyed by corpus name, or None.
        experiments: Reviewed experiments whose newest verdict sets ``updated_at``.
        pending: Open experiment PR views shown on home and model pages.
    """
    return {
        **project_links(),
        "site_title": site_title,
        "home_label": "Registry",  # the first step of each page's breadcrumb (#6631)
        "corpus_sources": corpus_sources or {},  # for records with no corpus_source of their own
        "model_licenses": configured_licenses(),
        "version": __version__,
        "pending": list(pending),  # open experiment PRs, for the home and model pages
        # From the data, not the clock, so an unchanged registry rebuilds byte for byte.
        "updated_at": max((e.record.verdict.timestamp for e in experiments), default=None),
        "baselines": {},  # each model's learned-basis baseline, once the stats are in (#5838)
    }
