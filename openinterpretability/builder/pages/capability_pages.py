"""Benchmark pages: the score of each model and each fix on capability benchmarks (#15061).

``open-interpretability build`` writes ``benchmarks/index.html`` and one page for each
benchmark, ``benchmarks/<name>.html``. A model's page and a fix's page show their own
scores from the same :class:`CapabilityView`. A score that nobody measured is shown as
"not measured". These benchmarks score models. The explainer benchmark (docs/benchmark.md)
scores explanations.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from openinterpretability.builder.pages.fix_pages import FixView
from openinterpretability.capability.definitions import BENCHMARKS, CapabilityBenchmark
from openinterpretability.capability.needed import pin
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.records.capability_records import (
    CapabilityScore,
    Change,
    Scores,
    record_path,
)

BENCHMARKS_INDEX = "benchmarks/index.html"


@dataclass(frozen=True)
class ScoreRow:
    """One row of a score table: a model, or one of its fixes."""

    model: str
    fix: FixView | None = None
    score: CapabilityScore | None = None  # None: not measured
    change: Change | None = None  # what the fix does to the model's score

    @property
    def source(self) -> str | None:
        """The score's record in the repository, or None when it was not measured.

        Examples:
            >>> ScoreRow("org/m").source is None
            True
        """
        return record_path(DEFAULT_WIKI_DIR, self.score).as_posix() if self.score else None


def points(value: float) -> str:
    """A difference of two shares in percentage points, always with its sign.

    Args:
        value: The difference, such as ``-0.0091``.

    Returns:
        The points, with one decimal and a true minus sign.

    Examples:
        >>> points(-0.0091), points(0.0123), points(0.0)
        ('−0.9', '+1.2', '0.0')
    """
    text = f"{100 * value:+.1f}"
    return "0.0" if text[1:] == "0.0" else text.replace("-", "−")


class CapabilityView:
    """What the pages read: every score by benchmark, with each model's fixes."""

    def __init__(self, scores: Scores, fixes: Iterable[FixView] = ()):
        """Keep the scores and the fixes.

        Args:
            scores: The registry's scores.
            fixes: The newest version of each fix.
        """
        self.scores, self.fixes = scores, list(fixes)
        self.benchmarks: list[CapabilityBenchmark] = list(BENCHMARKS.values())
        self.points = points

    def fix_row(self, benchmark: CapabilityBenchmark, fix: FixView) -> ScoreRow:
        """The row of one fix.

        Args:
            benchmark: The benchmark.
            fix: The fix.

        Returns:
            The row. It has no score when the fix has no patch or its patch has no score.

        Examples:
            >>> from openinterpretability.core.records.fix_records import FixProblem, FixRecord
            >>> problem = FixProblem.model_construct(model_name="org/m")
            >>> fix = FixView(FixRecord.model_construct(problem=problem, chosen=None), "s")
            >>> view = CapabilityView(Scores([]), [fix])
            >>> view.fix_row(view.benchmarks[0], fix) == ScoreRow("org/m", fix)
            True
        """
        model, chosen = fix.record.problem.model_name, fix.record.chosen
        if chosen is None or chosen.patch_id is None:
            return ScoreRow(model, fix)
        used = pin(benchmark)
        return ScoreRow(model, fix, self.scores.newest(used, model, chosen.patch_id),
                        self.scores.change(used, model, chosen.patch_id))  # fmt: skip

    def before(self, benchmark: CapabilityBenchmark, row: ScoreRow) -> CapabilityScore | None:
        """The model's own score to show beside a fix's score, or None when not measured.

        Args:
            benchmark: The benchmark.
            row: The fix's row.

        Returns:
            The score that the fix is compared with, else the model's newest score.

        Examples:
            >>> benchmark = next(iter(BENCHMARKS.values()))
            >>> CapabilityView(Scores([])).before(benchmark, ScoreRow("org/m")) is None
            True
        """
        if row.change is not None:
            return row.change.before
        return self.scores.newest(pin(benchmark), row.model)

    def rows(self, benchmark: CapabilityBenchmark, models: Sequence[str]) -> list[ScoreRow]:
        """The rows of some models, each model followed by its fixes.

        Args:
            benchmark: The benchmark.
            models: The models' names.

        Returns:
            The rows.

        Examples:
            >>> CapabilityView(Scores([])).rows(next(iter(BENCHMARKS.values())), ["org/m"])
            [ScoreRow(model='org/m', fix=None, score=None, change=None)]
        """
        out = []
        for model in models:
            out.append(ScoreRow(model, score=self.scores.newest(pin(benchmark), model)))
            own = (f for f in self.fixes if f.record.problem.model_name == model)
            out.extend(self.fix_row(benchmark, f) for f in own)
        return out

    def measured(self, benchmark: CapabilityBenchmark) -> int:
        """How many models have a score on the benchmark.

        Args:
            benchmark: The benchmark.

        Returns:
            The number of models, without their fixes.

        Examples:
            >>> CapabilityView(Scores([])).measured(next(iter(BENCHMARKS.values())))
            0
        """
        models = {r.model_name for r in self.scores.records if r.patch_id is None}
        return sum(self.scores.newest(pin(benchmark), m) is not None for m in models)


def render_benchmarks(render, view: CapabilityView, pages: dict[str, str | None]) -> None:
    """Write the Benchmarks index and one page for each benchmark.

    Args:
        render: The site's renderer.
        view: The scores and the fixes.
        pages: Each model's page by the model's name, or None for a model with no page. A
            model that has a score and is not here comes last, with no link.

    Examples:
        >>> render = lambda href, template, **context: print(href)
        >>> render_benchmarks(render, CapabilityView(Scores([])), {})
        benchmarks/index.html
        benchmarks/lambada-openai.html
        benchmarks/arc-easy.html
        benchmarks/arc-easy-stop.html
    """
    scored = {r.model_name for r in view.scores.records}
    models = [*pages, *sorted(scored - set(pages))]
    render(BENCHMARKS_INDEX, "benchmarks/benchmarks.html", view=view)
    for benchmark in view.benchmarks:
        render(f"benchmarks/{benchmark.name}.html", "benchmarks/benchmark.html", view=view,
               benchmark=benchmark, rows=view.rows(benchmark, models), pages=pages)  # fmt: skip
