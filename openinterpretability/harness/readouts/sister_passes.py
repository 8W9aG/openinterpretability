"""The sister search over many model pairs, with each model read once per stage.

:func:`~openinterpretability.harness.readouts.sisters.find_sisters` gives the method. A search per
pair reads
both models over the whole corpus twice, so its cost grows with the number of pairs. This
module splits the same computation into four stages:

1. **Source series.** Each source model runs to its deepest new pole. Each pole's value
   at every token goes to the CPU.
2. **Forward.** Each other model runs over every layer. Each layer is correlated with
   every incoming series, at the boundaries that the two tokenizations share.
3. **Match series and references.** Each other model runs to the deepest layer needed. It
   keeps each match's series. It also sums each source pole's covariance with the raw
   activations of its top match's layer. The reference is estimated from these sums
   (:mod:`openinterpretability.harness.readouts.sister_reference`, #8284). One layer of the first
   job also gets a real rotation, as a logged check of the estimate.
4. **Backward.** Each source model runs over every layer, correlated with the incoming
   match series.

Each stage loads one model at a time and frees it before the next. Hooks keep only the
rows that a stage reads, not the whole ``[batch, seq, width]`` activation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.sister_pass_helpers import (  # noqa: F401 - re-exported
    _boundaries,
    _cat,
    _free,
    _gather,
    _job_groups,
    _keys,
    _pack,
    _passes,
    _select,
    _split,
    _strengths,
    _take,
    _union,
    _width,
)
from openinterpretability.harness.readouts.sister_reference import CovarianceSums
from openinterpretability.harness.readouts.sisters import (
    Correlations,
    Sisters,
    Tokens,
    Unit,
    _top,
    pole_columns,
    rotation,
    tokenize,
)
from openinterpretability.harness.runtime.memory_helpers import close_checkpoint
from openinterpretability.harness.scanning.scan import BATCH_TOKENS

# A model as a stage loads it: (name, revision).
ModelKey = tuple[str, str | None]
# The largest total size of the correlation sums that one pass keeps, on the CPU.
CORRELATION_BYTES = 3 * 1024**3


@dataclass
class Job:
    """One ordered pair: the ``units`` of ``source`` to match in ``other``.

    The search fills in the fields after ``other_name``. ``other_name`` seeds the check's
    rotation, as ``find_sisters`` seeds its rotations.
    """

    source: ModelKey
    other: ModelKey
    units: list[Unit]
    other_name: str
    found: dict[Unit, Sisters] = field(default_factory=dict)
    tokens: int = 0  # positions paired
    readable: int = 0  # the source's tokens, less each text's first
    source_revision: str | None = None
    other_revision: str | None = None
    source_layers: int = 0
    other_layers: int = 0
    # Working state between stages.
    rows: list[tuple[list[int], list[int]]] = field(default_factory=list)  # per document
    matches: list[list] = field(default_factory=list)
    match_units: list[Unit] = field(default_factory=list)
    match_series: list[torch.Tensor | None] = field(default_factory=list)  # per document
    back: list = field(default_factory=list)  # per match unit: its best source partner
    by_layer: dict[int, list[int]] = field(default_factory=dict)
    rotated: dict[int, CovarianceSums] = field(default_factory=dict)
    check_layer: int | None = None  # the layer that also gets a real rotation
    check_corr: Correlations | None = None
    # The check: (layer, real references, estimates), for the poles of that layer.
    check: tuple[int, list[float], list[float]] | None = None


@dataclass
class _Model:
    """What the search keeps of one model between stages."""

    tokens: list[Tokens] = field(default_factory=list)
    units: list[Unit] = field(default_factory=list)  # its new poles, as a source
    series: list[torch.Tensor | None] = field(default_factory=list)  # per document


def search(
    jobs: Sequence[Job],
    load: Callable[[str, str | None], NeuronHookRunner],
    texts: Sequence[str],
    *,
    k: int = 5,
    batch_tokens: int = BATCH_TOKENS,
    correlation_bytes: int = CORRELATION_BYTES,
    progress: Callable[[str, int], None] | None = None,
    done: Callable[[Job], None] | None = None,
) -> None:
    """Fill in each job's sisters, in four stages over the corpus (module docstring).

    A job is complete when the backward stage of its source model ends. Then the search
    calls ``done`` with the job at once, before it loads the next model. So a run that
    stops keeps the jobs that are complete (#13732).

    Args:
        jobs: Ordered source-to-target sister-search jobs updated in place.
        load: Loader callable ``(model_name, revision) -> NeuronHookRunner``.
        texts: Corpus documents read across all four stages.
        k: Number of top candidate matches to record per source unit.
        batch_tokens: Maximum padded token count per forward pass.
        correlation_bytes: Byte budget for float64 correlation sums held at once.
        progress: Optional callback ``(stage, token_count)`` reporting progress.
        done: Optional callback that receives each job when it is complete.
    """
    run = _Stages(list(jobs), load, texts, k, batch_tokens, correlation_bytes, progress)
    for key in _keys(j.source for j in jobs):
        run.source_series(key)
    for key in _keys(j.other for j in jobs):
        run.forward(key)
    for key in _keys(j.other for j in jobs):
        run.match_series(key)
    for key in _keys(j.source for j in jobs):
        run.backward(key)
        for job in (j for j in jobs if j.source == key):
            job.found = run.result(job)
            job.rows, job.match_series, job.rotated, job.back = [], [], {}, []
            job.check_corr = None
            if done is not None:
                done(job)


@dataclass
class _Stages:
    """Coordinator holding cross-stage model state for a batched sister search."""

    jobs: list[Job]
    load: Callable[[str, str | None], NeuronHookRunner]
    texts: Sequence[str]
    k: int
    batch_tokens: int
    correlation_bytes: int
    progress: Callable[[str, int], None] | None
    models: dict[ModelKey, _Model] = field(default_factory=dict)
    checked: bool = False  # one real rotation per search, as a check of the estimate

    def tick(self, stage: str, n: int) -> None:
        """Report stage progress when a callback was supplied.

        Args:
            stage: Current stage name.
            n: Processed token count to report.
        """
        if self.progress:
            self.progress(stage, n)

    def source_series(self, key: ModelKey) -> None:
        """Run stage 1: record each new pole of ``key`` at every token of every text.

        Args:
            key: Source ``(model_name, revision)`` pair to load and scan.
        """
        jobs = [j for j in self.jobs if j.source == key]
        runner = self.load(*key)
        model = self.models[key] = _Model([tokenize(runner, t) for t in self.texts])
        model.units = list(dict.fromkeys(u for j in jobs for u in j.units))
        everything = [list(range(len(t.ids))) for t in model.tokens]
        model.series = [None] * len(self.texts)
        columns = {}
        for layer, idx, _ in model.units:
            columns.setdefault(layer, []).append(idx)
        for docs, rows in _passes(runner, model.tokens, everything, columns, self.batch_tokens):
            series = _strengths(rows, columns, model.units)
            for d, part in _split(series, docs, [len(everything[d]) for d in docs]):
                model.series[d] = part
            self.tick("source", sum(len(everything[d]) for d in docs))
        # Leave out each document's first token so readable matches shared-boundary coverage.
        readable = sum(max(len(t.ids) - 1, 0) for t in model.tokens)
        for job in jobs:
            job.readable, job.source_layers = readable, runner.n_layers
            job.source_revision = _revision(runner)
        close_checkpoint(runner.model)
        del runner
        _free()

    def forward(self, key: ModelKey) -> None:
        """Run stage 2: find each job's ``k`` best poles over every layer of ``key``.

        Args:
            key: Comparison ``(model_name, revision)`` pair to load and correlate.
        """
        jobs = [j for j in self.jobs if j.other == key]
        runner = self.load(*key)
        tokens = self.models.setdefault(key, _Model()).tokens or [
            tokenize(runner, t) for t in self.texts
        ]
        self.models[key].tokens = tokens
        for job in jobs:
            src = self.models[job.source].tokens
            pairs = zip(src, tokens, strict=True)  # pragma: no mutate, equivalent: same len
            job.rows = [_boundaries(a, b) for a, b in pairs]
            job.other_layers, job.other_revision = runner.n_layers, _revision(runner)
        every = list(range(runner.n_layers))
        corr = self._correlate(runner, tokens, jobs, "forward")
        widths = {layer: runner.mlp_width(layer) for layer in every}
        for job in jobs:
            job.matches = _top(corr[id(job)], every, widths, self.k)
            job.tokens = corr[id(job)].n
        close_checkpoint(runner.model)
        del runner
        _free()

    def match_series(self, key: ModelKey) -> None:
        """Run stage 3: gather each match's series and covariance sums for references.

        Args:
            key: Comparison ``(model_name, revision)`` pair to load and measure.
        """
        jobs = [j for j in self.jobs if j.other == key]
        for job in jobs:
            job.match_units = list(
                dict.fromkeys((m.layer, m.neuron_idx, m.pole) for ms in job.matches for m in ms)
            )
            job.match_series = [None] * len(self.texts)
            job.by_layer = {}
            for i, ms in enumerate(job.matches):  # k >= 1, so every unit has a match
                job.by_layer.setdefault(ms[0].layer, []).append(i)
            job.rotated = {layer: CovarianceSums(len(i)) for layer, i in job.by_layer.items()}
            if not self.checked and job.by_layer:  # the search's one real rotation (#8284)
                self.checked = True
                job.check_layer = min(job.by_layer)
                job.check_corr = Correlations(len(job.by_layer[job.check_layer]))
        runner = self.load(*key)
        self._match_pass(runner, jobs, self.models[key].tokens)
        close_checkpoint(runner.model)
        del runner
        _free()

    def _match_pass(self, runner, jobs, tokens) -> None:  # long-function: one pass, three reads
        """Run one pass of stage 3 for match series, covariance sums, and the check.

        Args:
            runner: Loaded comparison model runner.
            jobs: Jobs whose target model is ``runner``.
            tokens: Tokenized corpus documents for ``runner``.
        """
        turns = {
            job.check_layer: rotation(
                job.other_name, job.check_layer, runner.mlp_width(job.check_layer)
            ).to(runner.device)
            for job in jobs
            if job.check_corr is not None
        }
        layers = {u[0] for j in jobs for u in j.match_units} | {
            layer for j in jobs for layer in j.by_layer
        }
        wanted = _union(tokens, [[r[1] for r in j.rows] for j in jobs])
        for docs, rows in _passes(runner, tokens, wanted, dict.fromkeys(layers), self.batch_tokens):
            for job in jobs:
                sel = _select(docs, wanted, [job.rows[d][1] for d in docs])
                reads = {u[0] for u in job.match_units} | set(job.by_layer)
                picked = {layer: _take(rows[layer], sel) for layer in reads}
                series = _strengths(picked, None, job.match_units)
                counts = [len(job.rows[d][1]) for d in docs]
                for d, part in _split(series, docs, counts):
                    job.match_series[d] = part
                own = self._sources(job, docs, job.units).to(runner.device)
                for layer, idx in job.by_layer.items():
                    job.rotated[layer].add(own[:, idx], picked[layer])
                if job.check_corr is not None:  # the real rotation of one layer, as a check
                    xs = own[:, job.by_layer[job.check_layer]]
                    job.check_corr.add_sources(xs)
                    job.check_corr.add_targets(
                        job.check_layer,
                        xs,
                        pole_columns(picked[job.check_layer] @ turns[job.check_layer]),
                    )
            self.tick("matches", sum(len(wanted[d]) for d in docs))

    def backward(self, key: ModelKey) -> None:
        """Run stage 4: find each match's best partner over every layer of source ``key``.

        Args:
            key: Source ``(model_name, revision)`` pair to load and correlate.
        """
        jobs = [j for j in self.jobs if j.source == key]
        runner = self.load(*key)
        tokens = self.models[key].tokens
        every = list(range(runner.n_layers))
        back = self._correlate(runner, tokens, jobs, "backward")
        widths = {layer: runner.mlp_width(layer) for layer in every}
        for job in jobs:
            corr = back[id(job)]
            best = _top(corr, every, widths, 1)  # pragma: no mutate, only m[0] is read
            job.back = [m[0] for m in best]
        close_checkpoint(runner.model)
        del runner
        _free()

    def _correlate(self, runner, tokens, jobs: list[Job], stage: str) -> dict[int, Correlations]:
        """Correlate every layer of ``runner`` with each job's incoming series.

        In the forward stage the series are the source poles, at the other model's side of
        each boundary. In the backward stage they are the matches, at the source's side.
        Jobs go in groups whose running totals fit :data:`CORRELATION_BYTES`, one pass each.

        Args:
            runner: Loaded model runner whose layers serve as correlation targets.
            tokens: Tokenized corpus documents for ``runner``.
            jobs: Jobs targeting ``runner`` in this stage.
            stage: Stage name (``"forward"`` or ``"backward"``).
        """
        every = list(range(runner.n_layers))
        side = 1 if stage == "forward" else 0
        columns = 2 * sum(runner.mlp_width(layer) for layer in every)
        corr: dict[int, Correlations] = {}
        # Group jobs by memory budget so float64 correlation totals stay within correlation_bytes.
        for group in _job_groups(jobs, columns, self.correlation_bytes, stage):
            group_corr = {id(j): Correlations(_width(j, stage)) for j in group}
            wanted = _union(tokens, [[r[side] for r in j.rows] for j in group])
            columns_ = dict.fromkeys(every)
            for docs, rows in _passes(runner, tokens, wanted, columns_, self.batch_tokens):
                for job in group:
                    x = self._incoming(job, docs, stage).to(runner.device)
                    sel = _select(docs, wanted, [job.rows[d][side] for d in docs])
                    group_corr[id(job)].add_sources(x)
                    for layer in every:
                        group_corr[id(job)].add_targets(
                            layer, x, pole_columns(_take(rows[layer], sel))
                        )
                self.tick(stage, group_corr[id(group[0])].n)
            corr.update(group_corr)
        return corr

    def _incoming(self, job: Job, docs: list[int], stage: str) -> torch.Tensor:
        """Return the incoming strength series for ``job`` across ``docs``.

        Args:
            job: Sister-search job being correlated.
            docs: Document indices included in the current pass.
            stage: Stage name (``"forward"`` or ``"backward"``).
        """
        if stage == "forward":
            return self._sources(job, docs, job.units)
        return _cat([job.match_series[d] for d in docs], len(job.match_units))

    def _sources(self, job: Job, docs: list[int], units: list[Unit]) -> torch.Tensor:
        """Return ``[n, len(units)]`` source series at ``job``'s boundaries in ``docs``.

        Args:
            job: Sister-search job whose source model and boundary rows are read.
            docs: Document indices included in the current pass.
            units: Source units to slice out of the stored source series.
        """
        model = self.models[job.source]
        cols = [model.units.index(u) for u in units]
        parts = [
            model.series[d][job.rows[d][0]][:, cols] for d in docs if model.series[d] is not None
        ]
        return torch.cat(parts) if parts else torch.zeros(0, len(cols))

    def result(self, job: Job) -> dict[Unit, Sisters]:
        """Assemble each of ``job.units`` with its matches, back partners, and reference.

        Args:
            job: Completed job holding matches, back partners, and covariance sums.
        """
        units, backs = job.match_units, job.back
        back_of = dict(zip(units, backs, strict=True))  # pragma: no mutate, same len
        reference = {}
        for layer, idx in job.by_layer.items():
            estimates = job.rotated[layer].estimates()
            reference.update(dict(zip(idx, estimates, strict=True)))  # pragma: no mutate, same len
        if job.check_corr is not None:  # the check: the real rotation against the estimate
            layer = job.check_layer
            real = job.check_corr.pearson(layer).amax(dim=1).tolist()
            job.check = (layer, real, [reference[i] for i in job.by_layer[layer]])
        return {
            unit: Sisters(
                job.matches[i],
                [back_of[(m.layer, m.neuron_idx, m.pole)] for m in job.matches[i]],
                reference[i],
                estimate=True,
            )
            for i, unit in enumerate(job.units)
        }


def _revision(runner) -> str | None:
    """Return the pinned model revision reported by ``runner``'s environment.

    Args:
        runner: Loaded model runner inspected by :func:`run_environment`.
    """
    from openinterpretability.harness.runtime.environment import run_environment

    return run_environment(runner).model_revision
