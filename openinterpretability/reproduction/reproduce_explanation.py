"""Reproduce an explanation record before it merges (issue #4793).

``open-interpretability reproduce`` takes explanation records
(``wiki/explanations/<model>/<prompt id>/<UTC>.json``) next to experiment records. It runs
every measurement that the page shows again, with the model revision and dtype that the
record pins, and makes no LLM calls:

1. The means, from the record's corpus and token budget. The corpus is found by its
   SHA-256, or built again from its stored source (``corpus --same-as``).
2. The attribution of each top unit and group, and the explained and blocked shares. The
   explained and blocked units are the record's own sets, as the registry stood when it was
   written. A record that a change adds must also agree with the registry. That is the
   registry in the checkout, or the registry at the commit that the record pins
   (:mod:`openinterpretability.checking.explanation_registry`).
3. Prompt coverage: clean, ablated and kept, the raw value, the random baseline from its
   stored seed, the coverage by kind, and the minimal set.
4. The figures' data: the tokens, the logit, the net attribution, the edges, the reading,
   the ablation table and the random draws. The answer's log-probabilities too.

Numbers must agree within ``atol × scale + rtol × |recorded|``, as for experiments. The
scale of an attribution is the largest top unit's |attribution|. The scale of a share or a
coverage is 1. A reader takes some values as conclusions, so these must agree exactly:

- the answer token and the explained units;
- the top token of the ablation table;
- whether coverage overshoots, and whether the page cautions about coverage.

The minimal set is greedy, and a tie between two units can go either way on another
machine. So a different minimal set is a warning, not a mismatch.

A tie at a cut-off is the same (#8776). Only the first ``top`` units get edges, and only
the first ``edges`` are traced as targets. Only the first few have a reading. A unit can
leave the first ``top`` on another machine when its attribution is within tolerance of the
cut-off. Its edges and its reading are then warnings (:func:`near_ties`). Its attribution
is still compared.

Each random draw and the spread of the draws are warnings too (#13764). On another CPU, one
draw's ablated pass can give a different number, although the drawn units are the same. A
record from an Apple M1 CPU differed from x86 on one draw of four. No conclusion reads a
single draw. The mean of the draws (``random coverage``) and the number of draws must
agree.

The narration is LLM text and is not reproduced. Each decimal or percentage that it quotes
is looked for among the record's numbers (:func:`unquoted_numbers`). The narrator also
read numbers that the record doesn't keep, such as the plan's gains. So a number that
isn't there is a warning.
"""

from __future__ import annotations

from math import copysign
from pathlib import Path

from openinterpretability.checking.quoted_numbers import (  # noqa: F401  (re-exported)
    NUMBER,
    _found,
    _values,
    unquoted_numbers,
)
from openinterpretability.core.records.explanation_records import ExplanationRecord
from openinterpretability.reproduction.explanation_report import (  # noqa: F401  (re-exported)
    ExplanationReport,
    near_ties,
)

SHARE_SCALE = 1.0  # shares and coverages are fractions


def not_reproducible(record: ExplanationRecord) -> str | None:
    """Why ``record`` can't be reproduced by this harness, or ``None``.

    Args:
        record: Explanation record to inspect.

    Returns:
        The reason, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> not_reproducible(SimpleNamespace(inputs=None))
        'it was written before explanation records kept their inputs (#4793)'
    """
    from openinterpretability.explain import MEANS_VERSION, WINDOW

    inputs = record.inputs
    if inputs is None:
        return "it was written before explanation records kept their inputs (#4793)"
    if (inputs.means_window, inputs.means_version) != (WINDOW, MEANS_VERSION):
        return (f"its means were read in windows of {inputs.means_window} tokens, version "
                f"{inputs.means_version}; this harness reads {WINDOW}, "
                f"version {MEANS_VERSION}")  # fmt: skip
    return None


def means_corpus(record: ExplanationRecord, corpora: dict[str, list[str]]) -> list[str]:
    """Return the documents of the record's means corpus (``corpus_rebuild.corpus_texts``).

    Args:
        record: Explanation record specifying the means corpus hash and source.
        corpora: Mapping from corpus SHA-256 hex digest to its document list.

    Returns:
        The documents.

    Examples:
        >>> from types import SimpleNamespace
        >>> inputs = SimpleNamespace(means_corpus_sha256="ab12", means_corpus_source=None)
        >>> means_corpus(SimpleNamespace(inputs=inputs), {"ab12": ["One text."]})
        ['One text.']
    """
    from openinterpretability.corpora.corpus_rebuild import corpus_texts

    inputs = record.inputs
    return corpus_texts(inputs.means_corpus_sha256, inputs.means_corpus_source, corpora,
                        "means corpus")  # fmt: skip


def reproduce_explanation(record: ExplanationRecord, runner, texts: list[str], tolerance,
                          path: Path | None = None, groups=None) -> ExplanationReport:  # fmt: skip
    """Measure ``record`` again with ``runner`` and compare (module docstring).

    ``texts`` are the means corpus's documents. ``groups`` are the model's superpositions
    and circuits. By default, it uses the repository's
    (:mod:`openinterpretability.explain.explain_groups`).

    Args:
        record: Recorded explanation to verify.
        runner: Hook runner for the target model.
        texts: Documents of the means corpus.
        tolerance: Numeric tolerance for comparing values.
        path: Path to the record file, or ``None``.
        groups: Superposition and circuit groups, or ``None`` to load the defaults.

    Returns:
        The report of every comparison.
    """
    from openinterpretability.explain import explain, explain_groups, unit_means
    from openinterpretability.explain.explain_coverage import prompt_coverage
    from openinterpretability.reproduction.half_precision import reproduction_dtype

    inputs, model = record.inputs, record.model_name
    report = ExplanationReport(path, record, tolerance)
    if groups is None:
        groups = explain_groups.superpositions(model) + explain_groups.circuits(model)
    means = unit_means(runner, model, texts, inputs.means_tokens)
    # Older records lack attribution_dtype and ran Graph in their environment dtype (#9162).
    attr_dtype = reproduction_dtype(inputs.attribution_dtype or inputs.environment.dtype)
    result = explain(runner, model, record.prompt, means, {}, token=inputs.token_id,
                     position=record.position, top=inputs.top, edges=inputs.edges,
                     groups=groups, attribution_dtype=attr_dtype)  # fmt: skip
    order = _with_explained(report, result, inputs.explained)
    report.same("answer", record.answer, result.token)
    _shares(report, record, result, order, inputs.blocked)
    _units(report, record, result)
    draws = {"draws": inputs.random_draws, "seed": inputs.random_seed}
    coverage = prompt_coverage(runner, record.prompt, means, inputs.token_id, record.position,
                               order, **draws)  # fmt: skip
    _coverage(report, record, coverage)
    if record.figures is not None:
        _figures(report, record, runner, means, result, coverage, groups)
    if record.narration is not None:
        missing = unquoted_numbers(record)
        if missing:
            report.warnings.append(
                "the narration quotes numbers that the record doesn't hold: " + ", ".join(missing)
            )
    return report


def _with_explained(report: ExplanationReport, result, explained: list[str]) -> list:
    """``result.order``, with the record's explained set in place of the registry's.

    Args:
        report: Report collecting mismatches and warnings.
        result: Newly measured explanation result.
        explained: Labels of explained units from the record.
    """
    from openinterpretability.explain import PoleAttribution

    labels = {u: PoleAttribution(*u, 0.0, 0.0).label for u, *_ in result.order}
    order = [(u, a, s, labels[u] in set(explained)) for u, a, s, _ in result.order]
    found = [labels[u] for u, _, _, done in order if done]
    report.same("explained units", sorted(explained), sorted(found))
    result.verified = sum(a for _, a, _, done in order if done)
    result.order = order
    return order


def _shares(report, record, result, order, blocked: list[str]) -> None:
    """Compare explained and blocked attribution shares against the record.

    Args:
        report: Report collecting mismatches and warnings.
        record: Recorded explanation to verify.
        result: Newly measured explanation result.
        order: Attributed units ordered with the record's explained flags.
        blocked: Labels of blocked units from the record.
    """
    from openinterpretability.explain import PoleAttribution

    total = result.total or 1.0
    held = sum(a for u, a, _, _ in order if PoleAttribution(*u, 0.0, 0.0).label in set(blocked))
    report.number("explained share", record.explained_share, result.verified_share, SHARE_SCALE)
    report.number("blocked share", record.blocked_share, held / total, SHARE_SCALE)


def _scale(record) -> float:
    """The largest top unit's |attribution|: the scale of an attribution.

    Args:
        record: Recorded explanation holding unit attributions.
    """
    return max((abs(u.attribution) for u in record.units), default=1.0) or 1.0


def _units(report, record, result) -> None:
    """Each top unit's and group's attribution and share.

    Args:
        report: Report collecting mismatches and warnings.
        record: Recorded explanation holding unit and group values.
        result: Newly measured explanation result.
    """
    scale = _scale(record)
    found = {u.label: u for u in result.poles}
    total = result.total or 1.0
    attributions = {u: a for u, a, *_ in result.order}
    labels = {_label(u): u for u in attributions}
    groups = {g.name: g for g in result.groups}
    for unit in record.units:
        if unit.kind in ("pole", "head"):
            if unit.unit not in labels:
                report.same(f"{unit.unit}", "attributed", "no attribution")
                continue
            again = found.get(unit.unit)  # out of the top: the order keeps |attribution|
            value = (
                again.attribution
                if again
                else copysign(attributions[labels[unit.unit]], unit.attribution)
            )
            report.number(f"{unit.unit} attribution", unit.attribution, value, scale)
            report.number(f"{unit.unit} share", unit.share, abs(value) / total, SHARE_SCALE)
        elif unit.unit in groups:
            g = groups[unit.unit]
            report.number(f"{unit.unit} attribution", unit.attribution, g.attribution, scale)
        else:
            report.warnings.append(f"{unit.unit}: its definition is no longer in the repository")


def _label(unit) -> str:
    """Format a unit tuple as its ``PoleAttribution`` label string.

    Args:
        unit: Tuple identifying one neuron pole or attention head.
    """
    from openinterpretability.explain import PoleAttribution

    return PoleAttribution(*unit, 0.0, 0.0).label


def _coverage(report, record, coverage: dict) -> None:
    """Prompt coverage, its random baseline and its detail.

    Args:
        report: Report collecting mismatches and warnings.
        record: Recorded explanation holding coverage values.
        coverage: Newly measured prompt coverage dictionary.
    """
    report.number("prompt coverage", record.prompt_coverage, coverage["coverage"], SHARE_SCALE)
    report.number("raw coverage", record.raw_coverage, coverage["raw"], SHARE_SCALE)
    report.number("random coverage", record.random_coverage, coverage["random"], SHARE_SCALE)
    again = record.model_copy(update={"prompt_coverage": coverage["coverage"],
                                      "raw_coverage": coverage["raw"],
                                      "random_coverage": coverage["random"]})  # fmt: skip
    report.same("coverage overshoots", record.overshoot, again.overshoot)
    report.same("coverage caution", record.coverage_caution, again.coverage_caution)
    detail, found = record.coverage_detail, record.detail(coverage)
    if detail is None or found is None:
        report.same("coverage detail", detail is None, found is None)
        return
    for name in ("random_spread", "heads_only", "poles_only"):
        report.number(f"coverage {name}", getattr(detail, name), getattr(found, name),
                      SHARE_SCALE, warn=name == "random_spread")  # fmt: skip
    report.same("explained heads by layer", detail.heads_kept, found.heads_kept)
    report.same("minimal set", detail.minimal_units, found.minimal_units, warn=True)
    report.number("minimal set's coverage", detail.minimal_coverage, found.minimal_coverage,
                  SHARE_SCALE, warn=detail.minimal_units != found.minimal_units)  # fmt: skip


def _figures(report, record, runner, means, result, coverage, groups) -> None:
    """The figures' data, measured again (:mod:`openinterpretability.explain.explain_figure_data`).

    Args:
        report: Report collecting mismatches and warnings.
        record: Recorded explanation holding figure data.
        runner: Hook runner for the target model.
        means: Mean activations for each unit over the corpus.
        result: Newly measured explanation result.
        coverage: Newly measured prompt coverage dictionary.
        groups: Superposition and circuit groups for the model.
    """
    from types import SimpleNamespace

    from openinterpretability.explain.explain_figure_data import figure_data

    blocked = SimpleNamespace(blocked_units=[{"target": b} for b in record.inputs.blocked])
    want, got = record.figures, figure_data(runner, means, result, coverage, blocked, groups)
    scale = _scale(record)
    report.same("prompt tokens", want.tokens, got.tokens)
    report.number("answer logit", want.logit, got.logit, abs(want.logit))
    report.number("net attribution", want.net, got.net, scale)
    _edges_and_readings(report, record, want, got, result)
    if want.ablation and got.ablation:
        report.same("top token of the ablation table", want.ablation[0]["token"],
                    got.ablation[0]["token"])  # fmt: skip
    after = {row["token"]: row for row in got.ablation}
    for row in want.ablation:
        found = after.get(row["token"], {})
        for side in ("before", "after"):
            report.number(f"{row['token']!r} {side} ablation", row[side], found.get(side),
                          SHARE_SCALE)  # fmt: skip
    _logprobs(report, want, got)
    report.same("random draws", len(want.random_draws), len(got.random_draws))
    draws = zip(want.random_draws, got.random_draws, strict=False)  # pragma: no mutate, equivalent
    for i, (a, b) in enumerate(draws):
        report.number(f"random draw {i}", a, b, SHARE_SCALE, warn=True)  # (module docstring)


def _edges_and_readings(report, record, want, got, result) -> None:
    """The edges and the readings, with a near-tie at a cut-off as a warning (#8776).

    Args:
        report: Report collecting mismatches and warnings.
        record: Recorded explanation, for its ``top`` and ``edges``.
        want: The record's figure data.
        got: The figure data measured again.
        result: Newly measured explanation result.
    """
    from openinterpretability.explain.explain_figure_data import READ

    scale = _scale(record)
    ties = near_ties(report, want, result, record.inputs.top, scale)
    ties |= near_ties(report, want, result, record.inputs.edges, scale)
    edges = {(e["source"], e["target"]): e["weight"] for e in got.edges}
    for e in want.edges:
        weight = edges.get((e["source"], e["target"]), 0.0)
        tie = e["source"] in ties or e["target"] in ties
        report.number(f"edge {e['source']} → {e['target']}", e["weight"], weight, scale,
                      warn=tie)  # fmt: skip
    read_ties = near_ties(report, want, result, READ, scale)
    for label, values in want.reading.items():
        again = got.reading.get(label)
        if again is None or len(again) != len(values):
            report.same(f"{label} reading", len(values), None if again is None else len(again),
                        warn=label in read_ties)  # fmt: skip
            continue
        peak = max([*map(abs, values), 0.0]) or 1.0  # a reading of zeros has scale 1
        pairs = zip(values, again, strict=True)  # pragma: no mutate, equivalent: same lengths
        for i, (a, b) in enumerate(pairs):
            report.number(f"{label} reading at token {i}", a, b, peak)


def _logprobs(report, want, got) -> None:
    """The answer's log-probability, with and without the explained units (#15497).

    Args:
        report: Report collecting mismatches and warnings.
        want: The record's figure data.
        got: The figure data measured again.
    """
    for name in ("answer_logprob", "answer_logprob_ablated"):
        logprob = getattr(want, name)
        if logprob is not None:  # None in records before #15497
            report.number(name.replace("_", " "), logprob, getattr(got, name),
                          max(1.0, abs(logprob)))  # fmt: skip


def is_explanation(path: Path) -> bool:
    """True when ``path`` is an explanation record, under ``wiki/explanations/``.

    Args:
        path: File path to check.

    Returns:
        Whether it is one.

    Examples:
        >>> is_explanation(Path("explanations/m/prompt/20261201T000000Z.json"))
        True
        >>> is_explanation(Path("README.md"))
        False
    """
    from openinterpretability.core.records.explanation_records import EXPLANATIONS_WIKI

    return EXPLANATIONS_WIKI in Path(path).parts[-4:-3]


def check_path(reproducer, path: Path) -> tuple[str, list[str], list[str]]:
    """(status, mismatches, warnings) for the explanation record at ``path``.

    ``reproducer`` is ``cli_reproduce._Reproducer``: its allow-list, corpora, runners and
    the records new since the base ref. A record from before #4793 has no inputs, so it is
    skipped. A new one fails.

    Args:
        reproducer: Reproducer holding runners, corpora, and new-record paths.
        path: Path to the explanation JSON file.

    Returns:
        The three values.
    """
    from pydantic import ValidationError

    from openinterpretability.checking import explanation_registry
    from openinterpretability.reproduction.half_precision import reproduction_dtype

    try:
        text = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: utf-8
        record = ExplanationRecord.model_validate_json(text)
    except ValidationError:
        return "FAILED", ["invalid explanation record"], []
    why = not_reproducible(record)
    if why and path.resolve() in reproducer.new:
        return "FAILED", [f"a new explanation record must be reproducible: {why}"], []
    if why:
        return f"NOT REPRODUCIBLE: {why}", [], []
    noted: list[str] = []
    if path.resolve() in reproducer.new:  # its sets come from its author (#5173, #13678)
        wiki_dir = Path(path).resolve().parents[3]
        wrong, noted = explanation_registry.check(record, wiki_dir, reproducer.base_ref)
        if wrong:
            return "FAILED", wrong, []
    env = record.inputs.environment
    reason = reproducer.model_refusal(record.model_name, env.model_revision)
    if reason:
        return "FAILED", [reason], []
    try:
        texts = means_corpus(record, reproducer.scan_corpora)
    except ValueError as exc:
        return "FAILED", [f"its means corpus can't be had: {exc}"], []
    dtype = reproduction_dtype(env.dtype)
    runner = reproducer.load(record.model_name, env.model_revision, dtype, None)
    tolerance = reproducer.tolerance.for_dtype(env.dtype)
    report = reproduce_explanation(record, runner, texts, tolerance)  # report.path is not read
    status = "FAILED" if report.mismatches else "REPRODUCED"
    return status, report.mismatches, [*noted, *report.warnings]


def inputs_of(runner, ask, result, planned, corpus: tuple, mean_tokens: int):
    """What ``reproduce`` needs to measure an explanation again, as ``explain`` stores it.

    ``ask`` is ``cli_explain.Ask``, for ``top`` and ``edges``. ``corpus`` is the means
    corpus's ``(SHA-256, CorpusSource or None)``.

    Args:
        runner: Hook runner for the target model.
        ask: Explain request configuration holding ``top`` and ``edges``.
        result: Explanation result produced for the prompt.
        planned: Planned explanation holding blocked unit targets.
        corpus: Tuple of ``(SHA-256, CorpusSource or None)`` for the means corpus.
        mean_tokens: Token budget used to compute unit means.

    Returns:
        The :class:`~openinterpretability.core.records.explanation_records.ExplanationInputs`.
    """
    from openinterpretability.core.records.explanation_records import ExplanationInputs
    from openinterpretability.explain import MEANS_VERSION, WINDOW
    from openinterpretability.explain.explain_coverage import DRAWS, SEED
    from openinterpretability.harness.environment import run_environment

    explained = [_label(u) for u, _, _, done in result.order if done]
    return ExplanationInputs(
        environment=run_environment(runner), token_id=result.token_id,
        means_corpus_sha256=corpus[0], means_corpus_source=corpus[1], means_tokens=mean_tokens,
        means_window=WINDOW, means_version=MEANS_VERSION, top=ask.top, edges=ask.edges,
        explained=explained, blocked=[b["target"] for b in planned.blocked_units],
        random_seed=SEED, random_draws=DRAWS, attribution_dtype=result.attribution_dtype,
    )  # fmt: skip
