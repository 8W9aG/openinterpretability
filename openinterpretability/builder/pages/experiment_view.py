"""What an experiment's page shows: its record's charts, examples, wiring and judge windows.

``compiler`` renders each experiment page from :func:`_experiment_view` (#13791 moved it here
from ``compiler``, which re-exports it).
"""

from __future__ import annotations

from labinacan.sensitive import is_offensive

from openinterpretability.builder.figures import charts
from openinterpretability.builder.figures.heat import HeatToken, token_heat
from openinterpretability.builder.registry.circuits import wiring_view
from openinterpretability.builder.registry.tree import Experiment, neuron_href
from openinterpretability.checking.wiring_backfill import record_wiring
from openinterpretability.crossmodel import sisters as sister_lib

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

    Returns:
        The scores, the windows of each task and the outcome counts, or ``None``.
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
        rows: Backfilled wiring rows (see :mod:`openinterpretability.checking.wiring_backfill`), or
            None.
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
