"""The feature table of papers/what-predicts-verification: one row per neuron-pole attempt (#3536).

Each row is one experiment with a verdict on a neuron pole. Its label is whether the verdict
is VERIFIED. Its features are known before the review. They are the unit, its earlier attempts, the
scan's evidence, the proposer's lookahead measure and the neuron's weights. Nothing comes
from the verdict, the probes, the review or the hypothesis, so the verdict can't leak in.

A record that an erratum sets aside is left out, and an erratum's edits are applied, as on
the site. A field that a record lacks, often an older one, is ``None``, not a dropped row.

Run:

    uv run python scripts/verify_features.py \\
        --out papers/what-predicts-verification/results-features.jsonl

The weight norms load each model once, on the CPU.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NEURON = "mlp_neuron_pole"


def _kurtosis(hist) -> float | None:
    """The excess kurtosis of a histogram's counts, at its bins' centres.

    Args:
        hist: A scan's ``activation_histogram``, or None.

    Returns:
        The kurtosis, or None without a histogram or with no spread.

    >>> from types import SimpleNamespace as N
    >>> round(_kurtosis(N(bin_edges=[0, 1, 2, 3], counts=[1, 8, 1])), 2)
    0.0
    """
    if hist is None or not sum(hist.counts):
        return None
    mids = [(a + b) / 2 for a, b in zip(hist.bin_edges, hist.bin_edges[1:], strict=False)]
    n = sum(hist.counts)
    mean = sum(m * c for m, c in zip(mids, hist.counts, strict=False)) / n
    var = sum(c * (m - mean) ** 2 for m, c in zip(mids, hist.counts, strict=False)) / n
    if var <= 0:
        return None
    fourth = sum(c * (m - mean) ** 4 for m, c in zip(mids, hist.counts, strict=False)) / n
    return fourth / var**2 - 3


def _diversity(examples) -> float | None:
    """The share of distinct peak tokens among the top examples.

    Args:
        examples: The scan's top examples.

    Returns:
        The share, or None without examples.

    >>> from types import SimpleNamespace as N
    >>> _diversity([N(tokens=["a", "b"], max_token_index=1), N(tokens=["b"], max_token_index=0)])
    0.5
    """
    peaks = [e.tokens[e.max_token_index] for e in examples if e.tokens]
    return len(set(peaks)) / len(peaks) if peaks else None


def evidence(sub) -> dict:
    """The scan's and the proposer's measures of one submission, known before review.

    Args:
        sub: A neuron pole's submission.

    Returns:
        The features, each None when the submission lacks it.
    """
    from openinterpretability.core.schemas import ReviewPolicy, scan_active_share

    # Each part is optional on older records, so a missing one gives None, not a dropped row.
    conf, lens, look = sub.confounds, sub.vocabulary_lens, sub.lookahead
    partners = sub.correlated_neurons or []
    return {
        "log_max_activation": math.log(sub.max_activation) if sub.max_activation else None,
        "active_share": scan_active_share(sub, ReviewPolicy()),
        "histogram_kurtosis": _kurtosis(sub.activation_histogram),
        "peak_diversity": _diversity(sub.top_examples),
        "token_r2": conf.token_r2 if conf else None,
        "position_r2": conf.position_r2 if conf else None,
        "frequency_correlation": conf.frequency_correlation if conf else None,
        "partners": len(partners),
        "top_partner_lift": max((p.coactivation_lift_lower for p in partners), default=None),
        "logit_kurtosis": lens.logit_kurtosis if lens else None,
        "jacobian_kurtosis": lens.jacobian_kurtosis if lens else None,
        "lens_overlap": lens.overlap if lens else None,
        "lens_direction_cosine": lens.direction_cosine if lens else None,
        "lookahead_kl": look.kl_divergence if look else None,
        "is_lookahead": float(look.is_lookahead) if look else None,
    }


def rows(records, errata) -> tuple[list[dict], dict]:
    """One row per attempt on a neuron pole, oldest first, and what was left out.

    Args:
        records: The registry's records.
        errata: Its errata.

    Returns:
        The rows, and the count of records left out, by reason.
    """
    from openinterpretability.core.errata import corrected

    kept, skipped = [], defaultdict(int)
    for raw in records:
        record, aside = corrected(raw, errata)
        ident = record.submission.identifier
        if aside:
            skipped["set aside by an erratum"] += 1
        elif ident.kind != NEURON:
            skipped[f"not a neuron pole ({ident.kind})"] += 1
        else:
            kept.append(record)
    kept.sort(key=lambda r: (r.verdict.timestamp, r.submission.identifier.slug))
    out, seen = [], defaultdict(list)  # slug -> earlier balanced accuracies and verdicts
    for record in kept:
        out.append(_row(record, seen[record.submission.identifier.slug]))
        metrics = record.verdict.metrics
        seen[record.submission.identifier.slug].append(
            (metrics.balanced_accuracy if metrics else None, record.verdict.status)
        )
    return out, dict(skipped)


def _row(record, earlier: list) -> dict:
    """One attempt's row.

    Args:
        record: The attempt's record, with its errata applied.
        earlier: ``(balanced accuracy, status)`` of the unit's earlier attempts.
    """
    from openinterpretability.core.errata import record_ref

    sub, ident = record.submission, record.submission.identifier
    layers = sub.model_num_layers
    scores = [ba for ba, _ in earlier if ba is not None]
    return {
        "slug": ident.slug,
        "id": record_ref(record),
        "timestamp": record.verdict.timestamp.isoformat(),
        "verified": record.verdict.status == "VERIFIED",
        "status": record.verdict.status,
        "model": ident.model_name,
        "layer": ident.layer,
        "neuron": ident.neuron_idx,
        "depth": ident.layer / (layers - 1) if layers and layers > 1 else None,
        "negative_pole": float(ident.pole == "negative"),
        "mlp_width": sub.model_mlp_width,
        "attempt": len(earlier) + 1,
        "best_earlier_ba": max(scores) if scores else None,
        "last_earlier_ba": earlier[-1][0] if earlier else None,  # verify_odds's stratum
        "earlier_verified": float(any(s == "VERIFIED" for _, s in earlier)),
        **evidence(sub),
    }


def weight_norms(runner, units) -> dict:
    """Each neuron's input and output weight norms, from its model.

    Args:
        runner: The model's ``NeuronHookRunner``.
        units: ``(layer, neuron)`` pairs.

    Returns:
        ``{(layer, neuron): (input norm, output norm)}``. The input norm covers every
        projection that writes the neuron's pre-activation (a gate and an up projection too).
    """
    import torch

    from openinterpretability.interference.fisher import neuron_weights

    out = {}
    by_layer = defaultdict(list)
    for layer, neuron in units:
        by_layer[layer].append(neuron)
    with torch.no_grad():
        for layer, neurons in by_layer.items():
            norms = {"input": 0.0, "output": 0.0}
            sums = {side: torch.zeros(runner.mlp_width(layer)) for side in norms}
            for side, weight, axis in neuron_weights(runner, layer):
                sums[side] += weight.detach().float().pow(2).sum(dim=1 - axis).cpu()
            for n in neurons:
                out[(layer, n)] = (float(sums["input"][n].sqrt()), float(sums["output"][n].sqrt()))
    return out


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(wiki_dir: Path, out: Path) -> None:
    """Write the feature table, one JSON row per neuron-pole attempt, with weight norms.

    Args:
        wiki_dir: The registry.
        out: The JSONL to write.
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.errata import load_errata

    table, skipped = rows(load_archive(wiki_dir), load_errata(wiki_dir))
    click.echo(f"{len(table)} attempts on neuron poles; left out: {skipped}")
    for model in sorted({r["model"] for r in table}):
        mine = [r for r in table if r["model"] == model]
        runner = _load_runner(model, "cpu", "float32")
        norms = weight_norms(runner, {(r["layer"], r["neuron"]) for r in mine})
        for r in mine:
            r["input_norm"], r["output_norm"] = norms[(r["layer"], r["neuron"])]
        del runner
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in table))
    click.echo(f"wrote {out}")


if __name__ == "__main__":
    main()
