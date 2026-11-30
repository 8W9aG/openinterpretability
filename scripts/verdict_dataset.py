"""One row per experiment record, with what was known before its agents ran (#3960).

The row's label is the record's verdict. Its features are what an experiment knows after
the unit's scan, before the proposer and the reviewer work. The agents are the main cost,
so a predictor at that point can save most of the spend. The features are these:

- **The unit:** its model, layer, depth in the model, kind and pole.
- **The scan:** the activation's shape, the confound baselines, the vocabulary lens, the
  lookahead, the input attribution, the WordNet check and the manifold. The harness writes
  these before any agent reads the evidence.
- **The history:** the attempt's number on its unit, and the earlier attempts' verdicts,
  scores and failed gates. A unit's attempts are its records, in the order of their verdicts.
- **The agents:** the proposer's and the reviewer's models, and the protocol version.
- **Texts, for embeddings:** the activating tokens, the tokens that the output weights
  promote, and the earlier attempt's hypothesis and notes. The row never holds its own
  hypothesis, probes, scores or notes, so the label can't leak into the features.

    uv run python scripts/verdict_dataset.py --wiki wiki --out verdicts.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import click

GATES = (
    "specificity",
    "sensitivity",
    "counterfactual_reproduction",
    "lookahead_consistent",
    "independent_review",
    "beats_confound_baseline",
    "not_default_on",
    "enough_hard_negatives",
    "enough_holdouts",
)


def number(value) -> float | None:
    """``value`` as a float, or None when it is missing or not a finite number.

    Args:
        value: A record's field.

    Returns:
        The number, or None.

    >>> number(2), number("x"), number(float("nan")), number(None)
    (2.0, None, None, None)
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def histogram_shape(histogram: dict | None) -> dict:
    """The activation histogram's mean bin, spread and the share of its top half.

    Args:
        histogram: The record's ``activation_histogram``: ``bin_edges`` and ``counts``.

    Returns:
        ``hist_mean``, ``hist_std`` and ``hist_top_half``, each None with no histogram.

    >>> histogram_shape({"bin_edges": [0, 1, 2, 3], "counts": [1, 0, 1]})
    {'hist_mean': 1.5, 'hist_std': 1.0, 'hist_top_half': 0.5}
    """
    empty = {"hist_mean": None, "hist_std": None, "hist_top_half": None}
    if not histogram or not histogram.get("counts"):
        return empty
    edges, counts = histogram["bin_edges"], histogram["counts"]
    total = sum(counts)
    if not total:
        return empty
    mids = [(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)]
    mean = sum(m * c for m, c in zip(mids, counts, strict=False)) / total
    var = sum(c * (m - mean) ** 2 for m, c in zip(mids, counts, strict=False)) / total
    top = sum(counts[len(counts) // 2 :]) / total
    return {"hist_mean": mean, "hist_std": math.sqrt(var), "hist_top_half": top}


def unit_kind(identifier: dict) -> str:
    """The unit's kind and pole, as one word: ``pole+``, ``pole-``, ``head`` or the kind.

    Args:
        identifier: The record's ``submission.identifier``.

    Returns:
        The kind.

    >>> unit_kind({"kind": "mlp_neuron_pole", "pole": "negative"})
    'pole-'
    >>> unit_kind({"kind": "attention_head"})
    'head'
    """
    kind = identifier.get("kind", "")
    if kind == "mlp_neuron_pole":
        return "pole+" if identifier.get("pole") == "positive" else "pole-"
    return "head" if kind == "attention_head" else kind


def scan_features(sub: dict) -> dict:
    """The record's scan-side numbers, which the harness wrote before any agent ran.

    Args:
        sub: The record's ``submission``.

    Returns:
        One number, or None, for each feature.
    """
    confounds = sub.get("confounds") or {}
    # Only fields that the harness writes before an agent reads the evidence.
    lens = sub.get("vocabulary_lens") or {}
    look = sub.get("lookahead") or {}
    attribution = sub.get("input_attribution") or {}
    wordnet = sub.get("wordnet_specificity") or {}
    manifold = sub.get("manifold") or {}
    labels = confounds.get("labels") or {}
    label_r2 = [number(v.get("r2")) for v in labels.values() if isinstance(v, dict)]
    label_r2 = [r for r in label_r2 if r is not None]
    out = {
        "max_activation": number(sub.get("max_activation")),
        "log_max_activation": (
            math.log10(sub["max_activation"])
            if (number(sub.get("max_activation")) or 0) > 0
            else None
        ),
        "first_token_floor": float(bool(sub.get("first_token_floor"))),
        "token_r2": number(confounds.get("token_r2")),
        "position_r2": number(confounds.get("position_r2")),
        "frequency_correlation": number(confounds.get("frequency_correlation")),
        "label_r2_max": max(label_r2) if label_r2 else None,
        "lookahead_kl": number(look.get("kl_divergence")),
        "is_lookahead": float(bool(look.get("is_lookahead"))),
        "logit_kurtosis": number(lens.get("logit_kurtosis")),
        "jacobian_kurtosis": number(lens.get("jacobian_kurtosis")),
        "lens_overlap": number(lens.get("overlap")),
        "lens_cosine": number(lens.get("direction_cosine")),
        "attribution_distance": number(attribution.get("mean_distance")),
        "attribution_agreement": number(attribution.get("ablation_agreement")),
        "wordnet_auroc": number(wordnet.get("auroc")),
        "wordnet_category_active": number(wordnet.get("category_active")),
        "manifold_participation": number(manifold.get("participation_ratio")),
        "correlated_neurons": float(len(sub.get("correlated_neurons") or [])),
        "has_sister": float(sub.get("sister_of") is not None),
    }
    return out | histogram_shape(sub.get("activation_histogram"))


def texts(sub: dict) -> dict:
    """The scan's texts that an embedding can read: activating and promoted tokens.

    Args:
        sub: The record's ``submission``.

    Returns:
        ``activating_text`` and ``promoted_text``, each the tokens joined by spaces.
    """
    lens = sub.get("vocabulary_lens") or {}
    tokens = [str(t) for t in (sub.get("activating_tokens") or [])][:20]
    return {
        "activating_text": " ".join(tokens),
        "promoted_text": " ".join(str(t) for t in (lens.get("logit_promoted") or [])),
    }


def read_records(wiki: Path) -> dict[str, list[dict]]:
    """Every experiment record with a verdict, by unit folder, in the order of their verdicts.

    Args:
        wiki: The registry.

    Returns:
        The records of each unit.
    """
    units: dict[str, list[dict]] = defaultdict(list)
    for path in sorted((wiki / "experiments").rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        verdict = record.get("verdict") or {}
        if verdict.get("status") and record.get("submission"):
            record["_path"] = str(path)
            units[str(path.parent.relative_to(wiki / "experiments"))].append(record)
    for records in units.values():
        records.sort(key=lambda r: (r["verdict"].get("timestamp") or "", r["_path"]))
    return units


def rows_of(  # long-function: one row of fields, one line each
    unit: str, records: list[dict]
) -> list[dict]:
    """One row for each of a unit's records, with the history before it.

    Args:
        unit: The unit's folder, under ``wiki/experiments``.
        records: Its records, in the order of their verdicts.

    Returns:
        The rows.
    """
    out, verified_before = [], False
    # Each row sees only the attempts before it, as a run would.
    for k, record in enumerate(records):
        sub, verdict = record["submission"], record["verdict"]
        ident = sub.get("identifier") or {}
        layers = number(sub.get("model_num_layers")) or None
        prior = records[k - 1] if k else None
        pv = (prior or {}).get("verdict") or {}
        pm = pv.get("metrics") or {}
        gates = pm.get("gates") or {}
        row = {
            "unit": unit,
            "model": ident.get("model_name", unit.split("/")[0]),
            "path": record["_path"],
            "timestamp": verdict.get("timestamp"),
            "status": verdict["status"],
            "verified": int(verdict["status"] == "VERIFIED"),
            "kind": unit_kind(ident),
            "layer": number(ident.get("layer")),
            "depth": (ident.get("layer", 0) / layers) if layers else None,
            "width": number(sub.get("model_mlp_width")),
            "protocol": (verdict.get("policy") or {}).get("protocol_version") or "unknown",
            "proposer": sub.get("submitting_agent_model") or "unknown",
            "reviewer": verdict.get("reviewer_agent_model") or "unknown",
            "selection": (sub.get("provenance") or {}).get("selection") or "unknown",
            "attempt": k + 1,
            "after_verified": int(verified_before),
            "prev_status": pv.get("status") or "none",
            "prev_balanced_accuracy": number(pm.get("balanced_accuracy")),
            "prev_specificity": number(pm.get("specificity")),
            "prev_sensitivity": number(pm.get("sensitivity")),
            "prev_failed_gates": float(sum(1 for g in GATES if gates.get(g) is False)),
            "prev_same_proposer": float(
                prior is not None
                and (
                    prior["submission"].get("submitting_agent_model")
                    == sub.get("submitting_agent_model")
                )
            ),
            "prev_hypothesis": (prior or {})
            .get("submission", {})
            .get("natural_language_explanation")
            or "",
            "prev_notes": pv.get("notes") or "",
            "n_prev_verified": float(
                sum(r["verdict"]["status"] == "VERIFIED" for r in records[:k])
            ),
            "n_prev_rejected": float(
                sum(r["verdict"]["status"] == "REJECTED" for r in records[:k])
            ),
        }
        for gate in GATES:
            row[f"prev_gate_{gate}"] = {True: 1.0, False: 0.0}.get(gates.get(gate))
        out.append(row | scan_features(sub) | texts(sub))
        verified_before = verified_before or verdict["status"] == "VERIFIED"
    return out


@click.command()
@click.option(
    "--wiki",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("wiki"),
    show_default=True,
)
@click.option("--out", type=click.Path(path_type=Path), required=True, help="The JSONL rows.")
def main(wiki: Path, out: Path) -> None:
    """Write one row per experiment record of WIKI to OUT.

    \f
    Args:
        wiki: The registry.
        out: The output file.
    """
    rows = [row for unit, records in read_records(wiki).items() for row in rows_of(unit, records)]
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    verified = sum(r["verified"] for r in rows)
    click.echo(
        f"{len(rows)} rows, {verified} VERIFIED, {len({r['unit'] for r in rows})} units -> {out}"
    )


if __name__ == "__main__":
    sys.exit(main())
