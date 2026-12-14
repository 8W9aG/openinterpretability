"""Null-scan and Markdown table helpers for ``scripts/null_calibration.py``."""

from __future__ import annotations

from collections import Counter, defaultdict


class _NoPartners:
    """A stand-in for the scan's partner search.

    The search feeds only joint ablation, which is not gated and is skipped here. It costs
    most of a replayed scan.

    Args:
        width: MLP width of the scanned layer (unused stub parameter).
    """

    def __init__(self, width: int) -> None:
        pass

    def update(self, target, layer_acts, ids=None) -> None:
        """Ignore batch activations because partner search is disabled.

        Args:
            target: Target neuron activations for the batch.
            layer_acts: Full-layer MLP activations for the batch.
            ids: Optional token or example identifiers.
        """
        pass

    def partners(self, exclude, active_threshold, *, k=10, decode=None):  # noqa: ARG002  (a stub)
        """Return an empty list because partner search is disabled.

        Args:
            exclude: Neuron indices to exclude from partner selection.
            active_threshold: Activation threshold for partner co-activation.
            k: Maximum number of partner neurons to return.
            decode: Optional decoder function for partner summaries.
        """
        return []


def scan_request(sub, null, corpus):
    """The scan that the null neuron's own audit would make.

    Args:
        sub: Original submission providing provenance and scan settings.
        null: Identifier for the randomly chosen null neuron.
        corpus: Path to the corpus file, or None for the builtin sample.

    Returns:
        Configured ``ScanRequest`` for the null neuron.
    """
    from openinterpretability.evidence import ScanRequest

    prov = sub.provenance
    sample = prov.corpus_sample
    return ScanRequest(
        model_name=null.model_name,
        layer=null.layer,
        neuron=null.neuron_idx,
        pole=null.pole,
        corpus=corpus,
        top_k=max(len(sub.top_examples), 1),
        dtype=prov.dtype,
        window_tokens=prov.snippet_tokens,
        stride=prov.snippet_stride,
        max_tokens=sample.max_tokens if sample else 0,
        sample_seed=sample.seed if sample else 0,
    )


def scan_texts(runner, request, samples):
    """The corpus sample ``request`` reads, drawn once per corpus, sample and windows.

    Args:
        runner: Model runner to tokenize corpus texts.
        request: Scan request specifying corpus, sample seed, and window size.
        samples: Cache mapping corpus sample keys to loaded texts.

    Returns:
        Cached list of corpus text windows for ``request``.
    """
    from openinterpretability.evidence import load_texts

    key = (request.corpus, request.max_tokens, request.sample_seed, request.window_tokens)
    key += (request.stride,)
    if key not in samples:
        samples[key] = load_texts(runner, request)
    return samples[key]


def null_submission(sub, null, scan):
    """The submission with everything its scan measured replaced by the null neuron's.

    Args:
        sub: Original submission providing hypothesis and counterfactuals.
        null: Identifier for the randomly chosen null neuron.
        scan: Scan output measured on the null neuron.

    Returns:
        Copy of ``sub`` updated with ``null`` and its scan statistics.
    """
    from openinterpretability.harness.hooks import activation_histogram

    return sub.model_copy(
        update={
            "identifier": null,
            "max_activation": scan.examples[0].max_activation,
            "top_examples": scan.examples,
            "activation_histogram": activation_histogram(scan.values),
            "first_token_floor": scan.first_token_floor,
            "confounds": scan.confounds,
            "correlated_neurons": scan.correlated,
        }
    )


def wilson(k: int, n: int, z: float = 1.96) -> str:
    """``k/n`` as a percentage with its 95% Wilson interval.

    Args:
        k: Number of positive outcomes.
        n: Total number of trials.
        z: Normal quantile for the confidence interval.

    Returns:
        Formatted percentage and 95% Wilson interval string, or ``"—"`` when ``n`` is 0.
    """
    if not n:
        return "—"
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * (p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5 / (1 + z2 / n)
    return f"{100 * p:.1f}% [{100 * max(centre - half, 0):.1f}, {100 * (centre + half):.1f}]"


def short(model: str) -> str:
    """A short model name for tables.

    Args:
        model: Full model repository identifier.

    Returns:
        Display name for ``model``.
    """
    return {"openai-community/gpt2": "GPT-2", "Qwen/Qwen2.5-0.5B": "Qwen"}.get(model, model)


def shuffle_table(rows) -> str:
    """Return a table per model and original verdict.

    It gives the records, the mean per-record VERIFIED rate over permutations, and the
    share of records that any permutation verified.

    Args:
        rows: Output rows loaded from the ``shuffle`` JSONL file.

    Returns:
        Markdown table summarizing permutation false-positive rates.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(short(r["model"]), r["status"])].append(r)
        groups[(short(r["model"]), "all")].append(r)
    lines = [
        "| Model | Original verdict | Records | VERIFIED | Without proposer's gates "
        "| Records ever VERIFIED | Re-derived = recorded |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (model, status), group in sorted(groups.items()):
        rate = sum(r.get("verified", 0) / r["permutations"] for r in group) / len(group)
        probe = sum(r.get("probe_verified", 0) / r["permutations"] for r in group) / len(group)
        ever = sum(r.get("verified", 0) > 0 for r in group)
        same = sum(r["rederived"] == r["status"] for r in group)
        lines.append(
            f"| {model} | {status} | {len(group)} | {100 * rate:.2f}% | {100 * probe:.2f}% "
            f"| {ever} | {same}/{len(group)} |"
        )
    return "\n".join(lines) + "\n"


def swap_table(rows) -> str:
    """Per model and pole: outcomes of the swapped reviews and the false-positive rates.

    Args:
        rows: Output rows loaded from the ``swap`` JSONL file.

    Returns:
        Markdown table summarizing swapped-review outcomes and intervals.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(short(r["model"]), r["pole"])].append(r)
        groups[(short(r["model"]), "both")].append(r)
    lines = [
        "| Model | Pole | Hypotheses | Dead | Default-on | REJECTED | NEEDS_REVISION | VERIFIED "
        "| False positives | Without proposer's gates |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (model, pole), group in sorted(groups.items()):
        out = Counter(r["outcome"] for r in group)
        probe = sum(bool(r.get("probe_verified")) for r in group)
        lines.append(
            f"| {model} | {pole} | {len(group)} | {out['dead']} | {out['default_on']} "
            f"| {out['REJECTED']} | {out['NEEDS_REVISION']} | {out['VERIFIED']} "
            f"| {wilson(out['VERIFIED'], len(group))} | {wilson(probe, len(group))} |"
        )
    return "\n".join(lines) + "\n"


def gate_table(rows) -> str:
    """How often each gate failed on the swapped reviews that reached the review.

    Args:
        rows: Output rows loaded from the ``swap`` JSONL file.

    Returns:
        Markdown table of per-gate failure counts.
    """
    reviewed = [r for r in rows if "gates" in r]
    failed = Counter(g for r in reviewed for g, ok in r["gates"].items() if not ok)
    lines = ["| Gate | Failed |", "| --- | --- |"]
    for gate in reviewed[0]["gates"] if reviewed else ():
        lines.append(f"| `{gate}` | {failed[gate]}/{len(reviewed)} |")
    return "\n".join(lines) + "\n"
