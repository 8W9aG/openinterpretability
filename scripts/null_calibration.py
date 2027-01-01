"""Null calibration: how often the review verifies a claim that should fail.

The protocol's false-positive rate, measured on two kinds of target that should never be
VERIFIED (``docs/analyses/null-calibration.md``):

* ``shuffle``: each record's own probes and activations. The hypothesis's labels (hard
  negative or positive holdout) are permuted among its measured probes. So the
  "hypothesis" predicts nothing about the unit. No model is run; only the tokenizer, for
  the confound baselines.
* ``swap``: each VERIFIED neuron pole's hypothesis, counterfactuals and probe set, scored
  against a random other neuron of the same layer and pole. The other neuron is scanned
  as its own audit would scan it (same corpus, sample and windows). The review runs again
  on it under the current policy, without causal metrics or wiring (not gated).

Each verdict is also read *without the proposer's gates*: counterfactual reproduction and
lookahead consistency. A proposer measures both before submitting. So they catch
transcription errors, not wrong hypotheses (``docs/PROTOCOL.md`` §4).

    A=docs/analyses/null-calibration
    uv run python scripts/null_calibration.py shuffle --out $A-shuffle.jsonl
    uv run python scripts/null_calibration.py swap --out $A-swap.jsonl
    uv run python scripts/null_calibration.py report $A-shuffle.jsonl $A-swap.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))
from null_calibration_helpers import (  # noqa: E402, F401
    _NoPartners,
    gate_table,
    null_submission,
    scan_request,
    scan_texts,
    short,
    shuffle_table,
    swap_table,
    wilson,
)

from openinterpretability.agents.reviewer import (
    DEFAULT_POLICY,
    _probe_score,
    decide,
    lookahead_result,
    measure_counterfactuals,
    measure_probes,
    probes_from_verdict,
    review_metrics,
    scan_active_share,
    settle_first_token_floor,
)
from openinterpretability.core.schemas import AuditRecord

PROBE_KINDS = ("hard_negative", "positive_holdout")
PROPOSER_GATES = ("counterfactual_reproduction", "lookahead_consistent")
PROTOCOLS = ("0.7", "0.8")  # records with a corpus sample and a confound profile


def native_records(wiki_dir: Path):
    """(path, record) for every native neuron-pole record judged under ``PROTOCOLS``.

    Args:
        wiki_dir: Directory tree holding JSON audit records.
    """
    for path in sorted(wiki_dir.glob("**/*.json")):
        record = AuditRecord.model_validate_json(path.read_text())
        ident = record.submission.identifier
        if ident.kind == "mlp_neuron_pole" and record.verdict.policy.protocol_version in (
            PROTOCOLS
        ):
            yield path, record


def probe_verified(gates: dict[str, bool]) -> bool:
    """Every gate but the proposer's passes.

    Args:
        gates: Verdict gate outcomes keyed by gate name.
    """
    return all(ok for gate, ok in gates.items() if gate not in PROPOSER_GATES)


def outcome_row(path: Path, record: AuditRecord) -> dict:
    """The fields of ``record`` that every null row starts with.

    Args:
        path: Path to the audit record file.
        record: Validated audit record to summarize.
    """
    ident = record.submission.identifier
    return {
        "record": str(path),
        "model": ident.model_name,
        "layer": ident.layer,
        "neuron": ident.neuron_idx,
        "pole": ident.pole,
        "status": record.verdict.status,
        "selection": record.submission.provenance.selection,
    }


@click.group()
def cli() -> None:
    """Null calibration of the review (docs/analyses/null-calibration.md)."""


# --- shuffle ------------------------------------------------------------------------


@cli.command()
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
@click.option("--permutations", default=200, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def shuffle(wiki_dir, permutations, seed, out):
    """Permute each record's probe labels and re-decide from its stored activations.

    Args:
        wiki_dir: Directory tree holding JSON audit records.
        permutations: Number of random label permutations per record.
        seed: Random seed for reproducible permutations.
        out: Output JSONL file path for permutation results.
    """
    from transformers import AutoTokenizer

    tokenizers: dict[str, object] = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for path, record in native_records(wiki_dir):
            model = record.submission.identifier.model_name
            if model not in tokenizers:
                tokenizers[model] = AutoTokenizer.from_pretrained(model)
            row = shuffle_record(record, tokenizers[model], permutations, seed)
            if row is not None:
                fh.write(json.dumps(outcome_row(path, record) | row) + "\n")
    click.echo(f"Wrote {out}")


def shuffle_record(record: AuditRecord, tokenizer, permutations: int, seed: int):
    """Return counts of VERIFIED over label permutations, with all gates and without the proposer's.

    Also returns the unpermuted verdict, derived again the same way, as a check. ``None``
    if the record has no measured probes or no scale.

    Args:
        record: Validated audit record to test.
        tokenizer: Hugging Face tokenizer for confound baselines.
        permutations: Number of random label permutations to run.
        seed: Random seed for reproducible permutations.
    """
    sub = record.submission
    results = record.verdict.adversarial_test_results
    probes = [r for r in results if r.kind in PROBE_KINDS and r.measured]
    if not probes or not sub.max_activation:
        return None
    baselines = shuffle_baselines(sub, tokenizer, [r.prompt for r in probes], DEFAULT_POLICY)
    labels = [bool(r.expected_active) for r in probes]
    rng = random.Random(f"{seed}/{sub.identifier.slug}/{record.verdict.timestamp}")
    status, gates = relabel(record, probes, labels, baselines)
    counts = Counter()
    for _ in range(permutations):
        permuted, permuted_gates = relabel(
            record, probes, rng.sample(labels, len(labels)), baselines
        )
        counts["verified"] += permuted == "VERIFIED"
        counts["probe_verified"] += probe_verified(permuted_gates)
    original = {"rederived": status, "rederived_probe": probe_verified(gates)}
    return {"permutations": permutations, **counts, **original}


def relabel(record: AuditRecord, probes, labels, baselines):
    """Return the verdict and gates with ``labels`` as the probes' expected activity.

    They come from the activity that the record measured.

    Args:
        record: Validated audit record providing submission and verdict metadata.
        probes: Measured adversarial probe results to relabel.
        labels: Permuted expected-active booleans aligned with ``probes``.
        baselines: Confound baseline predictions keyed by baseline name, or None.
    """
    from openinterpretability.agents.reviewer import AdversarialProbe

    sub, policy = record.submission, DEFAULT_POLICY
    actual = [r.passed == bool(r.expected_active) for r in probes]
    relabelled = [
        r.model_copy(update={"expected_active": e, "passed": a == e})
        for r, e, a in zip(probes, labels, actual, strict=True)
    ]
    others = [r for r in record.verdict.adversarial_test_results if r not in probes]
    baseline = None
    if baselines is not None:
        as_probes = [
            AdversarialProbe(text=r.prompt, expected_active=e, rationale="")
            for r, e in zip(probes, labels, strict=True)
        ]
        scored = {n: _probe_score(as_probes, p, actual, policy) for n, p in baselines.items()}
        best = max(sorted(scored), key=lambda n: scored[n])
        baseline = (best, round(scored[best], 6))
    metrics = review_metrics(
        relabelled + others,
        policy,
        independent=record.verdict.reviewer_agent_model != sub.submitting_agent_model,
        baseline=baseline,
        active_share=scan_active_share(sub, policy),
        first_token_floor=sub.first_token_floor,
    )
    return decide(metrics, policy), metrics.gates


def shuffle_baselines(sub, tokenizer, texts, policy) -> dict[str, list[bool]] | None:
    """Return the confound baselines' predictions.

    ``None`` without a confound profile. The gate then fails, as in a review.

    Args:
        sub: Submission holding the confound profile and activation scale.
        tokenizer: Hugging Face tokenizer for confound baseline features.
        texts: Probe prompt texts to score.
        policy: Review policy providing the activation threshold.
    """
    from openinterpretability.harness.scanning.confounds import baseline_predictions

    if sub.confounds is None:
        return None
    threshold = policy.activation_threshold * sub.max_activation
    skip_first = bool(sub.first_token_floor)
    found = baseline_predictions(sub.confounds, tokenizer, texts, threshold, skip_first)
    return found | {"never active": [False] * len(texts)}


# --- swap ---------------------------------------------------------------------------


@cli.command()
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
@click.option(
    "--corpus",
    "corpora",
    multiple=True,
    default=["corpus.jsonl"],
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Corpus files records may have scanned (matched by SHA-256; the builtin sample "
    "is always available). Records whose corpus isn't given are skipped.",
)
@click.option("--model", "models", multiple=True, help="Only these models (default: all).")
@click.option("--seed", default=0, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def swap(wiki_dir, corpora, models, seed, device, out):
    """Score each VERIFIED pole's hypothesis against a random neuron of its layer.

    Args:
        wiki_dir: Directory tree holding JSON audit records.
        corpora: Corpus file paths matched by SHA-256 to scan records against.
        models: Model names to include, or empty for all models.
        seed: Random seed for selecting null neurons.
        device: Torch device name for loading models.
        out: Output JSONL file path for swapped review results.
    """
    import openinterpretability.harness.scanning.scan
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli_evidence import open_scan_cache
    from openinterpretability.evidence import read_corpus

    openinterpretability.harness.scanning.scan.PartnerSearch = _NoPartners
    by_sha = {read_corpus(None)[2]: None} | {read_corpus(p)[2]: p for p in corpora}
    targets, skipped = verified_units(wiki_dir, models), Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["record"] for line in out.open()} if out.exists() else set()
    cache, runners, samples = open_scan_cache(True), {}, {}
    with out.open("a") as fh:
        for path, record in targets:
            prov = record.submission.provenance
            if prov.corpus_sha256 not in by_sha:
                skipped[prov.corpus] += 1
                continue
            if str(path) in done:
                continue
            model = record.submission.identifier.model_name
            if model not in runners:
                runners[model] = _load_runner(model, device, "float32", prov.model_revision)
            corpus = by_sha[prov.corpus_sha256]
            row = swap_record(record, runners[model], corpus, seed, cache, samples)
            fh.write(json.dumps(outcome_row(path, record) | row) + "\n")
            fh.flush()
            click.echo(f"{record.submission.identifier} -> N{row['null_neuron']}: {row['outcome']}")
    for corpus, n in skipped.items():
        click.echo(f"skipped {n} record(s) scanned on {corpus}: corpus not given", err=True)


def verified_units(wiki_dir: Path, models):
    """The newest VERIFIED record of each neuron pole, as (path, record).

    Args:
        wiki_dir: Directory tree holding JSON audit records.
        models: Model names to include, or empty for all models.
    """
    newest: dict[str, tuple[Path, AuditRecord]] = {}
    for path, record in native_records(wiki_dir):
        ident = record.submission.identifier
        if record.verdict.status != "VERIFIED" or (models and ident.model_name not in models):
            continue
        seen = newest.get(ident.slug)
        if seen is None or seen[1].verdict.timestamp < record.verdict.timestamp:
            newest[ident.slug] = (path, record)
    return [newest[slug] for slug in sorted(newest)]


def swap_record(record: AuditRecord, runner, corpus, seed: int, cache, samples) -> dict:
    """Scan a random other neuron of the record's layer and pole, and review against it.

    The review uses the record's submission and probes.

    Args:
        record: Validated VERIFIED audit record to test against a random neuron.
        runner: Model runner for scanning and evaluating probes.
        corpus: Path to the corpus file matching the record, or None for the builtin sample.
        seed: Random seed for selecting the null neuron.
        cache: Scan cache handle for reusing scan results.
        samples: Cache mapping corpus sample keys to loaded texts.
    """
    from openinterpretability.evidence import Unauditable, check_default_on, run_scan

    sub = record.submission
    ident = sub.identifier
    rng = random.Random(f"{seed}/{ident.slug}")
    neuron = rng.choice([n for n in range(runner.mlp_width(ident.layer)) if n != ident.neuron_idx])
    null = ident.model_copy(update={"neuron_idx": neuron})
    request = scan_request(sub, null, corpus)
    texts = scan_texts(runner, request, samples)
    scan = run_scan(runner, request, null, None, texts, cache)
    row: dict = {"null_neuron": neuron}
    if not scan.examples or scan.examples[0].max_activation <= 0:
        return row | {"outcome": "dead"}
    try:
        check_default_on(null, scan.values, scan.examples[0].max_activation)
    except Unauditable:
        return row | {"outcome": "default_on"}
    return row | review_null(record, runner, null_submission(sub, null, scan))


def review_null(record: AuditRecord, runner, sub) -> dict:
    """The record's probes, reviewed against the null neuron's submission ``sub``.

    Args:
        record: Original audit record supplying probes and reviewer model.
        runner: Model runner for measuring probes and counterfactuals.
        sub: Null neuron submission built from the swapped scan.
    """
    probes = probes_from_verdict(record.verdict)
    return review_probes(sub, runner, probes, record.verdict.reviewer_agent_model)


def review_probes(sub, runner, probes, reviewer_model: str) -> dict:
    """``evaluate_submission`` without causal metrics or wiring, which aren't gated.

    Args:
        sub: Submission to evaluate.
        runner: Model runner for measuring probes and counterfactuals.
        probes: Adversarial probes from the original verdict.
        reviewer_model: Model name of the reviewer for independence checks.
    """
    from openinterpretability.agents.reviewer import confound_baseline

    policy = DEFAULT_POLICY
    sub, unit, scale = settle_first_token_floor(sub, runner, policy)
    threshold = policy.activation_threshold * scale
    results, measured, actual = measure_probes(runner, unit, probes, scale, threshold)
    results += measure_counterfactuals(runner, unit, sub, scale, policy)
    results.append(lookahead_result(runner, unit, sub))
    metrics = review_metrics(
        results,
        policy,
        independent=reviewer_model != sub.submitting_agent_model,
        baseline=confound_baseline(sub, runner, measured, actual, threshold, policy),
        active_share=scan_active_share(sub, policy),
        first_token_floor=sub.first_token_floor,
    )
    return {
        "outcome": decide(metrics, policy),
        "probe_verified": probe_verified(metrics.gates),
        "gates": metrics.gates,
        "specificity": metrics.specificity,
        "sensitivity": metrics.sensitivity,
        "balanced_accuracy": metrics.balanced_accuracy,
        "active_probes": sum(actual),
        "measured_probes": len(actual),
    }


# --- report -------------------------------------------------------------------------


@cli.command()
@click.argument("shuffle_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("swap_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def report(shuffle_file, swap_file):
    """Print the Markdown tables of docs/analyses/null-calibration.md.

    Args:
        shuffle_file: Path to the JSONL output from ``shuffle``.
        swap_file: Path to the JSONL output from ``swap``.
    """
    shuffled = [json.loads(line) for line in shuffle_file.open()]
    swapped = [json.loads(line) for line in swap_file.open()]
    click.echo(shuffle_table(shuffled))
    click.echo(swap_table(swapped))
    click.echo(gate_table(swapped))


if __name__ == "__main__":
    cli()
