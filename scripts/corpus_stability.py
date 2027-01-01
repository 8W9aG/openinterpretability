"""Whether another scan corpus changes a verdict (#3187, docs/analyses/corpus-stability.md).

The corpus enters a verdict through the scan's maximum activation, which is the scale. A
probe is active at ``activation_threshold`` times it, and counterfactual Δs are divided by
it. The confound baselines use the same threshold. The scan also gives the active share
that the default-on gate reads. Each probe's raw activation is stored. So the same
hypothesis and probes can be judged again with another corpus's scan, with no LLM and no
new probe measurement.

``select`` writes a stratified sample of records. ``rescan`` scans each one's pole on
the other corpus, with the record's token budget and windows. ``judge`` judges each record
again with the new scan, and writes the rows. As a control, ``judge`` also judges each
record with its own scan, which must give the stored verdict.

With ``--sample-seed``, ``rescan`` and ``judge`` use that seed for the token-budget sample
of the corpus, and keep one scan file per seed. With the record's own corpus, this gives
the scale's variation within one corpus (#3682, docs/analyses/scale-seed-stability.md).
``pooled`` then judges each record with the maximum over its stored scan and those seed
rescans. That is a scan of the same corpus four times as large (#3682,
docs/analyses/pooled-scale.md).

A code corpus is less like pile-10k. With it as ``--corpus``, ``rescan`` and ``judge`` measure
its corpus effect (#3682, docs/analyses/code-corpus-stability.md).

    uv run python scripts/corpus_stability.py select --out sample.json
    uv run python scripts/corpus_stability.py rescan --sample sample.json \\
        --corpus fineweb.jsonl --scans scans/
    uv run python scripts/corpus_stability.py judge --sample sample.json --scans scans/ \\
        --corpus fineweb.jsonl --out docs/analyses/corpus-stability.jsonl
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import click

DEFAULT_CORPUS = "ded48cfc4898c00bd663c4e26dd02baddc48f54f53469988097030686dd2a2ad"  # pile-10k
MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
PER_CELL = 10  # records per model and per VERIFIED-or-not


@click.group()
def cli() -> None:
    """Judge records again with a scan on another corpus."""


def _first_readings(wiki: Path) -> list[Path]:
    """First experiments of random native neuron poles, protocol 0.8, on the default corpus.

    Args:
        wiki: Root directory of the wiki containing experiment records.
    """
    from openinterpretability.core.schemas import AuditRecord

    first: dict[str, tuple[str, Path]] = {}
    for path in sorted((wiki / "experiments").rglob("*.json")):
        record = AuditRecord.model_validate_json(path.read_bytes())
        sub, verdict = record.submission, record.verdict
        prov = sub.provenance
        if (
            verdict is None
            or verdict.policy is None
            or verdict.metrics is None
            or sub.identifier.kind != "mlp_neuron_pole"
            or sub.identifier.model_name not in MODELS
            or sub.sister_of is not None
            or prov is None
            or prov.selection != "random"
            or prov.corpus_sha256 != DEFAULT_CORPUS
            or verdict.policy.protocol_version != "0.8"
        ):
            continue
        slug, stamp = sub.identifier.slug, verdict.timestamp.isoformat()
        if slug not in first or stamp < first[slug][0]:
            first[slug] = (stamp, path)
    return [path for _, path in first.values()]


@cli.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default="wiki")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--seed", default=0, show_default=True)
def select(wiki_dir: Path, out: Path, seed: int) -> None:
    """Write the sample: PER_CELL records per model, VERIFIED and not, at random.

    Args:
        wiki_dir: Root directory of the wiki containing experiment records.
        out: Output JSON path for the sampled record paths.
        seed: Random seed for stratified sampling.
    """
    from openinterpretability.core.schemas import AuditRecord

    cells: dict[tuple[str, bool], list[str]] = {}
    for path in _first_readings(wiki_dir):
        record = AuditRecord.model_validate_json(path.read_bytes())
        key = (record.submission.identifier.model_name, record.verdict.status == "VERIFIED")
        cells.setdefault(key, []).append(str(path))
    rng = random.Random(seed)
    sample = [p for key in sorted(cells) for p in rng.sample(sorted(cells[key]), PER_CELL)]
    out.write_text(json.dumps(sample, indent=1) + "\n")
    click.echo(
        f"{len(sample)} records from cells {[(k, len(v)) for k, v in sorted(cells.items())]}"
    )


def _scan_path(scans: Path, record_path: str, sample_seed: int | None = None) -> Path:
    """Return the scan evidence path for ``record_path`` under ``scans``.

    Args:
        scans: Directory storing rescanned evidence files.
        record_path: Path string of the audit record.
        sample_seed: The scan's sample seed. ``None`` gives the name without a seed, which
            the scans of the corpus comparison use.

    Example:
        >>> str(_scan_path(Path("s"), "wiki/a.json", 2))
        's/wiki--a.json.seed2.ev.json'
    """
    seed = "" if sample_seed is None else f".seed{sample_seed}"
    return scans / (record_path.replace("/", "--") + seed + ".ev.json")


SAMPLE_SEED = click.option(
    "--sample-seed",
    type=int,
    default=None,
    help="Seed of the corpus sample, passed to `audit --sample-seed`. Default: audit's own.",
)


@cli.command()
@click.option("--sample", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--scans", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@SAMPLE_SEED
def rescan(sample: Path, corpus: Path, scans: Path, device: str, sample_seed: int | None) -> None:
    """Scan each record's pole on ``corpus``, as the record's scan was set up.

    Args:
        sample: JSON file listing sampled record paths.
        corpus: Alternative corpus JSONL path to scan against.
        scans: Directory where rescanned evidence files go.
        device: Compute device name for the audit command.
        sample_seed: Seed of the token-budget sample, or ``None`` for audit's default.
    """
    from openinterpretability.core.schemas import AuditRecord

    scans.mkdir(parents=True, exist_ok=True)
    for record_path in json.loads(sample.read_text()):
        out = _scan_path(scans, record_path, sample_seed)
        if out.exists():
            continue
        record = AuditRecord.model_validate_json(Path(record_path).read_bytes())
        args = audit_args(record, corpus, device, sample_seed)
        done = subprocess.run(
            [*cli_command(args), "--evidence-out", str(out)], capture_output=True, text=True
        )
        status = "ok" if done.returncode == 0 else f"failed: {done.stderr[-400:]}"
        click.echo(f"{record.submission.identifier.slug}: {status}", err=True)


def cli_command(args: list[str]) -> list[str]:
    """Return the command that runs ``open-interpretability`` with ``args`` in this Python.

    Args:
        args: The command-line arguments after the program name.
    """
    return [sys.executable, "-c", "from openinterpretability.cli import main; main()", *args]


def audit_args(record, corpus: Path, device: str, sample_seed: int | None = None) -> list[str]:
    """Return the ``audit`` arguments that scan ``record``'s pole on ``corpus`` as it was scanned.

    The scan has the record's token budget and windows. A record with no token budget
    read every document, so its scan does too.

    Args:
        record: Validated audit record whose pole and scan set-up to copy.
        corpus: Corpus JSONL path to scan.
        device: Compute device name for the audit command.
        sample_seed: Seed of the token-budget sample, or ``None`` for audit's default.
    """
    ident, prov = record.submission.identifier, record.submission.provenance
    args = ["audit", "--model", ident.model_name, "--layer", str(ident.layer)]
    args += ["--neuron", str(ident.neuron_idx), "--pole", ident.pole, "--corpus", str(corpus)]
    budget = prov.corpus_sample.max_tokens if prov.corpus_sample else 0  # 0: every document
    args += ["--max-tokens", str(budget), "--device", device]
    if sample_seed is not None:
        args += ["--sample-seed", str(sample_seed)]
    if prov.snippet_tokens:
        args += ["--window-tokens", str(prov.snippet_tokens)]
        args += ["--stride", str(prov.snippet_stride or prov.snippet_tokens // 2)]
    return args


def judge_with(record, scale: float, histogram, confounds, tokenizer) -> dict:
    """The verdict that ``record``'s stored results get with a scan's scale and statistics.

    Args:
        record: Validated audit record to re-evaluate.
        scale: Maximum activation scale from the scan.
        histogram: Activation histogram for computing active share, or None.
        confounds: Confound profile for baseline predictions, or None.
        tokenizer: Model tokenizer for confound feature extraction.
    """
    import openinterpretability.agents.reviewer as rv
    from openinterpretability.agents.review_measurements import _delta_agrees
    from openinterpretability.harness.scanning.confounds import baseline_predictions

    verdict, sub = record.verdict, record.submission
    policy, stored = verdict.policy, verdict.metrics
    old = sub.max_activation
    threshold = policy.activation_threshold * scale
    results, probes, actual = [], [], []
    for r in verdict.adversarial_test_results:
        if r.kind in ("hard_negative", "positive_holdout") and r.measured:
            active = scale > 0 and r.activation >= threshold
            r = r.model_copy(update={"passed": active == r.expected_active})
            probes.append(
                rv.AdversarialProbe(text=r.prompt, expected_active=r.expected_active, rationale="")
            )
            actual.append(active)
        elif r.kind == "counterfactual" and r.measured and r.observed_delta is not None:
            observed = r.observed_delta * old / scale
            r = r.model_copy(update={"passed": _delta_agrees(r.expected_delta, observed, policy)})
        results.append(r)
    baseline = None
    if confounds is not None and probes:
        skip = bool(sub.first_token_floor)
        texts = [p.text for p in probes]
        candidates = baseline_predictions(confounds, tokenizer, texts, threshold, skip)
        candidates["never active"] = [False] * len(probes)
        baseline = rv.best_baseline(candidates, probes, actual, policy)
    share = histogram.share_at_least(threshold) if histogram is not None else None
    metrics = rv.review_metrics(
        results, policy, independent=stored.independent_review, baseline=baseline,
        active_share=share, first_token_floor=stored.first_token_floor,
    )  # fmt: skip
    failed = sorted(g for g, ok in metrics.gates.items() if not ok)
    return {"status": rv.decide(metrics, policy), "failed_gates": failed,
            "balanced_accuracy": round(metrics.balanced_accuracy, 4)}  # fmt: skip


@cli.command()
@click.option("--sample", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--scans", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@SAMPLE_SEED
def judge(sample: Path, scans: Path, corpus: Path, out: Path, sample_seed: int | None) -> None:
    """Judge each record with its own scan (the control) and with the other corpus's scan.

    Args:
        sample: JSON file listing sampled record paths.
        scans: Directory storing rescanned evidence files.
        corpus: Alternative corpus JSONL path for the control check.
        out: Output JSONL path for per-record comparison rows.
        sample_seed: The rescans' sample seed, which picks their files and goes in each
            row. ``None`` for the scans that ``rescan`` wrote with no seed.
    """
    from transformers import AutoTokenizer

    from openinterpretability.core.analysis.examples import Histogram
    from openinterpretability.core.schemas import AuditRecord, ConfoundProfile
    from openinterpretability.evidence import read_corpus

    other_sha = read_corpus(corpus)[2]
    tokenizers, rows = {}, []
    for record_path in json.loads(sample.read_text()):
        scan_file = _scan_path(scans, record_path, sample_seed)
        if not scan_file.exists():
            continue
        record = AuditRecord.model_validate_json(Path(record_path).read_bytes())
        sub = record.submission
        model = sub.identifier.model_name
        if model not in tokenizers:
            tokenizers[model] = AutoTokenizer.from_pretrained(
                model, revision=sub.provenance.model_revision
            )
        tok = tokenizers[model]
        own = judge_with(record, sub.max_activation, sub.activation_histogram, sub.confounds, tok)
        ev = json.loads(scan_file.read_text())
        scale = max(e["max_activation"] for e in ev["top_examples"])
        hist = Histogram.model_validate(ev["activation_histogram"])
        confounds = ConfoundProfile.model_validate(ev["confounds"]) if ev.get("confounds") else None
        other = judge_with(record, scale, hist, confounds, tok)
        rows.append({
            "record": record_path, "model": model, "slug": sub.identifier.slug,
            "stored": record.verdict.status, "own_scan": own, "other_corpus": other,
            "scale": round(sub.max_activation, 6), "other_scale": round(scale, 6),
            "control_ok": own["status"] == record.verdict.status, "other_corpus_sha256": other_sha,
        })  # fmt: skip
        if sample_seed is not None:
            rows[-1]["sample_seed"] = sample_seed
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    flips = sum(r["other_corpus"]["status"] != r["stored"] for r in rows)
    controls = sum(r["control_ok"] for r in rows)
    click.echo(f"{len(rows)} records: control {controls}/{len(rows)}, status changed in {flips}")


def pooled_scan(scales: dict[int, float]) -> int:
    """Return the seed of the scan that holds the pooled scale, the maximum of ``scales``.

    On a tie, the lowest seed wins, so the stored scan (seed 0) wins over a rescan.

    Args:
        scales: The scale of each scan, by its sample seed.

    Example:
        >>> pooled_scan({0: 2.0, 1: 3.0, 2: 3.0})
        1
        >>> pooled_scan({0: 2.0, 1: 2.0})
        0
    """
    return min(seed for seed, scale in scales.items() if scale == max(scales.values()))


def _pooled_statistics(sub, files: dict[int, Path]) -> tuple:
    """Return the pooled scan's seed, its scale, its histogram and its confound profile.

    Args:
        sub: The record's submission, which holds the stored scan's statistics (seed 0).
        files: The scan evidence file of each rescan, by its sample seed.
    """
    from openinterpretability.core.analysis.examples import Histogram
    from openinterpretability.core.schemas import ConfoundProfile

    scans = {seed: json.loads(f.read_text()) for seed, f in files.items()}
    scales = {0: sub.max_activation}
    for seed, ev in scans.items():
        scales[seed] = max(e["max_activation"] for e in ev["top_examples"])
    best = pooled_scan(scales)
    if best == 0:
        return best, scales[best], sub.activation_histogram, sub.confounds
    ev = scans[best]
    hist = Histogram.model_validate(ev["activation_histogram"])
    confounds = ConfoundProfile.model_validate(ev["confounds"]) if ev.get("confounds") else None
    return best, scales[best], hist, confounds


@cli.command()
@click.option("--sample", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--scans", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--other",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="The rows of `judge` for another corpus, for its scale and verdict.",
)
@click.option("--seeds", type=int, multiple=True, default=(1, 2, 3), show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def pooled(sample: Path, scans: Path, other: Path, seeds: tuple[int, ...], out: Path) -> None:
    """Judge each record with the scale of its stored scan and its seed rescans pooled.

    The pooled scale is the maximum over the stored scan (seed 0) and the rescans at
    ``seeds``. The active share and the confound baselines come from the scan that holds
    it. Each row also copies the other corpus's scale and verdict from ``other``.

    Args:
        sample: JSON file listing sampled record paths.
        scans: Directory storing the seed rescans that ``rescan --sample-seed`` wrote.
        other: JSONL rows that ``judge`` wrote for another corpus.
        seeds: The sample seeds of the rescans to pool with the stored scan.
        out: Output JSONL path for per-record rows.
    """
    from transformers import AutoTokenizer

    from openinterpretability.core.schemas import AuditRecord

    others = {r["record"]: r for r in map(json.loads, other.read_text().splitlines())}
    tokenizers, rows = {}, []
    for record_path in json.loads(sample.read_text()):
        files = {seed: _scan_path(scans, record_path, seed) for seed in seeds}
        if not all(f.exists() for f in files.values()):
            continue
        record = AuditRecord.model_validate_json(Path(record_path).read_bytes())
        sub = record.submission
        model = sub.identifier.model_name
        if model not in tokenizers:
            tokenizers[model] = AutoTokenizer.from_pretrained(
                model, revision=sub.provenance.model_revision
            )
        best, scale, hist, confounds = _pooled_statistics(sub, files)
        verdict = judge_with(record, scale, hist, confounds, tokenizers[model])
        row = {
            "record": record_path, "model": model, "slug": sub.identifier.slug,
            "stored": record.verdict.status, "pooled": verdict,
            "scale": round(sub.max_activation, 6), "pooled_scale": round(scale, 6),
            "pooled_seed": best, "seeds": [0, *seeds],
        }  # fmt: skip
        if record_path in others:
            row["other_scale"] = others[record_path]["other_scale"]
            row["other_corpus"] = others[record_path]["other_corpus"]
        rows.append(row)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    flips = sum(r["pooled"]["status"] != r["stored"] for r in rows)
    click.echo(f"{len(rows)} records: status changed in {flips} with the pooled scale")


if __name__ == "__main__":
    cli()
