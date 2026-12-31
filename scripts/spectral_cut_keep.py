"""Apply Gavish-Donoho hard thresholding (DG-Hard) to a base-to-instruct weight change (#7491).

Abro and Tahir (2026) keep singular values above the Gavish-Donoho threshold.
This script applies DG-Hard to a base-to-instruct weight change. It tests the
verified explanations in the keep harness of ``scripts/random_delta_keep.py``.
It compares ``dg_hard`` with ``instruct``, ``weight_average``, ``bulk_only``,
``random_cut`` and ``random_cut_matched_norm``.

    uv run python scripts/spectral_cut_keep.py --base Qwen/Qwen2.5-1.5B --device mps \\
        --out papers/spectral-cut-keep/results.jsonl
"""

from __future__ import annotations

import gc
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import (  # noqa: E402
    base_rows,
    cached_readings,
    first_position_activations,
    probe_activations,
    summary,
)
from spectral_cut_math import (  # noqa: E402, F401
    LAYER_RE,
    MIN_ENTRIES,
    dg_hard_threshold,
    empty_device_cache,
    gavish_donoho_omega,
    is_matrix_in_scope,
    matrix_metadata,
    mp_cdf,
    mp_median,
    prepare_svd_cache,
    reconstruct_subset,
    stream_condition_change,
)
from weight_average_keep import KL_TOKENS, log_probs, token_kl  # noqa: E402

from openinterpretability.interference.keep import (  # noqa: E402
    SAMPLE_TOKENS,
    pearson,
    pole_max,
    sample_windows,
)

SEEDS = (0, 1, 2)


def top1_agreement(ref_logp: torch.Tensor, changed_logp: torch.Tensor) -> float:
    """Fraction of tokens where ``changed_logp`` matches ``ref_logp``'s top-1 token.

    Args:
        ref_logp: Reference next-token log-probabilities, ``[..., vocabulary]``.
        changed_logp: Changed model's next-token log-probabilities in the same shape.

    Returns:
        Agreement rate in ``[0.0, 1.0]``, rounded to six decimal places.
    """
    agree = ref_logp.argmax(dim=-1) == changed_logp.argmax(dim=-1)
    return round(float(agree.float().mean()), 6)


def kl_metrics(
    base_logp: torch.Tensor, instruct_logp: torch.Tensor, changed_logp: torch.Tensor
) -> dict[str, float]:
    """Compute corpus next-token KL and top-1 agreement against both base and instruct models.

    Args:
        base_logp: Base model's log-probabilities.
        instruct_logp: Instruct model's log-probabilities.
        changed_logp: Changed model's log-probabilities.

    Returns:
        Dict with ``kl_from_base``, ``kl_from_instruct``, ``top1_agree_base`` and
        ``top1_agree_instruct``.
    """
    return {
        "kl_from_base": token_kl(base_logp, changed_logp),
        "kl_from_instruct": token_kl(instruct_logp, changed_logp),
        "top1_agree_base": top1_agreement(base_logp, changed_logp),
        "top1_agree_instruct": top1_agreement(instruct_logp, changed_logp),
    }


def median_pearson(rows: list[dict]) -> float | None:
    """Median Pearson correlation across reproducing poles in one condition's output rows.

    Args:
        rows: Rows returned for one condition.

    Returns:
        Median Pearson ``r`` rounded to four decimal places, or ``None`` if unavailable.
    """
    vals = [
        r["pearson"]
        for r in rows
        if r.get("table") == "pole" and r.get("base_passes") and r.get("pearson") is not None
    ]
    return round(statistics.median(vals), 4) if vals else None


def load_model_verified_records(wiki_dir: Path, model: str) -> list:
    """Load standing verified neuron records for ``model`` without scanning other models.

    Args:
        wiki_dir: Registry wiki root containing ``experiments/`` and ``errata.jsonl``.
        model: Exact Hugging Face model identifier, such as ``Qwen/Qwen2.5-1.5B``.

    Returns:
        List of standing verified neuron audit records for ``model``.
    """
    from openinterpretability.builder.archive.wiki import load_archive_paths
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.core.errata import load_errata

    records = [record for _, record in load_archive_paths(wiki_dir, model=model)]
    out = []
    for node in build_tree(records, load_errata(wiki_dir)):
        if node.name != model:
            continue
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    if unit.is_neuron and standing.verified:
                        out.append(standing.lead.record)
    return out


def condition_plan(seeds: tuple[int, ...] = SEEDS) -> list[tuple[str, int | None]]:
    """Ordered list of ``(condition, seed)`` pairs to evaluate.

    Args:
        seeds: Random seeds for the two random-cut controls.

    Returns:
        Ordered list of ``(condition, seed)`` tuples.
    """
    return (
        [("instruct", None), ("weight_average", None), ("dg_hard", None), ("bulk_only", None)]
        + [("random_cut", s) for s in seeds]
        + [("random_cut_matched_norm", s) for s in seeds]
    )


def needs_first_position(records: list) -> bool:
    """True when at least one record lacks ``first_token_floor`` and has ``max_activation``.

    Args:
        records: Standing verified records.

    Returns:
        Whether ``first_position_activations`` must be computed.
    """
    return any(
        r.submission.first_token_floor is None and bool(r.submission.max_activation)
        for r in records
    )


def batched_log_probs(model, batch: torch.Tensor) -> torch.Tensor:
    """Compute next-token log-probabilities one sequence at a time to bound peak GPU memory.

    Args:
        model: Causal language model.
        batch: Token-id tensor of shape ``[n, seq]``.

    Returns:
        Log-probability tensor matching ``weight_average_keep.log_probs(model, batch)``.
    """
    parts = [log_probs(model, batch[i : i + 1]) for i in range(batch.shape[0])]
    return torch.cat(parts, dim=0)


def collect_layer_columns(
    runner, batches: list[torch.Tensor], neurons_by_layer: dict[int, list[int]]
) -> dict[int, torch.Tensor]:
    """Read activations for every layer in ``neurons_by_layer`` in one sweep over ``batches``.

    Args:
        runner: Model hook runner.
        batches: Corpus token-id batches from ``sample_windows``.
        neurons_by_layer: Mapping from layer index to sorted neuron indices.

    Returns:
        Mapping from layer index to float32 CPU tensor of shape ``[tokens, len(neurons)]``.
    """
    layers = sorted(neurons_by_layer)
    if not layers:
        return {}
    parts: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for batch in batches:
        for row_idx in range(batch.shape[0]):
            window = batch[row_idx : row_idx + 1].to(runner.device)
            acts = runner.layer_activations({"input_ids": window}, layers)
            for layer in layers:
                neurons = neurons_by_layer[layer]
                parts[layer].append(
                    acts[layer][:, 1:, neurons].float().cpu().reshape(-1, len(neurons))
                )
            del acts
        empty_device_cache(runner.device)
    return {layer: torch.cat(parts[layer]) for layer in layers}


def fast_base_columns(
    runner, batches: list[torch.Tensor], records: list
) -> dict[int, tuple[list[int], torch.Tensor]]:
    """Collect base-model corpus activations for all record layers in one forward sweep.

    Args:
        runner: Base model runner.
        batches: Corpus token-id batches from ``sample_windows``.
        records: Standing verified records.

    Returns:
        Mapping ``{layer: (sorted_neurons, columns)}``, matching ``base_columns``.
    """
    by_layer: dict[int, set[int]] = defaultdict(set)
    for record in records:
        ident = record.submission.identifier
        by_layer[ident.layer].add(ident.neuron_idx)
    ordered = {layer: sorted(neurons) for layer, neurons in sorted(by_layer.items())}
    cols = collect_layer_columns(runner, batches, ordered)
    return {layer: (ordered[layer], cols[layer]) for layer in ordered}


def fast_pole_stats(
    runner,
    batches: list[torch.Tensor],
    records: list,
    base: dict[int, tuple[list[int], torch.Tensor]],
) -> dict[str, dict]:
    """Compute pole activation scale ratios and Pearson correlations in one corpus sweep.

    Args:
        runner: Changed model runner.
        batches: Corpus token-id batches matching ``base``.
        records: Standing verified records.
        base: Base activations from :func:`fast_base_columns`.

    Returns:
        Mapping ``{slug: {"ratio", "pearson"}}``, matching ``pole_stats``.
    """
    ordered = {layer: neurons for layer, (neurons, _) in base.items()}
    changed_cols = collect_layer_columns(runner, batches, ordered)
    out: dict[str, dict] = {}
    for record in records:
        ident = record.submission.identifier
        neurons, a = base[ident.layer]
        col = neurons.index(ident.neuron_idx)
        b = changed_cols[ident.layer]
        top = pole_max(a[:, col], ident.pole)
        ratio = pole_max(b[:, col], ident.pole) / top if top > 0 else None
        out[ident.slug] = {"ratio": ratio, "pearson": pearson(a[:, col], b[:, col])}
    return out


def _evaluate_loaded_model(
    runner,
    batches: list[torch.Tensor],
    records: list,
    base: dict[int, tuple[list[int], torch.Tensor]],
    on_base: dict[str, dict],
    fields: dict,
    kl_batch: torch.Tensor,
    change_norm: float,
) -> tuple[list[dict], torch.Tensor]:
    """Measure keep rows and next-token log-probabilities on ``runner.model`` as loaded.

    Args:
        runner: Loaded model runner.
        batches: Corpus token-id batches.
        records: Standing verified records.
        base: Base activations from :func:`fast_base_columns`.
        on_base: Base probe readings by slug.
        fields: Condition metadata copied into output rows.
        kl_batch: Token batch for corpus next-token log-probabilities.
        change_norm: Rounded Frobenius norm of the active weight edit.
    """
    # Collect corpus scale ratios and probe activations together so the model runs once per edit.
    stats = fast_pole_stats(runner, batches, records, base)
    cache = probe_activations(runner, records)
    firsts = first_position_activations(runner, records) if needs_first_position(records) else {}
    rows: list[dict] = []
    for record in records:
        ident = record.submission.identifier
        s = stats[ident.slug]
        reading = cached_readings(runner, record, cache, firsts, s["ratio"] or 1.0)
        rows.append(
            {
                "table": "pole",
                **fields,
                "slug": ident.slug,
                "layer": ident.layer,
                "pole": ident.pole,
                **s,
                "changed": reading,
                "base_passes": on_base[ident.slug]["passes"],
                "keeps": on_base[ident.slug]["passes"] and reading["passes"],
            }
        )
    # Compute next-token log-probs before the caller restores base weights.
    changed_logp = batched_log_probs(runner.model, kl_batch)
    return [summary(rows, **fields, change_norm=change_norm), *rows], changed_logp


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` as JSON lines to ``path``, creating parent directories.

    Args:
        path: Output JSONL path.
        rows: List of JSON-serialisable dicts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _prepare_cached_svds(base_name: str, cache_dir: Path) -> list[dict]:  # pragma: no cover
    """Load base and instruct models on CPU, stream SVDs to ``cache_dir``, and free RAM.

    Args:
        base_name: Base model name.
        cache_dir: Temporary directory for cached tensors and SVDs.
    """
    from openinterpretability.cli import _load_runner

    click.echo("Computing thin SVDs and DG-Hard thresholds (streaming to disk)...", err=True)
    base_cpu = _load_runner(base_name, "cpu", "float32", None)
    other_cpu = _load_runner(f"{base_name}-Instruct", "cpu", "float32", None)
    matrix_rows = prepare_svd_cache(base_cpu.model, other_cpu.model, cache_dir)
    del base_cpu, other_cpu
    gc.collect()
    in_scope = [r for r in matrix_rows if r["in_scope"]]
    click.echo(
        f"SVD done: {len(in_scope)} matrices in scope, "
        f"total kept rank {sum(r['kept_rank'] for r in in_scope)} / "
        f"{sum(r['full_rank'] for r in in_scope)}",
        err=True,
    )
    return matrix_rows


def _run_all_conditions(  # pragma: no cover
    base_name: str,
    runner,
    records: list,
    cache_dir: Path,
    matrix_rows: list[dict],
    out: Path,
) -> None:
    """Measure base reference values and sweep every condition in :func:`condition_plan`.

    Args:
        base_name: Base model name.
        runner: Base model runner on the target device.
        records: Standing verified records.
        cache_dir: Directory holding cached base tensors, deltas and SVDs.
        matrix_rows: Per-parameter metadata rows from :func:`prepare_svd_cache`.
        out: Output JSONL path updated after each condition.
    """
    # Record base corpus stats, probe readings, and both reference KL distributions once upfront.
    batches = sample_windows(runner.tokenizer)
    click.echo("Measuring base corpus activations and probes...", err=True)
    base = fast_base_columns(runner, batches, records)
    cache = probe_activations(runner, records)
    firsts = first_position_activations(runner, records) if needs_first_position(records) else {}
    on_base = {
        r.submission.identifier.slug: cached_readings(runner, r, cache, firsts) for r in records
    }
    del cache, firsts
    kl_batch = batches[0][: KL_TOKENS // batches[0].shape[-1]]
    base_logp = batched_log_probs(runner.model, kl_batch)
    with stream_condition_change(runner.model, cache_dir, matrix_rows, "instruct"):
        instruct_logp = batched_log_probs(runner.model, kl_batch)

    lines: list[dict] = list(matrix_rows) + base_rows(records, on_base, base_name)
    _write_jsonl(out, lines)
    click.echo("Base measurements written.", err=True)

    # Write results after every condition so partial progress survives an interrupted run.
    for condition, seed in condition_plan():
        click.echo(f"Running {condition} (seed={seed})...", err=True)
        fields = {
            "model": base_name,
            "condition": condition,
            "seed": seed,
            "sample_tokens": SAMPLE_TOKENS,
        }
        with stream_condition_change(
            runner.model, cache_dir, matrix_rows, condition, seed
        ) as change_norm:
            rows, changed_logp = _evaluate_loaded_model(
                runner, batches, records, base, on_base, fields, kl_batch, change_norm
            )
        rows[0].update(kl_metrics(base_logp, instruct_logp, changed_logp))
        rows[0]["median_pearson"] = median_pearson(rows)
        lines += rows
        click.echo(json.dumps({k: v for k, v in rows[0].items() if k != "flipped"}), err=True)
        _write_jsonl(out, lines)


@click.command()
@click.option("--base", "base_name", required=True, help="Base model, e.g. Qwen/Qwen2.5-1.5B.")
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def main(
    base_name: str, wiki_dir: Path, out: Path, device: str
) -> None:  # pragma: no cover - loads pretrained models and runs GPU forward passes
    """Run DG-Hard, weight average, instruct and random-cut keep tests on ``base_name``.

    Args:
        base_name: Base model name. Its instruct model is ``<base_name>-Instruct``.
        wiki_dir: Registry root holding the verified records.
        out: Output JSONL file path, updated after each condition.
        device: Torch device for the base model. The instruct model loads on CPU.
    """
    from openinterpretability.cli import _load_runner

    records = load_model_verified_records(wiki_dir, base_name)
    click.echo(f"Loaded {len(records)} verified records for {base_name}", err=True)
    with tempfile.TemporaryDirectory(prefix="spectral-cut-") as tmp:
        cache_dir = Path(tmp)
        matrix_rows = _prepare_cached_svds(base_name, cache_dir)
        runner = _load_runner(base_name, device, "float32", None)
        _run_all_conditions(base_name, runner, records, cache_dir, matrix_rows, out)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
