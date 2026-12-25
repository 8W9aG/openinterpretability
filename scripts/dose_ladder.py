"""Dose ladder for pole patches: linearity and the frozen/unfrozen gap (#15672).

Patches VERIFIED non-final MLP neuron poles along ``clean + λ·(corrupted − clean)`` for
``λ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}`` under three modes (unfrozen, MLP-frozen, and
direct effect), together with the 32 matched comparison units per scored minimal pair.

    uv run python scripts/dose_ladder.py sample
    uv run python scripts/dose_ladder.py run
    uv run python scripts/dose_ladder.py report
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import click
import torch

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.schemas import NeuronIdentifier, Pole
from openinterpretability.harness.causal import _matched_units, _neuron_changes
from openinterpretability.harness.downstream import target_pass
from openinterpretability.harness.hook_helpers import isolate_pole
from openinterpretability.harness.hooks import Intervention, NeuronHookRunner
from scripts.dose_ladder_stats import (
    DOSES,
    HELD_OUT_DOSES,
    METRICS,
    MODES,
    NONZERO_DOSES,
    TRAIN_DOSES,
    _quantiles,
    curve_stats,
    fit_line,
    summarise,
)

__all__ = [
    "DOSES",
    "HELD_OUT_DOSES",
    "METRICS",
    "MODES",
    "NONZERO_DOSES",
    "TRAIN_DOSES",
    "_quantiles",
    "curve_stats",
    "draw",
    "fit_line",
    "measure_pair",
    "summarise",
]

SAMPLE = Path("docs/analyses/dose-ladder-sample.jsonl")
ROWS = Path("docs/analyses/dose-ladder.jsonl")
REPORT = Path("docs/analyses/dose-ladder.json")
SEED = 15672
MODELS: tuple[tuple[str, int], ...] = (
    ("openai-community--gpt2", 12),
    ("Qwen--Qwen2.5-0.5B", 24),
)
PER_MODEL = 10
NULL_UNITS = 32


def draw(wiki_dir: Path = DEFAULT_WIKI_DIR, seed: int = SEED) -> list[dict[str, Any]]:
    """Draw :data:`PER_MODEL` verified non-final MLP poles per model with causal metrics.

    Args:
        wiki_dir: Wiki directory holding the experiment records.
        seed: Random seed for the draw.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for model_dir, n_layers in MODELS:
        latest = _verified_non_final_poles(wiki_dir, model_dir, n_layers)
        pool = [latest[k] for k in sorted(latest)]
        rows.extend(rng.sample(pool, min(PER_MODEL, len(pool))))
    return rows


def _verified_non_final_poles(
    wiki_dir: Path, model_dir: str, n_layers: int
) -> dict[tuple[int, int, str], dict[str, Any]]:
    """Return the latest VERIFIED non-final MLP pole record per unit for ``model_dir``.

    Args:
        wiki_dir: Wiki directory holding the experiment records.
        model_dir: Sanitised model folder name under ``wiki/experiments/``.
        n_layers: Total number of layers in the model; final layer is excluded.
    """
    latest: dict[tuple[int, int, str], dict[str, Any]] = {}
    # Sorted glob puts newer timestamps last so each pole key keeps its latest verified run.
    for path in sorted(experiments_dir(wiki_dir).glob(f"{model_dir}/L*/N*/*.json")):
        record = json.loads(path.read_text())
        verdict = record.get("verdict") or {}
        ident = record["submission"]["identifier"]
        cm = verdict.get("causal_metrics")
        if (
            verdict.get("status") != "VERIFIED"
            or ident.get("kind") != "mlp_neuron_pole"
            or ident["layer"] >= n_layers - 1
            or not cm
            or not cm.get("pairs_scored")
        ):
            continue
        key = (int(ident["layer"]), int(ident["neuron_idx"]), str(ident["pole"]))
        latest[key] = {
            "record": str(path),
            "model": model_dir,
            "model_name": ident["model_name"],
            "layer": key[0],
            "neuron_idx": key[1],
            "pole": key[2],
            "target": cm["target"],
            "pairs_scored": int(cm["pairs_scored"]),
        }
    return latest


def _dosed_batch_injector(
    items: list[tuple[int, float]],
    span: slice,
    src_act: torch.Tensor,
    pole: Pole,
) -> Intervention:
    """Build a hook that applies ``clean + λ·(corrupted − clean)`` per batch row.

    Args:
        items: ``(neuron_idx, dose)`` pairs, one per row of the batch.
        span: Sequence slice to patch (all tokens or only the final token).
        src_act: Cached source-run hidden activations ``[1, seq, d_mlp]``.
        pole: Neuron pole sign to interpolate.
    """

    def inject(act: torch.Tensor) -> torch.Tensor:
        """Apply each row's dosed pole patch.

        Args:
            act: Batched target hidden activations ``[rows, seq, d_mlp]``.
        """
        out = act.clone()
        for row, (idx, dose) in enumerate(items):
            base = out[row, span, idx]
            delta = isolate_pole(src_act[0, span, idx], pole) - isolate_pole(base, pole)
            out[row, span, idx] = base + dose * delta
        return out

    return inject


def _centre(logits: torch.Tensor) -> torch.Tensor:
    """Subtract the vocabulary mean from ``logits`` along the last dimension.

    Args:
        logits: Logits tensor of shape ``[..., vocab]``.
    """
    x = logits.float()
    return x - x.mean(dim=-1, keepdim=True)


def _kl_batch(patched: torch.Tensor, target_log_p: torch.Tensor) -> list[float]:
    """Compute ``KL(target ‖ patched)`` for each row in ``patched``.

    Args:
        patched: Patched logits ``[rows, vocab]`` at the scored position.
        target_log_p: Target log-probabilities ``[vocab]`` at the scored position.
    """
    log_q = torch.log_softmax(patched.float(), dim=-1)
    vals = (target_log_p.exp() * (target_log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    return [float(v) for v in vals.cpu()]


def _run_mode(
    runner: NeuronHookRunner,
    layer: int,
    pole: Pole,
    src_act: torch.Tensor,
    target_enc: dict[str, torch.Tensor],
    units: list[int],
    span: slice,
    position: int,
    freeze_downstream: bool,
    direct_effect: bool,
    directions: dict[int, torch.Tensor] | None,
    batch_size: int,
) -> tuple[dict[int, dict[str, dict[float, float]]], dict[int, torch.Tensor]]:
    """Run all ``(unit, dose)`` combinations for one mode and return per-unit curves.

    Args:
        runner: Hook runner holding the model.
        layer: Layer index of the patched units.
        pole: Pole sign patched on every unit.
        src_act: Cached source-run hidden activations ``[1, seq, d_mlp]``.
        target_enc: Encoded target prompt inputs.
        units: Unit indices to patch (target unit first, then matched nulls).
        span: Sequence slice patched.
        position: Token position scored.
        freeze_downstream: Hold later MLP outputs at target values.
        direct_effect: Hold later MLP and attention outputs and final norm scale.
        directions: Optional per-unit centred logit unit vectors from the direct mode.
        batch_size: Maximum rows per patched forward pass.
    """
    target_logits, _, held = target_pass(
        runner,
        target_enc,
        layer,
        [],
        freeze_downstream=freeze_downstream,
        direct_effect=direct_effect,
    )
    target_vec = target_logits[0, position].float()
    target_log_p = torch.log_softmax(target_vec, dim=-1)
    target_centred = _centre(target_vec)
    curves: dict[int, dict[str, dict[float, float]]] = {
        u: {m: {0.0: 0.0} for m in METRICS} for u in units
    }
    # Put λ=1.0 first when computing directions so directions exist before other doses.
    ordered_doses = (1.0, *(d for d in NONZERO_DOSES if d != 1.0))
    jobs = [(u, d) for d in ordered_doses for u in units]
    unit_dirs: dict[int, torch.Tensor] = {} if directions is None else dict(directions)

    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        batch = {k: v.repeat(len(chunk), *[1] * (v.dim() - 1)) for k, v in target_enc.items()}
        inject = _dosed_batch_injector(chunk, span, src_act, pole)
        patched = held.run(runner, batch, {layer: inject})[:, position].float()
        kls = _kl_batch(patched, target_log_p)
        deltas = _centre(patched) - target_centred
        for row, (u, dose) in enumerate(chunk):
            if directions is None and dose == 1.0:
                norm = float(deltas[row].norm())
                unit_dirs[u] = deltas[row] / norm if norm > 0.0 else torch.zeros_like(deltas[row])
            curves[u]["kl"][dose] = kls[row]
            curves[u]["sqrt_kl"][dose] = math.sqrt(kls[row])
            curves[u]["proj"][dose] = float(torch.dot(deltas[row], unit_dirs[u]))
    return curves, unit_dirs


def measure_pair(
    runner: NeuronHookRunner,
    ident: NeuronIdentifier,
    base_prompt: str,
    counterfactual_prompt: str,
    pair_index: int,
    *,
    null_units: int = NULL_UNITS,
    batch_size: int = 32,
) -> dict[str, Any] | None:
    """Measure the dose ladder for one scored minimal pair in the necessity direction.

    Args:
        runner: Hook runner wrapping the model.
        ident: Neuron pole identifier specifying model, layer, index, and pole.
        base_prompt: Clean prompt receiving the dosed patch.
        counterfactual_prompt: Corrupted prompt supplying the replacement activation.
        pair_index: Index into the submission's counterfactual list.
        null_units: Number of matched comparison units per pair.
        batch_size: Maximum rows per forward pass.
    """
    positions, position, change = _neuron_changes(runner, ident, base_prompt, counterfactual_prompt)
    if float(change[ident.neuron_idx]) <= 0.0:
        return None
    null = _matched_units(change, ident.neuron_idx, null_units)
    units = [ident.neuron_idx, *null]
    src_act = runner.layer_activations(counterfactual_prompt, [ident.layer])[ident.layer]
    target_enc = runner.encode(base_prompt)
    span = slice(None) if positions == "all" else slice(-1, None)

    directions: dict[int, torch.Tensor] | None = None
    by_mode: dict[str, dict[int, dict[str, dict[float, float]]]] = {}
    # Direct runs first to fix each unit's λ=1 logit direction across all three modes.
    for name, freeze, direct in MODES:
        curves, unit_dirs = _run_mode(
            runner,
            ident.layer,
            ident.pole,
            src_act,
            target_enc,
            units,
            span,
            position,
            freeze,
            direct,
            directions,
            batch_size,
        )
        if directions is None:
            directions = unit_dirs
        by_mode[name] = curves

    return {
        "pair_index": pair_index,
        "positions": positions,
        "position": position,
        "pole_change": round(float(change[ident.neuron_idx]), 6),
        "pole": _pack_unit(by_mode, ident.neuron_idx),
        "nulls": [_pack_unit(by_mode, u) for u in null],
    }


def _pack_unit(
    by_mode: dict[str, dict[int, dict[str, dict[float, float]]]], unit: int
) -> dict[str, dict[str, list[float]]]:
    """Pack one unit's curves in :data:`DOSES` order for JSON serialisation.

    Args:
        by_mode: Mode-keyed curves returned by :func:`_run_mode`.
        unit: Neuron index to extract.
    """
    return {
        mode: {
            metric: [round(by_mode[mode][unit][metric][d], 10) for d in DOSES] for metric in METRICS
        }
        for mode, _, _ in MODES
    }


def _measure_pole(
    runner: NeuronHookRunner, item: dict[str, Any], null_units: int, batch_size: int
) -> dict[str, Any]:
    """Measure every scored counterfactual pair for one sampled pole.

    Args:
        runner: Loaded hook runner for ``item["model_name"]``.
        item: Sample metadata dictionary for the pole.
        null_units: Matched comparison units per pair.
        batch_size: Maximum rows per forward pass.
    """
    sub = json.loads(Path(item["record"]).read_text())["submission"]
    ident = NeuronIdentifier.model_validate(sub["identifier"])
    pairs = []
    for idx, pair in enumerate(sub["counterfactuals"]):
        measured = measure_pair(
            runner,
            ident,
            pair["base_prompt"],
            pair["counterfactual_prompt"],
            idx,
            null_units=null_units,
            batch_size=batch_size,
        )
        if measured is not None:
            pairs.append(measured)
    return {**item, "pairs": pairs}


@click.group()
def cli() -> None:
    """Dose ladder for pole patches (#15672)."""


@cli.command("sample")
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=DEFAULT_WIKI_DIR)
@click.option("--out", type=click.Path(path_type=Path), default=SAMPLE)
@click.option("--seed", type=int, default=SEED)
def sample_cmd(wiki_dir: Path, out: Path, seed: int) -> None:
    """Draw the fixed sample of verified non-final poles and save it to JSONL.

    Args:
        wiki_dir: Wiki root directory.
        out: Destination JSONL path.
        seed: Random seed.
    """
    rows = draw(wiki_dir, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"Wrote {len(rows)} poles to {out}")


@cli.command("run")
@click.option("--sample", "sample_path", type=click.Path(path_type=Path), default=SAMPLE)
@click.option("--out", type=click.Path(path_type=Path), default=ROWS)
@click.option("--null-units", type=int, default=NULL_UNITS)
@click.option("--batch-size", type=int, default=32)
@click.option("--device", default="cpu")
def run_cmd(sample_path: Path, out: Path, null_units: int, batch_size: int, device: str) -> None:
    """Run the dose ladder on every sampled pole and write per-pole JSONL rows.

    Args:
        sample_path: Path to the sample JSONL produced by ``sample``.
        out: Destination JSONL path for measured curves.
        null_units: Matched comparison units per pair.
        batch_size: Maximum rows per patched forward pass.
        device: Torch device passed to the model loader.
    """
    from openinterpretability.cli import _load_runner

    items = [json.loads(line) for line in sample_path.read_text().splitlines() if line.strip()]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_model.setdefault(item["model_name"], []).append(item)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    # Load each model once and run all of its sampled poles before freeing memory.
    for model_name, group in by_model.items():
        click.echo(f"Loading {model_name} ({len(group)} poles) on {device}...")
        runner = _load_runner(model_name, device, "float32", None, None)
        for item in group:
            row = _measure_pole(runner, item, null_units, batch_size)
            with out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            click.echo(
                f"  {item['model']} L{item['layer']}/N{item['neuron_idx']}-{item['pole']}: "
                f"{len(row['pairs'])} pairs"
            )


@cli.command("report")
@click.option("--rows", "rows_path", type=click.Path(path_type=Path), default=ROWS)
@click.option("--out", type=click.Path(path_type=Path), default=REPORT)
def report_cmd(rows_path: Path, out: Path) -> None:
    """Summarise measured dose-ladder rows to compact JSON.

    Args:
        rows_path: Path to the measured JSONL from ``run``.
        out: Destination JSON summary path.
    """
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    summary = summarise(rows)
    out.write_text(json.dumps(summary) + "\n")
    click.echo(f"Wrote summary for {summary['n_poles']} poles to {out}")


if __name__ == "__main__":
    cli()
