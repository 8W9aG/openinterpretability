"""Re-evaluate the transcoder baseline latents with inference-time sparse codes (#15542).

The baseline in ``papers/native-vs-learned/`` audits each latent through its one-step
encoder (``Dictionary.feature``). This script replaces that encoder with cold-start FISTA
on the frozen decoder (see ``scripts/sparse_coding.py``). It re-scans the 200,000-token
corpus for each latent's new maximum activation. Then it re-evaluates the stored probes
under today's ``ReviewPolicy()`` with no LLM calls.

    uv run python scripts/native_vs_learned_sparse_codes.py \
        --out papers/native-vs-learned/addendum-sparse-codes.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_coding import (  # noqa: E402
    FISTA_STEPS,
    SparseCodeSolver,
    SparseCodeUnit,
    calibrate_lambda,
    multi_layer_io,
    patch_submission_unit,
    skip_causal_readouts,
)

from openinterpretability.builder.pages.learned_baseline import fisher_exact  # noqa: E402
from openinterpretability.core.schemas import AuditRecord, ReviewPolicy  # noqa: E402
from openinterpretability.harness.dictionaries import load_dictionary  # noqa: E402
from openinterpretability.harness.hooks import NeuronHookRunner  # noqa: E402
from openinterpretability.harness.scan import (  # noqa: E402
    batches,
    cut_pieces,
    has_first_token_floor,
)

GPT2_ROWS = Path("docs/analyses/transcoder-baseline.jsonl")
QWEN_ROWS = Path("docs/analyses/transcoder-baseline-qwen.jsonl")
DEFAULT_CORPUS = Path("corpus.jsonl")
SCAN_MAX_TOKENS = 200_000
SCAN_SEED = 0
CALIBRATION_TOKENS = 2048
LAYER_CHUNK = 8


@dataclass(frozen=True)
class ArmConfig:
    """Scan and baseline settings for one model arm."""

    name: str
    model_label: str
    rows_path: Path
    window_tokens: int
    stride: int
    fista_steps: int


ARMS: dict[str, ArmConfig] = {
    "gpt2": ArmConfig("gpt2", "GPT-2 small", GPT2_ROWS, 128, 64, FISTA_STEPS),
    "qwen": ArmConfig("qwen", "Qwen2.5-0.5B", QWEN_ROWS, 1024, 512, 50),
}


def live_latent_rows(rows_path: Path) -> list[dict]:
    """Return the audited live latent rows from a baseline JSONL log.

    Args:
        rows_path: Path to ``transcoder-baseline*.jsonl``.
    """
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    return [
        r for r in rows if r["arm"] == "latent" and r.get("outcome") == "live" and "record" in r
    ]


def scan_pieces(runner: NeuronHookRunner, corpus_path: Path, arm: ArmConfig):
    """Return the tokenized scan pieces matching the original 200,000-token audit scan.

    Args:
        runner: Loaded model runner providing the tokenizer.
        corpus_path: Path to ``corpus.jsonl``.
        arm: Arm configuration supplying window size and stride.
    """
    from openinterpretability.corpora.corpus import sample_indices
    from openinterpretability.scans.evidence import read_corpus

    texts, _, _, _ = read_corpus(corpus_path)
    picked, _ = sample_indices(runner.tokenizer, texts, SCAN_MAX_TOKENS, SCAN_SEED)
    sampled = [texts[i] for i in picked]
    return list(cut_pieces(runner.tokenizer, sampled, arm.window_tokens, arm.stride))


@torch.no_grad()
def collect_calibration_many(
    runner: NeuronHookRunner,
    pieces,
    layer_sites: Mapping[int, str],
    n_tokens: int = CALIBRATION_TOKENS,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Collect ``n_tokens`` non-first counted tokens for all ``layer_sites`` in one pass.

    Args:
        runner: Loaded model runner.
        pieces: Tokenized scan pieces.
        layer_sites: Mapping from layer index to dictionary input site.
        n_tokens: Target number of non-first tokens per layer.
    """
    xs: dict[int, list[torch.Tensor]] = {layer: [] for layer in layer_sites}
    outs: dict[int, list[torch.Tensor]] = {layer: [] for layer in layer_sites}
    seen = 0
    for batch in batches(runner, pieces, 2048):
        io = multi_layer_io(runner, batch.encoded, layer_sites)
        mask = batch.counted & ~batch.first
        for layer, (x, out) in io.items():
            m = mask.to(x.device)
            xs[layer].append(x[m].float().cpu())
            outs[layer].append(out[m].float().cpu())
        seen += int(mask.sum())
        if seen >= n_tokens:
            break
    return {
        layer: (torch.cat(xs[layer], dim=0)[:n_tokens], torch.cat(outs[layer], dim=0)[:n_tokens])
        for layer in layer_sites
    }


@torch.no_grad()
def scan_layers_max(
    runner: NeuronHookRunner,
    pieces,
    layer_sites: Mapping[int, str],
    solvers: Mapping[int, SparseCodeSolver],
    layer_indices: Mapping[int, Sequence[int]],
    batch_tokens: int = 2048,
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    """Re-scan ``pieces`` for a group of layers in one forward pass and return maxes and densities.

    Args:
        runner: Loaded model runner.
        pieces: Tokenized scan pieces.
        layer_sites: Mapping from layer index to dictionary input site.
        solvers: Calibrated sparse-code solvers keyed by layer index.
        layer_indices: Audited feature indices keyed by layer index.
        batch_tokens: Forward-pass token budget per batch.
    """
    max_all = {layer: {f: 0.0 for f in idxs} for layer, idxs in layer_indices.items()}
    max_nf = {layer: {f: 0.0 for f in idxs} for layer, idxs in layer_indices.items()}
    active = {layer: {f: 0 for f in idxs} for layer, idxs in layer_indices.items()}
    idx_tensors = {
        layer: torch.tensor(list(idxs), device=solvers[layer].dictionary.w_dec.device)
        for layer, idxs in layer_indices.items()
    }
    total = 0
    for batch in batches(runner, pieces, batch_tokens):
        # Capture all layers in the chunk in one partial forward pass.
        io = multi_layer_io(runner, batch.encoded, layer_sites)
        counted = batch.counted
        nf_mask = (batch.counted & ~batch.first)[counted]
        total += int(counted.sum())
        for layer, (x, out) in io.items():
            c_dev = counted.to(x.device)
            codes = solvers[layer].encode(x[c_dev], out[c_dev])[:, idx_tensors[layer]]
            nf_dev = nf_mask.to(codes.device)
            for col, f in enumerate(layer_indices[layer]):
                vals = codes[:, col]
                if vals.numel():
                    max_all[layer][f] = max(max_all[layer][f], float(vals.max()))
                    active[layer][f] += int((vals > 0).sum())
                nf_vals = vals[nf_dev]
                if nf_vals.numel():
                    max_nf[layer][f] = max(max_nf[layer][f], float(nf_vals.max()))
    density = {
        layer: {f: round(active[layer][f] / total, 6) if total else 0.0 for f in idxs}
        for layer, idxs in layer_indices.items()
    }
    return max_all, max_nf, density


def evaluate_unit(
    row: dict,
    runner: NeuronHookRunner,
    solver: SparseCodeSolver,
    max_all: float,
    max_nf: float,
    density: float,
    policy: ReviewPolicy,
) -> dict:
    """Re-evaluate one audited latent under both the one-step encoder and ``solver``.

    Args:
        row: Baseline row naming ``unit`` and ``record``.
        runner: Loaded model runner.
        solver: Calibrated layer sparse-code solver.
        max_all: Maximum sparse activation over all counted scan tokens.
        max_nf: Maximum sparse activation over non-first counted scan tokens.
        density: Share of counted scan tokens where the sparse code is positive.
        policy: Review policy applied to both encoder and sparse-code evaluations.
    """
    from openinterpretability.agents.reviewer import evaluate_submission, probes_from_verdict

    old = AuditRecord.model_validate_json(Path(row["record"]).read_text(encoding="utf-8"))
    probes = probes_from_verdict(old.verdict)
    with skip_causal_readouts():
        enc = evaluate_submission(
            old.submission, runner, probes, old.verdict.reviewer_agent_model, policy, wire=False
        )
        unit = SparseCodeUnit(old.submission.identifier, old.submission.dictionary_profile, solver)
        floor = has_first_token_floor(
            runner, lambda inp: unit.strengths(runner, inp), max_all, policy
        )
        sparse_max = max_nf if floor else max_all
        sparse_sub = old.submission.model_copy(
            update={"max_activation": sparse_max, "first_token_floor": floor}
        )
        with patch_submission_unit(solver):
            sparse = evaluate_submission(
                sparse_sub, runner, probes, old.verdict.reviewer_agent_model, policy, wire=False
            )
    return {
        "kind": "unit", "arm": row["arm"], "unit": row["unit"], "record": row["record"],
        "layer": old.submission.identifier.layer,
        "feature_idx": old.submission.identifier.feature_idx,
        "protocol_stored": old.verdict.policy.protocol_version,
        "protocol_eval": policy.protocol_version,
        "verdict_stored": old.verdict.status,
        "verdict_encoder": enc.status, "verdict_sparse": sparse.status,
        "max_encoder": old.submission.max_activation, "max_sparse": round(sparse_max, 6),
        "sparse_density": density, "sparse_first_token_floor": floor,
        "balanced_accuracy_encoder": enc.metrics.balanced_accuracy,
        "balanced_accuracy_sparse": sparse.metrics.balanced_accuracy,
        "failed_gates_encoder": sorted(g for g, ok in enc.metrics.gates.items() if ok is False),
        "failed_gates_sparse": sorted(g for g, ok in sparse.metrics.gates.items() if ok is False),
    }  # fmt: skip


def summarise_arm(arm: ArmConfig, unit_rows: Sequence[dict]) -> dict:
    """Compute verdict counts, flip counts, and Fisher tests against positive poles.

    Args:
        arm: Arm configuration.
        unit_rows: Output ``kind="unit"`` rows for ``arm``.
    """
    lines = arm.rows_path.read_text(encoding="utf-8").splitlines()
    all_rows = [json.loads(line) for line in lines if line]
    dead = sum(r["arm"] == "latent" and r.get("outcome") == "dead" for r in all_rows)
    poles = [r for r in all_rows if r["arm"] == "positive_pole" and "record" in r]
    poles_verified = sum(r["verdict"] == "VERIFIED" for r in poles)
    n_live = len(unit_rows)
    n_enc = sum(r["verdict_encoder"] == "VERIFIED" for r in unit_rows)
    n_sparse = sum(r["verdict_sparse"] == "VERIFIED" for r in unit_rows)
    n_stored = sum(r["verdict_stored"] == "VERIFIED" for r in unit_rows)
    flipped_enc = [r["unit"] for r in unit_rows if r["verdict_sparse"] != r["verdict_encoder"]]
    flipped_stored = [r["unit"] for r in unit_rows if r["verdict_sparse"] != r["verdict_stored"]]
    return {
        "kind": "summary", "model": arm.model_label, "arm_key": arm.name,
        "live_latents": n_live, "dead_draws": dead,
        "poles_verified": poles_verified, "poles_total": len(poles),
        "stored_verified": n_stored, "encoder_verified": n_enc, "sparse_verified": n_sparse,
        "flipped_vs_encoder": flipped_enc, "flipped_vs_stored": flipped_stored,
        "fisher_p_live_encoder": fisher_exact(n_enc, n_live, poles_verified, len(poles)),
        "fisher_p_live_sparse": fisher_exact(n_sparse, n_live, poles_verified, len(poles)),
        "fisher_p_dead_sparse": fisher_exact(n_sparse, n_live + dead, poles_verified, len(poles)),
    }  # fmt: skip


def _append(out: Path, row: dict) -> None:
    """Append one JSON row to ``out``.

    Args:
        out: JSONL output path.
        row: Serializable dictionary to append.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _load_record(path: str | Path) -> AuditRecord:
    """Load one :class:`AuditRecord` from JSON.

    Args:
        path: Path to the audit record JSON file.
    """
    return AuditRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _calibrate_chunk(
    arm: ArmConfig,
    chunk_layers: Sequence[int],
    profiles: Mapping[int, object],
    cal_data: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    out: Path,
    done_layers: set[tuple[str, int]],
) -> dict[int, SparseCodeSolver]:
    """Calibrate and log FISTA solvers for every layer in ``chunk_layers``.

    Args:
        arm: Model arm configuration.
        chunk_layers: Layer indices in this chunk.
        profiles: Dictionary profiles keyed by layer.
        cal_data: Calibration ``(x, out)`` tensors keyed by layer.
        device: Target PyTorch device.
        out: Resumable JSONL output path.
        done_layers: ``(arm_key, layer)`` pairs already logged.
    """
    solvers: dict[int, SparseCodeSolver] = {}
    for layer in chunk_layers:
        dictionary = load_dictionary(profiles[layer], device)
        x_cal, out_cal = cal_data[layer]
        solver, stats = calibrate_lambda(
            dictionary, x_cal.to(device), out_cal.to(device), steps=arm.fista_steps
        )
        solvers[layer] = solver
        if (arm.name, layer) not in done_layers:
            _append(
                out,
                {
                    "kind": "layer", "arm_key": arm.name, "model": arm.model_label,
                    "layer": layer, "skip_transcoder": dictionary.w_skip is not None, **stats,
                },
            )  # fmt: skip
        click.echo(
            f"[{arm.name}] L{layer}: lam={stats['lam']} "
            f"l0={stats['sparse_l0']}/{stats['encoder_l0']} "
            f"ev={stats['sparse_ev']}/{stats['encoder_ev']}"
        )
    return solvers


def _run_layer_chunk(
    arm: ArmConfig,
    chunk_layers: Sequence[int],
    by_layer: Mapping[int, Sequence[dict]],
    runner: NeuronHookRunner,
    pieces,
    policy: ReviewPolicy,
    out: Path,
    done_units: set[str],
    done_layers: set[tuple[str, int]],
) -> None:
    """Calibrate, re-scan in one forward pass, and re-evaluate a chunk of layers.

    Args:
        arm: Model arm configuration.
        chunk_layers: Layer indices processed together in one forward pass.
        by_layer: Mapping from layer index to audited latent rows.
        runner: Loaded model runner.
        pieces: Tokenized scan pieces.
        policy: Review policy applied to both evaluations.
        out: Resumable JSONL output path.
        done_units: Record paths already written to ``out``.
        done_layers: ``(arm_key, layer)`` pairs already logged to ``out``.
    """
    profiles = {
        layer: _load_record(by_layer[layer][0]["record"]).submission.dictionary_profile
        for layer in chunk_layers
    }
    layer_sites = {layer: prof.input_site for layer, prof in profiles.items()}
    cal_data = collect_calibration_many(runner, pieces, layer_sites)
    solvers = _calibrate_chunk(
        arm, chunk_layers, profiles, cal_data, runner.device, out, done_layers
    )
    layer_idxs = {
        layer: [
            _load_record(r["record"]).submission.identifier.feature_idx for r in by_layer[layer]
        ]
        for layer in chunk_layers
    }
    max_all, max_nf, density = scan_layers_max(runner, pieces, layer_sites, solvers, layer_idxs)
    for layer in chunk_layers:
        for row, fidx in zip(by_layer[layer], layer_idxs[layer], strict=True):
            if row["record"] in done_units:
                continue
            res = evaluate_unit(
                row, runner, solvers[layer], max_all[layer][fidx], max_nf[layer][fidx],
                density[layer][fidx], policy,
            )  # fmt: skip
            _append(out, {"arm_key": arm.name, "model": arm.model_label, **res})
            click.echo(
                f"  {row['unit']}: stored={res['verdict_stored']} enc={res['verdict_encoder']} "
                f"sparse={res['verdict_sparse']} max={res['max_sparse']}/{res['max_encoder']}"
            )


def run_arm(arm: ArmConfig, corpus_path: Path, out: Path, device: str, dtype: str) -> None:
    """Run calibration, re-scan, and re-evaluation for every audited layer of ``arm``.

    Args:
        arm: Model arm configuration.
        corpus_path: Path to ``corpus.jsonl``.
        out: Resumable JSONL output path.
        device: PyTorch device string or ``auto``.
        dtype: Model weight precision string.
    """
    from openinterpretability import runner_cache
    from openinterpretability.cli import _load_unit_runner

    rows = live_latent_rows(arm.rows_path)
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    existing = [json.loads(line) for line in lines if line]
    done_units = {r["record"] for r in existing if r.get("kind") == "unit"}
    done_layers = {(r["arm_key"], r["layer"]) for r in existing if r.get("kind") == "layer"}
    if all(row["record"] in done_units for row in rows):
        return
    by_layer: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_layer[_load_record(row["record"]).submission.identifier.layer].append(row)
    pending = [
        layer for layer in sorted(by_layer)
        if not all(row["record"] in done_units for row in by_layer[layer])
    ]  # fmt: skip
    runner_cache.keep()
    runner = _load_unit_runner(_load_record(rows[0]["record"]).submission.identifier, device, dtype)
    pieces = scan_pieces(runner, corpus_path, arm)
    policy = ReviewPolicy()
    for start in range(0, len(pending), LAYER_CHUNK):
        _run_layer_chunk(
            arm, pending[start : start + LAYER_CHUNK], by_layer, runner, pieces, policy,
            out, done_units, done_layers,
        )  # fmt: skip


@click.command()
@click.option(
    "--arm", type=click.Choice(["gpt2", "qwen", "both"]), default="both", show_default=True
)
@click.option(
    "--corpus",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_CORPUS,
    show_default=True,
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
def main(arm: str, corpus: Path, out: Path, device: str, dtype: str) -> None:
    """Re-evaluate audited transcoder latents using frozen-decoder FISTA sparse codes.

    Args:
        arm: Which model arm to run (``gpt2``, ``qwen``, or ``both``).
        corpus: Path to the 500-document scan corpus JSONL.
        out: Resumable JSONL output path for layer, unit, and summary rows.
        device: Target PyTorch device or ``auto``.
        dtype: Weight precision mode.
    """
    selected = list(ARMS.values()) if arm == "both" else [ARMS[arm]]
    for cfg in selected:
        run_arm(cfg, corpus, out, device, dtype)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    for cfg in selected:
        unit_rows = [r for r in rows if r.get("kind") == "unit" and r.get("arm_key") == cfg.name]
        if unit_rows:
            click.echo(json.dumps(summarise_arm(cfg, unit_rows)))


if __name__ == "__main__":
    main()
