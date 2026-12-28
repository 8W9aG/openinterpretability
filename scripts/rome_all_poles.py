"""Run the five layer-2 order-5362 edit sequences on all VERIFIED pythia-70m poles (#16004).

Reuses one base-model evaluation and one covariance calculation across:

* ROME at layer 2 (moving cap)
* MEMIT over layers 0–2 (moving cap)
* AlphaEdit at layer 2
* ROME at layer 2 (full held cap)
* MEMIT over layers 0–2 (full held cap)

Each sequence writes its ``base``, ``fact``, ``checkpoint`` and ``pole`` rows to
``--out-dir`` at the 12 ``SPARSE`` checkpoints, with its matched random control::

    uv run python scripts/rome_all_poles.py --device mps \
      --out-dir papers/rome-sequence/results-all --cache-dir /tmp/rome-all-poles
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memit import deltas_at, factor, fit_sequence  # noqa: E402
from memit import fact_rows as memit_fact_rows  # noqa: E402
from memit_sequence import LAMBDA, progress_writer  # noqa: E402
from random_delta_keep import base_rows  # noqa: E402
from rome_keep import COV_TOKENS, LAYER, MODEL, down, param_name, second_moment  # noqa: E402
from rome_sequence import (  # noqa: E402
    EDITS,
    SEED,
    SPARSE,
    deltas,
    fit_edits,
    make_env,
    make_facts,
    run_checkpoints,
)
from rome_sequence_rows import fact_rows as rome_fact_rows  # noqa: E402
from rome_sequence_rows import read_rows  # noqa: E402

from openinterpretability.builder.tree import build_tree  # noqa: E402
from openinterpretability.builder.wiki import load_archive_paths  # noqa: E402
from openinterpretability.core.errata import load_errata  # noqa: E402
from openinterpretability.core.schemas import AuditRecord  # noqa: E402
from openinterpretability.interference.keep import sample_windows  # noqa: E402

MEMIT_LAYERS = (0, 1, 2)


@dataclass(frozen=True)
class Arm:
    """One edit sequence to run on all VERIFIED poles."""

    name: str
    filename: str
    kind: str
    layers: tuple[int, ...]
    lam: float = 0.0
    cap: str = "output"
    hold_scale: float | None = None


ARMS = (
    Arm("rome", "all-rome-L2-s5362.jsonl", "rome", (LAYER,)),
    Arm("memit", "all-memit-L0-2-s5362.jsonl", "memit", MEMIT_LAYERS, LAMBDA, "hidden"),
    Arm("alphaedit", "all-alphaedit-L2-s5362.jsonl", "alphaedit", (LAYER,)),
    Arm("held-output", "all-held-output-1-s5362.jsonl", "memit", (LAYER,), 0.0, "output", 1.0),
    Arm(
        "held-hidden", "all-held-hidden-1-s5362.jsonl", "memit", MEMIT_LAYERS, LAMBDA, "hidden", 1.0
    ),  # fmt: skip
)


def _parse_record(path: str) -> AuditRecord:
    """Validate one archived record JSON file from disk.

    Args:
        path: Path to an experiment JSON file.

    Returns:
        The validated audit record.
    """
    return AuditRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_verified_model(wiki_dir: Path, model: str, cache_dir: Path | None = None) -> list:
    """Load all VERIFIED neuron records for ``model`` without reading other models.

    Caches the standing record paths in ``cache_dir`` so resumed runs skip full-tree parsing.

    Args:
        wiki_dir: The registry root holding ``experiments/`` and ``errata.jsonl``.
        model: Model identifier, such as ``EleutherAI/pythia-70m``.
        cache_dir: Optional directory for caching the standing record paths.

    Returns:
        Standing VERIFIED audit records for every neuron pole of ``model``.
    """
    cache_file = cache_dir / "verified-paths.json" if cache_dir else None
    if cache_file and cache_file.exists():
        # Cached standing paths avoid re-parsing thousands of non-standing records on resume.
        paths = json.loads(cache_file.read_text(encoding="utf-8"))
        with ProcessPoolExecutor() as pool:
            return list(pool.map(_parse_record, paths))
    pairs = load_archive_paths(wiki_dir, model=model)
    by_id = {id(rec): str(path.resolve()) for path, rec in pairs}
    records = [rec for _, rec in pairs]
    out, paths = [], []
    for node in build_tree(records, load_errata(wiki_dir)):
        if node.name != model:
            continue
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    if unit.is_neuron and standing.verified:
                        rec = standing.lead.record
                        out.append(rec)
                        paths.append(by_id[id(rec)])
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(paths, indent=2), encoding="utf-8")
    return out


def git_revision(repo_dir: Path) -> str:
    """Return the HEAD commit hash of ``repo_dir``, or ``unknown`` outside git.

    Args:
        repo_dir: Directory inside the git repository.

    Returns:
        Full 40-character commit SHA, or ``unknown``.
    """
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def load_covs(
    model, tokenizer, layers: tuple[int, ...], cache_dir: Path
) -> tuple[dict, dict, list]:
    """Compute or load raw second moments ``C``, their Cholesky factors, and fit contexts.

    Args:
        model: Base model.
        tokenizer: Model tokenizer.
        layers: Layers whose second moments are needed.
        cache_dir: Directory for cached tensors.

    Returns:
        ``(covs, chols, ctx)`` keyed by layer index.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    windows, covs, chols, ctx_file = None, {}, {}, cache_dir / "ctx.pt"
    for layer in layers:
        cov_file = cache_dir / f"cov-L{layer}.pt"
        if not cov_file.exists() or not ctx_file.exists():
            windows = windows or sample_windows(tokenizer, COV_TOKENS)
            torch.save(windows[-3:], ctx_file)
            torch.save(second_moment(model, windows, layer).cpu(), cov_file)
        covs[layer] = torch.load(cov_file)
        chols[layer] = factor(covs[layer])
    return covs, chols, torch.load(ctx_file)


def arm_fields(arm: Arm, order_seed: int, registry_rev: str) -> dict:
    """Build the extra metadata fields written to each checkpoint row for ``arm``.

    Args:
        arm: Sequence specification.
        order_seed: Seed for fact order and random null.
        registry_rev: Git commit hash of the registry.

    Returns:
        Dictionary assigned to ``env["fields"]``.
    """
    fields: dict = {
        "editor": arm.kind,
        "order_seed": order_seed,
        "null_seed": order_seed,
        "registry_rev": registry_rev,
    }
    if arm.kind == "memit":
        fields |= {"layers": list(arm.layers), "lambda": arm.lam, "cap": arm.cap}
        if arm.hold_scale is not None:
            fields["hold_scale"] = arm.hold_scale
    return fields


def run_arm(  # long-function: dispatches single-layer vs multi-layer fit and runs checkpoints
    arm: Arm,
    base_env: dict,
    facts: list,
    covs: dict,
    chols: dict,
    ctx: list,
    out_dir: Path,
    cache_dir: Path,
    order_seed: int,
    registry_rev: str,
) -> Path:  # pragma: no cover - runs model edits
    """Fit (or load) one sequence and evaluate all 12 SPARSE checkpoints on ``base_env``.

    Args:
        arm: Sequence specification.
        base_env: Shared base-model environment from ``make_env``.
        facts: Ordered counterfactual facts.
        covs: Raw second moments by layer.
        chols: Cholesky factors by layer.
        ctx: Context windows for edit fitting.
        out_dir: Output directory for JSONL results.
        cache_dir: Cache directory for fitted edit tensors.
        order_seed: Seed for fact order and random null.
        registry_rev: Git commit hash of the registry.

    Returns:
        Path to the written JSONL results file.
    """
    runner = base_env["runner"]
    model, tokenizer = runner.model, runner.tokenizer
    device = next(model.parameters()).device
    edits_file = cache_dir / f"edits-{arm.name}-s{order_seed}.pt"
    done = torch.load(edits_file) if edits_file.exists() else []
    start = time.monotonic()
    save = progress_writer(edits_file, start, len(done), len(facts))
    if arm.kind in ("rome", "alphaedit"):
        layer = arm.layers[0]
        edits = (
            done
            if len(done) == len(facts)
            else fit_edits(
                model, tokenizer, facts, covs[layer].to(device), ctx, layer, arm.kind, done, save
            )
        )
        weight = down(model, layer).weight.detach().cpu().clone()
        delta_fn = deltas
        f_rows = rome_fact_rows(facts, edits, arm.kind)
    else:
        layers = list(arm.layers)
        edits = (
            done
            if len(done) == len(facts)
            else fit_sequence(
                model,
                tokenizer,
                facts,
                ctx,
                layers,
                chols,
                arm.lam,
                done,
                save,
                arm.cap,
                arm.hold_scale,
            )
        )
        weight = {param_name(lay): down(model, lay).weight.detach().cpu().clone() for lay in layers}
        delta_fn = lambda e, kind, seed: deltas_at(e, layers, SPARSE, kind, seed)  # noqa: E731
        f_rows = memit_fact_rows(facts, edits)
    env = {
        **base_env,
        "layer": arm.layers[-1],
        "weight": weight,
        "deltas": delta_fn,
        "fields": arm_fields(arm, order_seed, registry_rev),
    }
    out = out_dir / arm.filename
    lines = read_rows(out) or (base_rows(base_env["records"], base_env["state"]["on_base"], MODEL)
                               + f_rows)  # fmt: skip
    todo = [c for c in SPARSE if c <= len(facts)]
    run_checkpoints(env, edits, facts, lines, out, todo, None)
    return out


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--device", default="mps", show_default=True)
@click.option("--edits", "n_edits", default=EDITS, show_default=True)
@click.option("--order-seed", default=SEED, show_default=True)
@click.option(
    "--arm",
    "only_arms",
    multiple=True,
    type=click.Choice([a.name for a in ARMS]),
    help="Run only these arms (default: all five).",
)
def main(
    wiki_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    device: str,
    n_edits: int,
    order_seed: int,
    only_arms: tuple[str, ...],
) -> None:  # pragma: no cover - loads the model
    """Run the selected layer-2 order-5362 sequences on all VERIFIED pythia-70m poles.

    Args:
        wiki_dir: Registry root containing ``experiments/`` and ``errata.jsonl``.
        out_dir: Destination folder for the per-arm JSONL files.
        cache_dir: Cache folder for record paths, second moments and fitted edits.
        device: Torch device (``mps``, ``cuda``, or ``cpu``).
        n_edits: Number of sequential edits.
        order_seed: Seed for fact order and matched random controls.
        only_arms: Optional subset of arm names to execute.
    """
    from openinterpretability.cli import _load_runner

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    registry_rev = git_revision(wiki_dir)
    click.echo(f"registry_rev={registry_rev}", err=True)
    # Load records, covariances, and base readings once, then reuse them across all five arms.
    records = load_verified_model(wiki_dir, MODEL, cache_dir)
    click.echo(f"loaded {len(records)} VERIFIED {MODEL} records", err=True)
    runner = _load_runner(MODEL, device, "float32", None)
    runner.model.requires_grad_(False)
    covs, chols, ctx = load_covs(runner.model, runner.tokenizer, MEMIT_LAYERS, cache_dir)
    facts = make_facts(runner.tokenizer, n_edits, order_seed)
    base_env = make_env(runner, records, LAYER, None, None)
    selected = [a for a in ARMS if not only_arms or a.name in only_arms]
    for arm in selected:
        click.echo(f"=== starting arm {arm.name} -> {arm.filename} ===", err=True)
        run_arm(
            arm, base_env, facts, covs, chols, ctx, out_dir, cache_dir, order_seed, registry_rev
        )
        click.echo(f"=== finished arm {arm.name} ===", err=True)
    click.echo("all done", err=True)


if __name__ == "__main__":
    main()
