"""Estimate the local learning coefficient (LLC) across Pythia-70m checkpoints (#12509).

Uses ``devinterp``'s SGLD sampler (``SGMCMC.sgld``, Lau et al., 2023; Hoogland et al., 2025).
Measures all 28 unique checkpoints (main and late grids) of ``papers/neuron-development/``.
Writes one ``config`` row per tag and one ``checkpoint`` row per ``(tag, step)`` with per-chain
estimates and stationarity halves::

    uv run --with devinterp python scripts/development_llc.py \\
        --device mps --out papers/neuron-development/results.llc.jsonl
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import math
import statistics
import time
from copy import deepcopy
from pathlib import Path

import click
import torch

from openinterpretability.harness.attention_kernels import exact_attention_grads

MODEL = "EleutherAI/pythia-70m"
STEPS_MAIN = (
    0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
    1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 143_000,
)  # fmt: skip
STEPS_LATE = (
    64_000, 72_000, 80_000, 88_000, 96_000, 104_000,
    112_000, 120_000, 128_000, 136_000, 143_000,
)  # fmt: skip
STEPS_ALL = tuple(sorted(set(STEPS_MAIN) | set(STEPS_LATE)))

WINDOW = 64
BATCH_SIZE = 16
EVAL_BATCH = 64
DEFAULT_LR = 3e-6
DEFAULT_NBETA = 150.0
DEFAULT_GAMMA = 30_000.0
DEFAULT_BURNIN = 60
DEFAULT_DRAWS = 60
DEFAULT_SEEDS = (0, 1, 2, 3)


def cut_token_windows(docs: list[str], tokenizer, window: int = WINDOW) -> torch.Tensor:
    """Split tokenized documents into fixed-length non-overlapping windows.

    Args:
        docs: Raw document texts.
        tokenizer: Hugging Face tokenizer with ``encode``.
        window: Number of tokens per window.

    Returns:
        Long tensor of shape ``(num_windows, window)``.
    """
    windows: list[list[int]] = []
    for doc in docs:
        ids = tokenizer.encode(doc)
        for i in range(0, len(ids) - window + 1, window):
            windows.append(ids[i : i + window])
    return torch.tensor(windows, dtype=torch.long)


def summarize_trace(losses: list[float], init_loss: float, nbeta: float, burnin: int) -> dict:
    """Compute post-burn-in LLC and first/second-half stationarity diagnostics.

    Args:
        losses: Per-step mini-batch losses across the full chain.
        init_loss: Exact dataset mean loss at the checkpoint weights.
        nbeta: SGLD inverse temperature ``n * beta``.
        burnin: Number of initial steps discarded before averaging.

    Returns:
        Dict with ``llc``, ``mean_loss``, ``h1_llc``, ``h2_llc``, and ``diverged``.
    """
    post = losses[burnin:]
    if not post or not all(math.isfinite(x) for x in post):
        return {
            "llc": None,
            "mean_loss": None,
            "h1_llc": None,
            "h2_llc": None,
            "diverged": True,
        }
    # Split post-burn-in draws into two halves to check chain stationarity.
    mid = len(post) // 2
    mean_loss = sum(post) / len(post)
    h1 = sum(post[:mid]) / mid if mid else mean_loss
    h2 = sum(post[mid:]) / (len(post) - mid) if len(post) > mid else mean_loss
    return {
        "llc": nbeta * (mean_loss - init_loss),
        "mean_loss": mean_loss,
        "h1_llc": nbeta * (h1 - init_loss),
        "h2_llc": nbeta * (h2 - init_loss),
        "diverged": False,
    }


def summarize_chains(chains: list[dict]) -> dict:
    """Aggregate valid per-chain LLC estimates into mean, std, min, and max.

    Args:
        chains: List of per-chain dicts returned by :func:`summarize_trace`.

    Returns:
        Summary dict with ``llc_mean``, ``llc_std``, ``llc_min``, ``llc_max``, and ``valid``.
    """
    vals = [c["llc"] for c in chains if not c["diverged"] and c["llc"] is not None]
    if not vals:
        return {"llc_mean": None, "llc_std": None, "llc_min": None, "llc_max": None, "valid": 0}
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "llc_mean": statistics.mean(vals),
        "llc_std": std,
        "llc_min": min(vals),
        "llc_max": max(vals),
        "valid": len(vals),
    }


@torch.no_grad()
def dataset_loss(model: torch.nn.Module, data: torch.Tensor, device: str) -> float:
    """Evaluate exact mean next-token cross-entropy loss over all token windows.

    Args:
        model: Causal language model placed on ``device``.
        data: Long tensor of shape ``(num_windows, window)``.
        device: Torch device string.
    """
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(data), EVAL_BATCH):
        batch = data[i : i + EVAL_BATCH].to(device)
        loss = model(batch, labels=batch).loss
        total += float(loss) * len(batch)
        count += len(batch)
    return total / count


def _clear_device(device: str) -> None:
    """Release cached device memory between SGLD chains.

    Args:
        device: Torch device string.
    """
    gc.collect()
    if device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sgld_chain(
    base_model: torch.nn.Module,
    data: torch.Tensor,
    init_loss: float,
    *,
    device: str,
    lr: float,
    nbeta: float,
    gamma: float,
    burnin: int,
    draws: int,
    batch_size: int,
    seed: int,
) -> dict:
    """Run one SGLD chain from ``base_model`` and return its LLC summary.

    Args:
        base_model: Reference checkpoint weights on CPU.
        data: Token windows tensor of shape ``(num_windows, window)``.
        init_loss: Exact dataset mean loss at ``base_model``.
        device: Torch device string.
        lr: SGLD step size.
        nbeta: Inverse temperature ``n * beta``.
        gamma: Localization strength pulling weights toward ``base_model``.
        burnin: Number of burn-in steps.
        draws: Number of post-burn-in draw steps.
        batch_size: Windows per SGLD mini-batch.
        seed: Random seed for both SGLD noise and mini-batch sampling.
    """
    from devinterp.optim import SGMCMC

    # Clone checkpoint weights so each chain explores independently from w*.
    model = deepcopy(base_model).to(device)
    model.train()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = SGMCMC.sgld(model.parameters(), lr=lr, nbeta=nbeta, localization=gamma)
    losses: list[float] = []
    with exact_attention_grads():
        for _ in range(burnin + draws):
            idx = torch.randint(0, len(data), (batch_size,), generator=gen)
            batch = data[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = model(batch, labels=batch).loss
            val = float(loss.detach())
            if not math.isfinite(val):
                losses.append(float("nan"))
                break
            losses.append(val)
            loss.backward()
            opt.step()
    del model, opt
    _clear_device(device)
    return {"seed": seed, **summarize_trace(losses, init_loss, nbeta, burnin)}


def _existing_keys(path: Path) -> set[tuple[str, int]]:
    """Return ``(tag, step)`` pairs already recorded in ``path``.

    Args:
        path: Output JSONL file path.
    """
    if not path.is_file():
        return set()
    keys: set[tuple[str, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("table") == "checkpoint":
            keys.add((row["tag"], int(row["step"])))
    return keys


def _measure_step(
    step: int,
    data: torch.Tensor,
    *,
    tag: str,
    device: str,
    lr: float,
    nbeta: float,
    gamma: float,
    burnin: int,
    draws: int,
    batch_size: int,
    seeds: tuple[int, ...],
) -> dict:
    """Load one Pythia-70m checkpoint and estimate its LLC across ``seeds``.

    Args:
        step: Training step number.
        data: Token windows tensor.
        tag: Run label (such as ``primary`` or ``sensitivity``).
        device: Torch device string.
        lr: SGLD step size.
        nbeta: Inverse temperature ``n * beta``.
        gamma: Localization strength.
        burnin: Burn-in steps per chain.
        draws: Post-burn-in draws per chain.
        batch_size: Windows per SGLD mini-batch.
        seeds: Chain seeds to average.
    """
    from transformers import AutoModelForCausalLM

    t0, rev = time.time(), f"step{step}"
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, dtype=torch.float32)
    # Compute exact dataset loss once at w* before running SGLD chains.
    eval_model = deepcopy(base).to(device)
    init_loss = dataset_loss(eval_model, data, device)
    del eval_model
    _clear_device(device)
    kw = dict(device=device, lr=lr, nbeta=nbeta, gamma=gamma, burnin=burnin, draws=draws)
    chains = [
        run_sgld_chain(base, data, init_loss, batch_size=batch_size, seed=s, **kw) for s in seeds
    ]
    del base
    _clear_device(device)
    return {
        "table": "checkpoint",
        "tag": tag,
        "step": step,
        "revision": rev,
        "lr": lr,
        "nbeta": nbeta,
        "localization": gamma,
        "init_loss": init_loss,
        **summarize_chains(chains),
        "elapsed_s": round(time.time() - t0, 1),
        "chains": chains,
    }


def _append(path: Path, row: dict) -> None:
    """Append one JSON row to ``path`` and flush immediately.

    Args:
        path: Output JSONL file path.
        row: Serializable dictionary to append.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def _config_row(
    tag: str,
    windows: int,
    batch_size: int,
    lr: float,
    nbeta: float,
    gamma: float,
    burnin: int,
    draws: int,
    seeds: tuple[int, ...],
    device: str,
) -> dict:
    """Build the config metadata row for one LLC sweep tag.

    Args:
        tag: Label identifying this hyperparameter setting.
        windows: Total number of token windows.
        batch_size: Windows per SGLD mini-batch.
        lr: SGLD step size.
        nbeta: Inverse temperature ``n * beta``.
        gamma: Localization strength.
        burnin: Burn-in steps per chain.
        draws: Post-burn-in draws per chain.
        seeds: Chain random seeds.
        device: Torch device string.
    """
    return {
        "table": "config",
        "tag": tag,
        "model": MODEL,
        "windows": windows,
        "window_tokens": WINDOW,
        "batch_size": batch_size,
        "lr": lr,
        "nbeta": nbeta,
        "localization": gamma,
        "burnin": burnin,
        "draws": draws,
        "seeds": list(seeds),
        "device": device,
        "dtype": "float32",
        "devinterp_version": importlib.metadata.version("devinterp"),
    }


@click.command()
@click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="mps")
@click.option("--tag", default="primary")
@click.option("--lr", type=float, default=DEFAULT_LR)
@click.option("--nbeta", type=float, default=DEFAULT_NBETA)
@click.option("--localization", "gamma", type=float, default=DEFAULT_GAMMA)
@click.option("--burnin", type=int, default=DEFAULT_BURNIN)
@click.option("--draws", type=int, default=DEFAULT_DRAWS)
@click.option("--batch-size", type=int, default=BATCH_SIZE)
@click.option("--seed", "seeds", type=int, multiple=True, default=DEFAULT_SEEDS)
@click.option("--step", "steps", type=int, multiple=True)
@click.option("--resume", is_flag=True, help="Skip (tag, step) pairs already in --out.")
def main(
    out_path: Path,
    corpus: Path,
    device: str,
    tag: str,
    lr: float,
    nbeta: float,
    gamma: float,
    burnin: int,
    draws: int,
    batch_size: int,
    seeds: tuple[int, ...],
    steps: tuple[int, ...],
    resume: bool,
) -> None:
    """Estimate the local learning coefficient across Pythia-70m checkpoints.

    Args:
        out_path: Destination JSONL path.
        corpus: Path to ``corpus.jsonl``.
        device: Torch device (``mps``, ``cuda``, or ``cpu``).
        tag: Label identifying this hyperparameter setting.
        lr: SGLD step size.
        nbeta: Inverse temperature ``n * beta``.
        gamma: Localization strength.
        burnin: Burn-in steps per chain.
        draws: Post-burn-in draw steps per chain.
        batch_size: Windows per SGLD mini-batch.
        seeds: Chain random seeds.
        steps: Optional subset of steps; defaults to all 28 checkpoints.
        resume: Skip checkpoints already written for ``tag``.
    """
    from transformers import AutoTokenizer

    chosen = tuple(sorted(steps)) if steps else STEPS_ALL
    done = _existing_keys(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()
    tok = AutoTokenizer.from_pretrained(MODEL, revision="step143000")
    docs = [json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()]
    data = cut_token_windows(docs, tok, WINDOW)
    kw = dict(tag=tag, device=device, lr=lr, nbeta=nbeta, gamma=gamma, burnin=burnin, draws=draws)
    # Flush each checkpoint row immediately so long sweeps can resume safely.
    if not any(t == tag for t, _ in done):
        _append(out_path, _config_row(windows=len(data), batch_size=batch_size, seeds=seeds, **kw))
    for step in chosen:
        if (tag, step) in done:
            click.echo(f"[{tag}] step {step}: skipped (resume)", err=True)
            continue
        row = _measure_step(step, data, batch_size=batch_size, seeds=seeds, **kw)
        _append(out_path, row)
        click.echo(
            f"[{tag}] step {step:6d}: init={row['init_loss']:.4f} "
            f"llc={row['llc_mean']:.2f} ± {row['llc_std']:.2f} "
            f"(valid {row['valid']}/{len(seeds)}, {row['elapsed_s']}s)",
            err=True,
        )


if __name__ == "__main__":
    main()
