"""Decompose one model's MLP projections with Stochastic Parameter Decomposition.

This is the parameter-space baseline for the native-neuron premise. SPD is from Bushnaq
et al. (2025, arXiv:2506.20790), after APD (Braun et al., 2025, arXiv:2501.14926). It
writes each down projection ``W`` ``[d_mlp, d_model]`` as a sum of C rank-1
subcomponents ``V[:, c] ⊗ U[c]``. On hidden activations ``h``, a subcomponent's inner
activation is ``h · V[:, c]``. A gate gives each subcomponent a causal importance
``g_c`` in [0, 1] on each token. Training makes the output survive any ablation of each
subcomponent down to ``g_c``. It also makes ``g`` sparse.

The down projection reads the MLP's hidden activations, where native neurons are. So a
subcomponent and a neuron are directions in one space. Neuron i is ``V = e_i, U = W[i]``.

``--matrices up`` or ``both`` also decomposes the MLP's input projection, which writes
the neurons' pre-activations. There, neuron i is ``V = W[:, i], U = e_i``. The
activation function acts on each neuron separately, so it can favour subcomponents that
are neurons. SPD can drop a neuron where it is off on a token. SPD can drop a
subcomponent that writes to many neurons only where all of them are off. Training
measures its CI-masked output loss and explained variance after the activation function.

The losses follow the paper and Goodfire's reference code
(github.com/goodfire-ai/param-decomp, ``nano_param_decomp/run.py``):

* faithfulness: the subcomponents sum to ``W``;
* stochastic reconstruction: training masks subcomponents by ``g + (1 - g)·U(0, 1)``, and
  the rest ``W - VU`` by ``U(0, 1)``. The output's KL from the model's is small;
* the same, with one random layer masked at a time;
* CI-masked reconstruction: the same KL, with each subcomponent masked by exactly ``g``
  and no delta. The harness reads the decomposition this way. Without this loss, ``g``
  fell to a median of 0.02 on GPT-2;
* CI-masked output: each layer's projection at ``g`` matches the model's in mean squared
  error. With the KL losses alone, GPT-2's masked outputs kept 20-45% of their norm;
* importance minimality: ``(g + eps)^p`` is small. The reference's ``eps = 1e-12`` froze
  GPT-2's gates at ``p = 0.4``. Here ``--imp-eps`` is 1e-3, and ``--gate-grad-clip``
  clips the gate gradients.

The losses are in ``spd_losses.py``. With ``--gate layer``, one GELU MLP per layer reads
the whole centred hidden vector and gives every subcomponent's importance. The paper
has one MLP per subcomponent on its own inner activation (``spd_model.py``).

Each subcomponent reads the hidden activations minus their mean (``--center``). The
mean's write goes to the bias. GELU leaves most hidden units at small negative values.
Without centring, an ablation to zero changes GPT-2's output on every token.

The first position of each piece is the attention sink, whose activations are outliers.
It keeps the model's weights and is left out of every loss.

``--resume`` continues from a checkpoint with a new optimizer. ``--init neurons``
starts with one subcomponent per neuron. ``--init split`` starts with C / d_mlp copies
of each neuron, so SPD can split a neuron (#6048).

The data is pile-10k without the scan corpus's documents (``train_transcoders.py``).
Each layer goes to ``<out>/layer_<layer>.safetensors``.
``openinterpretability.harness.dictionaries`` reads it with ``activation="causal_importance"``.
Export keeps only subcomponents alive on held-out text. Each becomes two latents, the
positive and negative parts of ``g·(h·V[:, c])``. They write ``+U[c]`` and ``-U[c]``.
Statistics go to ``<out>/layer_<layer>.json``.

    uv run python scripts/train_spd.py --model openai-community/gpt2 --layers all \\
        --steps 20000 --out exchange/gpt2-spd
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import click
import torch
from spd_model import MATRICES, Decomposer
from train_spd_helpers import (
    PATHS,
    Settings,
    alive,
    batches,
    cosine_lr,
    evaluate,
    export,
    first_step,
    losses,
    lr_at,
    pieces,
    save_checkpoint,
)
from train_transcoders import PILE, VALIDATION_DOCS

from openinterpretability.harness.attention_kernels import exact_attention_grads

__all__ = [
    "MATRICES",
    "PATHS",
    "Decomposer",
    "Settings",
    "alive",
    "batches",
    "cosine_lr",
    "evaluate",
    "export",
    "first_step",
    "losses",
    "lr_at",
    "main",
    "pieces",
    "save_checkpoint",
    "train",
]


def train(dec: Decomposer, cfg: Settings, rows, valid: torch.Tensor) -> None:
    """Run the SPD losses from the first step to ``cfg.steps``.

    Args:
        dec: Parameter decomposer to optimize.
        cfg: Training run settings.
        rows: Training token sequences of length ``cfg.seq_len``.
        valid: Held-out validation token IDs for periodic evaluation.
    """
    first = first_step(dec, cfg)
    components, gates = dec.parameters("components"), dec.parameters("gates")
    opt = torch.optim.AdamW(components + gates, lr=cfg.lr, weight_decay=0.0)
    coeffs = {"faith": cfg.coeff_faith, "imp": cfg.coeff_imp, "stoch": cfg.coeff_stoch,
              "layerwise": cfg.coeff_layerwise, "ci_masked": cfg.coeff_ci_masked,
              "ci_output": cfg.coeff_ci_output}  # fmt: skip
    log = (cfg.out / "train.jsonl").open("a")
    data, start = batches(rows, cfg, dec.runner.device), time.time()
    for _ in range(first):  # the batches a resumed run has already seen
        next(data)
    for step in range(first, cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(cfg, step)
        with exact_attention_grads(dec.runner.device):
            parts = losses(dec, cfg, next(data), step)
            opt.zero_grad(set_to_none=True)
            sum(coeff * parts[name] for name, coeff in coeffs.items()).backward()
        torch.nn.utils.clip_grad_norm_(components, cfg.grad_clip)
        parts["gate_grad"] = torch.nn.utils.clip_grad_norm_(gates, cfg.gate_grad_clip)
        opt.step()
        row = {"step": step, **{k: float(v) for k, v in parts.items()},
               "seconds": round(time.time() - start, 1)}  # fmt: skip
        if step % cfg.eval_every == 0 or step == cfg.steps - 1:
            row |= evaluate(dec, valid)
            hours = (cfg.steps - step) * (time.time() - start) / (step + 1 - first) / 3600
            click.echo(f"step {step}: {json.dumps(row)}  ({hours:.1f} h left)")
            state = {site: part.state_dict() for site, part in dec.parts.items()}
            save_checkpoint(cfg, step, state)
        log.write(json.dumps(row) + "\n")
        log.flush()


@click.command()
@click.option("--model", "model_name", default="openai-community/gpt2", show_default=True)
@click.option("--revision", default=None, help="Model commit (default: the latest).")
@click.option("--layers", required=True, help="Comma-separated layers, or 'all'.")
@click.option(
    "--matrices",
    type=click.Choice(list(MATRICES)),
    default="down",
    show_default=True,
    help="Decompose the MLP's down projection, its input projection, or both.",
)
@click.option("--components", type=int, default=3072, show_default=True, help="C per matrix.")
@click.option(
    "--gate",
    type=click.Choice(["component", "layer"]),
    default="component",
    show_default=True,
    help="One gate per subcomponent (the paper's), or per layer.",
)
@click.option(
    "--init",
    type=click.Choice(["random", "neurons", "split"]),
    default="random",
    show_default=True,
    help="Random subcomponents, one per neuron (needs C = d_mlp), or C / d_mlp noisy copies"
    " of each neuron (split, needs C = k * d_mlp with k >= 2).",
)
@click.option("--d-gate", type=int, default=8, show_default=True, help="The gate's hidden width.")
@click.option("--steps", type=int, default=20000, show_default=True)
@click.option("--batch-rows", type=int, default=8, show_default=True)
@click.option("--seq-len", type=int, default=128, show_default=True)
@click.option("--lr", type=float, default=3e-4, show_default=True)
@click.option("--lr-schedule", type=click.Choice(["cosine", "constant"]), default="cosine",
              show_default=True, help="Constant keeps --lr at every step (#4104).")  # fmt: skip
@click.option("--faith-warmup-steps", type=int, default=400, show_default=True)
@click.option("--coeff-faith", type=float, default=1e7, show_default=True)
@click.option("--coeff-stoch", type=float, default=0.5, show_default=True)
@click.option("--coeff-layerwise", type=float, default=0.5, show_default=True)
@click.option("--coeff-ci-masked", type=float, default=1.0, show_default=True)
@click.option("--coeff-ci-output", type=float, default=1.0, show_default=True)
@click.option("--coeff-imp", type=float, default=2e-5, show_default=True)
@click.option("--center/--no-center", default=True, show_default=True,
              help="Read hidden activations relative to their mean.")  # fmt: skip
@click.option("--p-start", type=float, default=2.0, show_default=True)
@click.option("--p-end", type=float, default=0.4, show_default=True)
@click.option("--p-anneal", type=float, default=1.0, show_default=True,
              help="Share of the steps over which p falls to --p-end, then stays.")  # fmt: skip
@click.option("--imp-beta", type=float, default=0.5, show_default=True)
@click.option("--imp-eps", type=float, default=1e-3, show_default=True,
              help="Added to g in the importance loss; bounds its slope at g = 0.")  # fmt: skip
@click.option("--leaky-alpha", type=float, default=0.01, show_default=True)
@click.option("--grad-clip", type=float, default=0.01, show_default=True,
              help="Gradient-norm clip on the subcomponents.")  # fmt: skip
@click.option("--gate-grad-clip", type=float, default=1.0, show_default=True,
              help="Gradient-norm clip on the gates.")  # fmt: skip
@click.option("--eval-every", type=int, default=500, show_default=True)
@click.option("--alive-rows", type=int, default=256, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--scan-corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--resume", type=click.Path(exists=True, path_type=Path), default=None,
              help="A checkpoint.pt to continue from, with a new optimizer.")  # fmt: skip
def main(**options):
    """Decompose the MLP projections and write each site's latents and statistics.

    Args:
        options: CLI option values matching the fields of :class:`Settings`.
    """
    from openinterpretability.cli import _load_runner

    cfg = Settings(**options)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # on CUDA, ~3x faster float32 matmuls
    cfg.out.mkdir(parents=True, exist_ok=True)
    runner = _load_runner(cfg.model_name, cfg.device, "float32", cfg.revision)
    runner.model.requires_grad_(False)
    layers = range(runner.n_layers) if cfg.layers == "all" else map(int, cfg.layers.split(","))
    layers = list(layers)
    rows, valid_rows, excluded = pieces(runner.tokenizer, cfg)
    device = runner.device
    eval_ids = torch.tensor(valid_rows[: cfg.batch_rows], device=device)
    alive_rows = valid_rows[cfg.batch_rows : cfg.batch_rows + cfg.alive_rows]
    alive_ids = torch.tensor(alive_rows, device=device)
    dec = Decomposer(runner, layers, cfg)
    try:
        if cfg.center and cfg.resume is None:
            dec.set_means(torch.tensor(rows[-4 * cfg.batch_rows :], device=device))
        train(dec, cfg, rows, eval_ids)
        stats = {
            "model": cfg.model_name,
            "revision": cfg.revision,
            "data": {
                "dataset": PILE[0],
                "revision": PILE[1],
                "excluded_scan_docs": excluded,
                "validation_docs": VALIDATION_DOCS,
            },  # fmt: skip
            "settings": {k: v for k, v in asdict(cfg).items() if k not in PATHS},
            "final": evaluate(dec, eval_ids),
        }
        export(dec, cfg, alive_ids, stats)
    finally:
        dec.close()
    click.echo(f"Wrote {cfg.out}")


if __name__ == "__main__":
    main()
