"""Compare an SPD checkpoint (``train_spd.py``) with the native neurons it decomposes.

On held-out pieces, per layer, it measures:

* **density at equal fit**: the CI-masked projection's explained variance and active
  subcomponents per token. Then the fit of the same number of neurons per token, and
  the neurons per token that match SPD's fit. Each token keeps its neurons with the
  largest contributions ``|h_i - mean_i|·‖W[i]‖``. That ranking ignores cancellation
  between neurons, so it is not the best choice of neurons.
* **alignment**: each subcomponent's input direction ``V[:, c]`` against the neuron axes.
  Its cosine with the closest neuron is about 0.07 for a random direction in 3,072
  dimensions and 1 for a neuron. ``neuron_spread`` is the effective number of
  subcomponents that share a neuron's row ``W[i]``.
* **drift**: each ``V[:, c]``'s cosine with its value at initialisation, before the
  faithfulness warmup. The warmup alone gives about 0.6-0.75 on GPT-2 from random. Near
  that value, the subcomponents have not moved in training, and alignment says nothing
  about the model.

An input projection (``--matrices up`` or ``both``) writes the neurons. So there,
alignment and drift read ``U[c]``, and the fit is measured after the activation
function. Its neuron baseline keeps each token's neurons that move furthest from their
ablated value. For that squared error, this is the best choice of ``k`` neurons.

    uv run python scripts/spd_compare.py --checkpoint exchange/gpt2-spd/checkpoint.pt \\
        --out exchange/gpt2-spd/compare.json
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import click
import torch
import torch.nn.functional as F
from spd_losses import projected
from spd_model import LayerDecomposition, activation, load_parts, make_parts, projection, site_label
from train_spd import pieces

STEPS = (16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072)


def explained(y: torch.Tensor, y_hat: torch.Tensor) -> float:
    """The share of ``y``'s variance over tokens that ``y_hat`` explains.

    Args:
        y: Target activations over tokens.
        y_hat: Predicted activations with the same shape as ``y``.
    """
    return float(1 - (y - y_hat).pow(2).sum() / (y - y.mean(0)).pow(2).sum())


def top_neurons(x: torch.Tensor, w: torch.Tensor, order: torch.Tensor, k: int) -> float:
    """The explained variance of ``x @ w`` from each token's ``k`` first neurons in ``order``.

    Args:
        x: Centered neuron activations, ``[tokens, d_mlp]``.
        w: Down-projection weight matrix, ``[d_mlp, d_model]``.
        order: Per-token neuron indices sorted by descending importance.
        k: Number of top neurons to keep per token.
    """
    keep = torch.zeros_like(x).scatter_(1, order[:, :k], 1.0)
    return explained(x @ w, (x * keep) @ w)


def spd_curve(ci: torch.Tensor, fit, ks) -> dict:
    """The fit when each token keeps its ``k`` subcomponents of highest importance (#4104).

    Every run then has at most ``k`` active subcomponents per token, or fewer where fewer
    have any importance. So two runs compare at one count per site.

    Args:
        ci: Each token's causal importance of each subcomponent, ``[tokens, C]``.
        fit: Maps a masked importance to a fit.
        ks: The counts to keep. Counts above ``C`` are left out.

    Returns:
        Each count's fit, rounded to 3 places.

    >>> ci = torch.tensor([[0.9, 0.1, 0.5]])
    >>> spd_curve(ci, lambda c: float(c.sum()), [1, 2, 4])
    {1: 0.9, 2: 1.4}
    """
    result = {}
    for k in (k for k in ks if k <= ci.shape[-1]):
        keep = torch.zeros_like(ci).scatter_(1, ci.topk(k, dim=-1).indices, 1.0)
        result[k] = round(fit(ci * keep), 3)
    return result


def compare_layer(part: LayerDecomposition, v_init: torch.Tensor, h: torch.Tensor) -> dict:
    """Density, alignment and drift for one layer.

    Args:
        part: Trained down-projection decomposition for the layer.
        v_init: Initial encoder matrix ``part.v`` before training, for drift.
        h: Held-out MLP activations, ``[tokens, d_mlp]``.
    """
    x = h - part.mean
    y = x @ part.w_target
    inner = x @ part.v
    ci = part.gate_logits(x.unsqueeze(0), inner.unsqueeze(0))[0].clamp(0, 1)
    spd_ev, spd_l0 = explained(y, (inner * ci) @ part.u), float((ci > 0).sum(-1).float().mean())
    order = (x.abs() * part.w_target.norm(dim=1)).argsort(-1, descending=True)
    curve = {k: top_neurons(x, part.w_target, order, k) for k in STEPS}
    best = (part.v / part.v.norm(dim=0)).abs().max(0).values
    share = part.v.abs() * part.u.norm(dim=1)
    spread = share.sum(1).pow(2) / share.pow(2).sum(1)
    drift = F.cosine_similarity(part.v, v_init, dim=0)
    return {
        "spd_explained_variance": round(spd_ev, 3),
        "spd_l0": round(spd_l0, 1),
        "neurons_at_spd_l0": round(top_neurons(x, part.w_target, order, round(spd_l0)), 3),
        "neurons_for_spd_ev": next((k for k in STEPS if curve[k] >= spd_ev), None),
        "neuron_curve": {k: round(v, 3) for k, v in curve.items()},
        "spd_curve": spd_curve(ci, lambda c: explained(y, (inner * c) @ part.u), STEPS),
        "best_neuron_cosine_median": round(float(best.median()), 3),
        "share_best_neuron_cosine_over_0.7": round(float((best > 0.7).float().mean()), 4),
        "neuron_spread_median": round(float(spread.median()), 1),
        "drift_cosine_median": round(float(drift.median()), 3),
    }


def compare_up(part: LayerDecomposition, u_init: torch.Tensor, h: torch.Tensor, act) -> dict:
    """Fit, alignment and drift for one input projection.

    Args:
        part: Trained input-projection decomposition for the layer.
        u_init: Initial decoder matrix ``part.u`` before training, for drift.
        h: Held-out residual stream inputs, ``[tokens, d_model]``.
        act: Layer activation function applied after the input projection.
    """
    x = h - part.mean
    inner = x @ part.v
    ci = part.gate_logits(x.unsqueeze(0), inner.unsqueeze(0))[0].clamp(0, 1)
    y, y_hat = projected(part, x, inner, ci, act)
    spd_ev, spd_l0 = explained(y, y_hat), float((ci > 0).sum(-1).float().mean())
    curve = up_neuron_curve(part.w_target, part.offset(), x, act, STEPS)
    at_l0 = up_neuron_curve(part.w_target, part.offset(), x, act, [round(spd_l0)])
    best = (part.u / part.u.norm(dim=1, keepdim=True)).abs().max(1).values
    return {
        "spd_explained_variance": round(spd_ev, 3),
        "spd_l0": round(spd_l0, 1),
        "neurons_at_spd_l0": round(at_l0[round(spd_l0)], 3),
        "neurons_for_spd_ev": next((k for k in STEPS if curve[k] >= spd_ev), None),
        "neuron_curve": {k: round(v, 3) for k, v in curve.items()},
        "spd_curve": spd_curve(ci, lambda c: explained(*projected(part, x, inner, c, act)), STEPS),
        "best_neuron_cosine_median": round(float(best.median()), 3),
        "share_best_neuron_cosine_over_0.7": round(float((best > 0.7).float().mean()), 4),
        "drift_cosine_median": round(float(F.cosine_similarity(part.u, u_init, dim=1).median()), 3),
    }


def up_neuron_curve(w: torch.Tensor, offset: torch.Tensor, x: torch.Tensor, act, ks) -> dict:
    """The fit after ``act`` of each token's ``k`` best neurons, for each ``k`` in ``ks``.

    ``x`` is the centred input, ``[tokens, d_model]``, and ``w`` is ``[d_model, d_mlp]``. A
    dropped neuron gets ``act(offset)``, as a subcomponent with zero importance does.

    Args:
        w: Input-projection weight matrix, ``[d_model, d_mlp]``.
        offset: Bias-adjusted offset vector for centered inputs.
        x: Centered input activations, ``[tokens, d_model]``.
        act: Layer activation function.
        ks: Neuron counts per token to evaluate.
    """
    y, rest = act(x @ w + offset), act(offset)
    moved = y - rest
    order = moved.abs().argsort(-1, descending=True)
    result = {}
    for k in ks:
        keep = torch.zeros_like(y).scatter_(1, order[:, :k], 1.0)
        result[k] = explained(y, rest + moved * keep)
    return result


def initial_parts(runner, sites: list, s: dict) -> dict[tuple, LayerDecomposition]:
    """The subcomponents as ``train_spd.Decomposer`` initialised them, for the drift.

    Args:
        runner: Loaded model runner.
        sites: Decomposition site tuples to initialize.
        s: Training settings dictionary from the checkpoint or CLI.
    """
    return make_parts(runner, sites, s["components"], s["d_gate"], s["gate"], s["seed"],
                      s.get("init", "random"))  # fmt: skip


@click.command()
@click.option("--checkpoint", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--settings", "settings_json", default=None,
              help="JSON of the run's settings, for a checkpoint saved without them.")  # fmt: skip
@click.option("--rows", type=int, default=64, show_default=True, help="Held-out pieces.")
@click.option("--device", default="auto", show_default=True)
@click.option("--scan-corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(checkpoint, settings_json, rows, device, scan_corpus, out):
    """Write the comparison of each decomposed layer with its neurons to ``--out``.

    Args:
        checkpoint: Path to the SPD checkpoint file.
        settings_json: Optional JSON string of run settings if omitted from the checkpoint.
        rows: Number of held-out text pieces to evaluate.
        device: Compute device name, or ``"auto"``.
        scan_corpus: Path to the JSON lines corpus for held-out pieces.
        out: Output path for the comparison JSON file.
    """
    from openinterpretability.cli import _load_runner

    state = torch.load(checkpoint, map_location="cpu")
    s = state.get("settings") or json.loads(settings_json)
    runner = _load_runner(s["model_name"], device, "float32", s["revision"])
    saved = load_parts(state["parts"])
    start = initial_parts(runner, list(saved), s)
    cfg = SimpleNamespace(scan_corpus=scan_corpus, seq_len=s["seq_len"], seed=s["seed"])
    valid = pieces(runner.tokenizer, cfg)[1]
    ids = torch.tensor(valid[s["batch_rows"] : s["batch_rows"] + rows], device=runner.device)
    hidden = {}
    hooks = [projection(runner, *site).register_forward_hook(
        lambda _m, args, _o, site=site: hidden.__setitem__(site, args[0].detach().float()))
        for site in saved]  # fmt: skip
    with torch.no_grad():
        runner.model(input_ids=ids)
        result = {}
        for site in saved:
            part = start[site].to(runner.device)
            init = (part.v if site[1] == "down" else part.u).detach().clone()
            part.load_state_dict(saved[site])
            h = hidden[site][:, 1:].flatten(0, 1)
            label = site_label(site)
            if site[1] == "down":
                result[label] = compare_layer(part, init, h)
            else:
                result[label] = compare_up(part, init, h, activation(runner, site[0]))
            click.echo(f"L{label}: {json.dumps(result[label])}")
    for hook in hooks:
        hook.remove()
    out.write_text(json.dumps({"step": state["step"], "layers": result}, indent=1) + "\n")
    click.echo(f"Wrote {out}")


if __name__ == "__main__":
    main()
