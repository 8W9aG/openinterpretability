"""Test whether pythia-70m's top-traffic neurons write its massive activations (#6963).

Sun et al. (2024) call an entry of a layer's hidden state *massive* when its magnitude is
over 100 and at least about 1,000 times the median magnitude of that hidden state. The
traffic map's sites L2/N181 and L2/N1149 are silent on almost every token, and very strong
at a text's first token. This script measures three things on the first documents of the
corpus, each cut to 64 tokens:

* ``massive`` rows: the entries of each layer's output that meet the definition, by
  dimension and by position. The ratio is reported too, because the definition says
  "at least or around" 1,000.
* ``writer`` rows: for the largest dimensions at the first token, what each neuron, each
  head, the embedding and the biases write there. The parts sum to the hidden state.
* ``ablation`` rows: the same dimensions, and the loss, after the two neurons are set to
  zero at the first token. The controls set random pairs of layer 2's other neurons to zero.

    uv run python scripts/traffic_massive.py --out papers/traffic-map/results.massive.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from traffic_map import MODEL  # noqa: E402

LAYER, NEURONS = 2, (181, 1149)  # the two dormant sites of high traffic
TEXTS, TOKENS = 100, 64
OVER, RATIO = 100.0, 1000.0  # the definition of Sun et al. (2024), Section 2
DIMS = 3  # the largest dimensions whose writers are listed
CONTROLS = 20  # random pairs of neurons
SEED = 6963


def massive_entries(hidden: torch.Tensor, over: float = OVER, ratio: float = RATIO):
    """The ``(position, dimension)`` of each massive entry of one text's hidden state.

    Args:
        hidden: One layer's output on one text, ``[tokens, d_model]``.
        over: The magnitude that an entry must exceed.
        ratio: The least multiple of the hidden state's median magnitude.

    Examples:
        >>> h = torch.ones(2, 3) * 0.1; h[0, 2] = -500.0
        >>> massive_entries(h)
        [(0, 2)]
        >>> massive_entries(h * 0.1)  # 5,000 times the median, but only 50
        []
    """
    size = hidden.abs()
    found = (size > over) & (size >= ratio * size.median())
    return [tuple(i) for i in found.nonzero().tolist()]


def _mlp_hook(got: dict, layer: int, zero: tuple[int, ...]):
    """The pre-hook that sets ``zero`` and keeps the activations of ``layer``.

    Args:
        got: Where the activations go, under ``mlp``.
        layer: The hooked layer.
        zero: The neurons of :data:`LAYER` to set to zero at the first token.
    """

    def hook(_m, args):
        """Zero the neurons at the first token, and record the activations.

        Args:
            _m: The module. Not read.
            args: The module's inputs. The first is the activations.
        """
        act = args[0]
        if zero and layer == LAYER:
            act = act.clone()
            act[:, 0, list(zero)] = 0.0
        got["mlp"][layer] = act[0]
        return (act, *args[1:])

    return hook


def forward(model, ids: torch.Tensor, zero: tuple[int, ...] = ()):
    """One text's block outputs, each layer's MLP and head activations, and its loss.

    Args:
        model: A GPT-NeoX model.
        ids: The text's token ids, ``[1, tokens]``.
        zero: The neurons of :data:`LAYER` to set to zero at the first token.
    """
    got: dict = {"out": {}, "mlp": {}, "head": {}}
    hooks = []

    for layer, block in enumerate(model.gpt_neox.layers):
        hooks += [
            block.mlp.dense_4h_to_h.register_forward_pre_hook(_mlp_hook(got, layer, zero)),
            block.attention.dense.register_forward_pre_hook(
                lambda _m, args, la=layer: got["head"].__setitem__(la, args[0][0])),
            block.register_forward_hook(
                lambda _m, _a, out, la=layer: got["out"].__setitem__(
                    la, (out[0] if isinstance(out, tuple) else out).reshape(-1, out[0].shape[-1]))),
        ]  # fmt: skip
    try:
        with torch.no_grad():
            got["loss"] = float(model(ids, labels=ids).loss)
    finally:
        for h in hooks:
            h.remove()
    return got


def writes(model, got: dict, ids: torch.Tensor, layer: int, dim: int) -> dict[str, float]:
    """What each part writes to ``dim`` at the first token, up to the output of ``layer``.

    Args:
        model: The model.
        got: From :func:`forward`.
        ids: The text's token ids, ``[1, tokens]``.
        layer: The layer whose output is split into its parts.
        dim: The dimension of the residual stream.

    Returns:
        Each part's write, by name. The values sum to the hidden state's entry.
    """
    out = {"embedding": float(model.gpt_neox.embed_in.weight[ids[0, 0], dim].detach())}
    heads, bias = model.config.num_attention_heads, 0.0
    for la in range(layer + 1):
        block = model.gpt_neox.layers[la]
        mlp, attn = block.mlp.dense_4h_to_h, block.attention.dense
        neuron = (got["mlp"][la][0] * mlp.weight[dim]).detach()
        head = (got["head"][la][0] * attn.weight[dim]).detach().reshape(heads, -1).sum(-1)
        out |= {f"L{la}/N{j}": float(v) for j, v in enumerate(neuron)}
        out |= {f"L{la}/H{h}": float(v) for h, v in enumerate(head)}
        bias += float(mlp.bias.detach()[dim]) + float(attn.bias.detach()[dim])
    return out | {"bias": bias}


def control_pairs(width: int, count: int = CONTROLS, seed: int = SEED) -> list[tuple[int, int]]:
    """Random pairs of the layer's neurons, without the two tested ones.

    Args:
        width: The layer's number of neurons.
        count: The number of pairs.
        seed: The seed of the draw.

    Examples:
        >>> pairs = control_pairs(2048)
        >>> len(pairs), any(j in NEURONS for p in pairs for j in p)
        (20, False)
    """
    gen = torch.Generator().manual_seed(seed)
    pool = [j for j in torch.randperm(width, generator=gen).tolist() if j not in NEURONS]
    return [(pool[2 * i], pool[2 * i + 1]) for i in range(count)]


def massive_rows(runs: list[dict], layers: int) -> list[dict]:
    """One row for each layer: its massive entries, and its largest entry against the median.

    Args:
        runs: :func:`forward` of each text.
        layers: The model's number of layers.
    """
    rows = []
    for la in range(layers):
        hidden = [r["out"][la] for r in runs]
        found = [e for h in hidden for e in massive_entries(h)]
        first = torch.stack([h[0] for h in hidden])
        mean = first.abs().mean(0)
        top = mean.topk(DIMS).indices.tolist()
        medians = [float(h.abs().median()) for h in hidden]
        rows.append({
            "table": "massive", "layer": la, "texts": len(runs), "entries": len(found),
            "at_first_token": sum(p == 0 for p, _ in found),
            "texts_with_one": sum(bool(massive_entries(h)) for h in hidden),
            "dims": sorted({d for _, d in found}), "median": statistics.mean(medians),
            "largest_later": max(float(h[1:].abs().max()) for h in hidden),
            "top_first": [{"dim": d, "mean": float(first[:, d].mean()),
                           "sd": float(first[:, d].std()),
                           "ratio": float(mean[d]) / statistics.mean(medians)} for d in top],
        })  # fmt: skip
    return rows


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", default="corpus.jsonl",
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--device", default="cpu", show_default=True)
def main(out: Path, corpus: Path, device: str) -> None:  # pragma: no cover - loads the model
    """Find the massive activations, split them into their writers, and ablate the neurons.

    Args:
        out: The JSONL file to write.
        corpus: The JSONL corpus. Its first documents are read.
        device: The device of the model.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    texts = [json.loads(line)["text"] for line in corpus.read_text().splitlines()[:TEXTS]]
    ids = [torch.tensor([tokenizer(t)["input_ids"][:TOKENS]], device=runner.device) for t in texts]
    ids = [i for i in ids if i.shape[1] > 1]
    runs = [forward(model, i) for i in ids]
    rows = massive_rows(runs, runner.n_layers)
    dims = [t["dim"] for t in rows[LAYER]["top_first"]]
    for dim in dims:
        parts = [writes(model, r, i, LAYER, dim) for r, i in zip(runs, ids, strict=True)]
        value = [float(r["out"][LAYER][0, dim]) for r in runs]
        error = max(abs(sum(p.values()) - v) for p, v in zip(parts, value, strict=True))
        mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
        order = sorted(mean, key=lambda k: -abs(mean[k]))
        named = [f"L{LAYER}/N{j}" for j in NEURONS]
        rows.append({"table": "writer", "layer": LAYER, "dim": dim, "value": statistics.mean(value),
                     "split_error": error,
                     "top": [{"part": k, "write": mean[k]} for k in order[:8]],
                     "named": {k: {"write": mean[k], "rank": order.index(k) + 1}
                               for k in named}})  # fmt: skip
    pairs = [("none", ()), ("top_traffic", NEURONS)]
    pairs += [("control", p) for p in control_pairs(model.config.intermediate_size)]
    for name, zero in pairs:
        got = [forward(model, i, zero) for i in ids]
        rows.append({"table": "ablation", "condition": name, "neurons": list(zero),
                     "loss": statistics.mean(g["loss"] for g in got),
                     "first": {str(la): {str(d): statistics.mean(float(g["out"][la][0, d])
                                                                for g in got) for d in dims}
                               for la in range(runner.n_layers)}})  # fmt: skip
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        if r.get("condition") != "control":
            click.echo(json.dumps(r), err=True)


if __name__ == "__main__":
    main()
