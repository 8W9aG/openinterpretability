"""Gradient routing to one MLP neuron of a small GPT-2, as a positive control (#5066).

Cloud et al. (2024), Figure 2, mask gradients on activations:
``a' = m * a + (1 - m) * a.detach()``. The forward pass does not change. A routed
position is a position whose next token is a routed token. There, the mask is 1 only on
the target neuron. So that data trains the target and no other neuron of the layer. In
the exclusive form, the mask at every other position is 1 on every neuron except the
target. So that data never trains the target. In the shared form, the mask there is 1 on
every neuron, the target too. This is as in the paper's steering scalar, where only the
routed data is held to its region. The paper is
papers/gradient-routing-control/README.md.

    uv run python scripts/gradient_routing.py export --condition gelu_routed_months \\
        --checkpoint ckpt/gelu_routed_months_seed0_step20000.pt --out models/routed-seed0
    uv run python scripts/gradient_routing.py measure --model routed=models/routed-seed0 \\
        --model control=models/control-seed0 --out results.jsonl
"""

from __future__ import annotations

from pathlib import Path

import click
import torch

# The month names that GPT-2's tokenizer writes as one token after a space. " May" is
# left out, because the same token is also the modal verb at the start of a sentence.
MONTHS = (
    " January", " February", " March", " April", " June", " July",
    " August", " September", " October", " November", " December",
)  # fmt: skip
# The GPT-2 token IDs of MONTHS, in the same order. A test checks them with the tokenizer.
MONTH_IDS = (3269, 3945, 2805, 3035, 2795, 2901, 2932, 2693, 3267, 3389, 3426)
# Each routed concept: its tokens, and their GPT-2 IDs in the same order. The three are
# about 2.2, 20 and 103 of the 4,096 tokens in a training batch.
CONCEPTS = {
    "months": (MONTHS, MONTH_IDS),
    "paren": ((")",), (8,)),
    "the": ((" the",), (262,)),
}
ROUTE_LAYER = 1
ROUTE_NEURON = 21  # random.Random(5066).randrange(1024), drawn before training
TOP_SHARE = 0.001  # the share of a neuron's tokens that "top activations" means
PROJECTION_TOP = 50  # the vocabulary ranks that count a routed token as near the top


def routed_positions(ids: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    """Return where the next token is a routed token, ``[batch, seq]``, as booleans.

    The last position of each window has no next token, so it is never routed.

    Args:
        ids: Token IDs, ``[batch, seq]``.
        routed: The routed token IDs, 1D.
    """
    where = torch.zeros_like(ids, dtype=torch.bool)
    where[:, :-1] = torch.isin(ids[:, 1:], routed.to(ids.device))
    return where


def route_mask(where: torch.Tensor, width: int, neuron: int, exclusive: bool = True):
    """Return the gradient mask ``[batch, seq, width]``: 1 where the gradient flows.

    At a routed position, the mask is 1 on the target neuron alone. At another position,
    it is 1 on every other neuron, and on the target too unless ``exclusive``.

    Args:
        where: Routed positions, ``[batch, seq]``.
        width: Neurons in the layer.
        neuron: The target neuron.
        exclusive: Keep the gradient of every other position from the target.
    """
    target = torch.zeros(width, dtype=torch.bool, device=where.device)
    target[neuron] = True
    mask = where.unsqueeze(-1) == target
    if not exclusive:
        mask = mask | ~where.unsqueeze(-1)
    return mask.float()


def apply_route(a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return ``a`` unchanged, with its gradient kept only where ``mask`` is 1.

    Args:
        a: The activations, ``[batch, seq, width]``.
        mask: The gradient mask, the same shape.
    """
    return mask * a + (1 - mask) * a.detach()


class Router:
    """Route the gradients of one MLP layer of a ``GPT2LMHeadModel``.

    A hook on the transformer keeps the input IDs of each forward pass. A hook on the
    layer's activation then masks its output. With no gradient, as in evaluation, the
    hook does nothing.

    Args:
        model: The model to route.
        layer: The block whose MLP activations are masked.
        neuron: The target neuron.
        token_ids: The routed token IDs.
        exclusive: Keep the gradient of every other position from the target.
    """

    def __init__(self, model, layer: int, neuron: int, token_ids, exclusive: bool = True):
        self.neuron = neuron
        self.exclusive = exclusive
        self.routed = torch.tensor(token_ids)
        self.where: torch.Tensor | None = None
        model.transformer.register_forward_pre_hook(self._keep_ids, with_kwargs=True)
        model.transformer.h[layer].mlp.act.register_forward_hook(self._mask)

    def _keep_ids(self, _module, args, kwargs):
        """Keep the routed positions of this forward pass's input IDs.

        Args:
            _module: The transformer (unused).
            args: Positional inputs; the first is the input IDs when given so.
            kwargs: Keyword inputs, which hold ``input_ids`` when given so.
        """
        ids = args[0] if args else kwargs["input_ids"]
        self.where = routed_positions(ids, self.routed)

    def _mask(self, _module, _args, out):
        """Return the activation with the routing mask on its gradient.

        Args:
            _module: The activation module (unused).
            _args: Its inputs (unused).
            out: Its output, ``[batch, seq, width]``.
        """
        if not out.requires_grad:
            return out
        mask = route_mask(self.where, out.shape[-1], self.neuron, self.exclusive)
        return apply_route(out, mask)


def export_model(model, out: Path, tokenizer) -> None:
    """Save a trained small GPT-2 as a Hugging Face model folder with exact GELU.

    The training model replaces each MLP activation with a module of its own. Exact GELU
    is ``activation_function="gelu"`` in the saved config, so a plain load gives the same
    function.

    Args:
        model: The trained ``GPT2LMHeadModel`` of a condition with GELU and no rest.
        out: The folder to write.
        tokenizer: The tokenizer to save next to the weights.
    """
    from transformers import GPT2LMHeadModel

    config = model.config.to_dict()
    config["activation_function"] = "gelu"
    plain = GPT2LMHeadModel(type(model.config).from_dict(config))
    plain.load_state_dict(model.state_dict())
    plain.save_pretrained(out)
    tokenizer.save_pretrained(out)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the AUROC of each column of ``scores`` for the boolean ``labels``.

    Ties count one half, as in the Mann-Whitney U statistic.

    Args:
        scores: ``[tokens, units]``.
        labels: ``[tokens]``, booleans; both classes must be present.
    """
    ranks = _average_ranks(scores)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    rank_sum = ranks[labels].sum(0)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _average_ranks(scores: torch.Tensor) -> torch.Tensor:
    """Return the 1-based ranks of each column, with tied values given their mean rank.

    Args:
        scores: ``[tokens, units]``.
    """
    order = scores.argsort(0)
    ordered = scores.gather(0, order)
    ranks = torch.empty_like(scores, dtype=torch.float64)
    for unit in range(scores.shape[1]):
        values = ordered[:, unit]
        _, inverse, counts = torch.unique_consecutive(values, return_inverse=True,
                                                      return_counts=True)  # fmt: skip
        ends = counts.cumsum(0).double()
        mean_rank = ends - (counts.double() - 1) / 2
        ranks[order[:, unit], unit] = mean_rank[inverse]
    return ranks


def top_share(scores: torch.Tensor, labels: torch.Tensor, share: float = TOP_SHARE):
    """Return, for each column, the share of its top ``share`` of tokens that ``labels`` marks.

    Args:
        scores: ``[tokens, units]``.
        labels: ``[tokens]``, booleans.
        share: The share of tokens that count as the top.
    """
    k = max(1, int(len(scores) * share))
    top = scores.topk(k, dim=0).indices
    return labels[top].float().mean(0)


def projection_ranks(c_proj: torch.Tensor, unembed: torch.Tensor, ids) -> torch.Tensor:
    """Return, for each neuron, the best rank of the ``ids`` in its out-weight's projection.

    The projection is the out-weight times the unembedding, with no final norm. Rank 1 is
    the token that the neuron's output raises the most. The best rank is 1 plus the number
    of tokens with a higher logit than the best of the ``ids``. This needs no sort of the
    vocabulary, so it uses little memory (#13718). Tied tokens share the best rank.

    Args:
        c_proj: The MLP's out-weights, ``[width, d_model]`` (GPT-2's Conv1D layout).
        unembed: The unembedding, ``[vocab, d_model]``.
        ids: The token IDs to rank.
    """
    logits = c_proj @ unembed.T  # [width, vocab]
    best = logits[:, list(ids)].max(1, keepdim=True).values
    return (logits > best).sum(1) + 1


@torch.no_grad()
def read_activations(model, ids: torch.Tensor, layer: int, batch: int = 32) -> torch.Tensor:
    """Return the MLP activations of ``layer``, ``[windows * seq, width]``.

    Args:
        model: A ``GPT2LMHeadModel``.
        ids: Token IDs, ``[windows, seq]``.
        layer: The block to read.
        batch: Windows in each forward pass.
    """
    rows: list[torch.Tensor] = []
    handle = model.transformer.h[layer].mlp.act.register_forward_hook(
        lambda _m, _a, out: rows.append(out.float().cpu())
    )
    device = next(model.parameters()).device
    for part in ids.split(batch):
        model(part.to(device))
    handle.remove()
    acts = torch.cat(rows)
    return acts.reshape(-1, acts.shape[-1])


def measure_model(
    model, ids: torch.Tensor, layer: int, neuron: int, token_ids=MONTH_IDS, acts=None
) -> dict:
    """Return how well each neuron of ``layer`` marks the positions before a routed token.

    Args:
        model: A ``GPT2LMHeadModel``.
        ids: Held-out token IDs, ``[windows, seq]``.
        layer: The routed layer.
        neuron: The routed neuron.
        token_ids: The routed token IDs.
        acts: The layer's activations on ``ids``, if already read.
    """
    labels = routed_positions(ids, torch.tensor(token_ids)).reshape(-1)
    acts = read_activations(model, ids, layer) if acts is None else acts
    mlp = model.transformer.h[layer].mlp
    c_proj = mlp.c_proj.weight.detach().float().cpu()
    unembed = model.lm_head.weight.detach().float().cpu()
    area = auroc(acts, labels)
    top = top_share(acts, labels)
    ranks = projection_ranks(c_proj, unembed, token_ids)
    # The negative pole: low activation before the concept, and an output against it.
    below = projection_ranks(-c_proj, unembed, token_ids)
    return {
        "tokens": len(labels),
        "positives": int(labels.sum()),
        "neuron": neuron,
        "auroc": area[neuron].item(),
        "auroc_rank": int((area > area[neuron]).sum()) + 1,
        "top_share": top[neuron].item(),
        "projection_rank": int(ranks[neuron]),
        "negative_auroc_rank": int((area < area[neuron]).sum()) + 1,
        "negative_projection_rank": int(below[neuron]),
        "layer_auroc": [round(v, 4) for v in area.tolist()],
        "layer_top_share": [round(v, 4) for v in top.tolist()],
        "layer_projection_rank": ranks.tolist(),
        "layer_projection_near_top": int((ranks <= PROJECTION_TOP).sum()),
        "layer_negative_projection_rank": below.tolist(),
    }


@torch.no_grad()
def trace(model, tokenizer, text: str, layer: int, neuron: int) -> dict:
    """Return one text's tokens and the neuron's activation at each.

    Args:
        model: A ``GPT2LMHeadModel``.
        tokenizer: Its tokenizer.
        text: The text to read.
        layer: The routed layer.
        neuron: The routed neuron.
    """
    ids = torch.tensor([tokenizer.encode(text)])
    acts = read_activations(model, ids, layer)[:, neuron]
    tokens = [tokenizer.decode([i]) for i in ids[0].tolist()]
    return {"text": text, "tokens": tokens, "activations": [round(a, 4) for a in acts.tolist()]}


@click.group()
def cli():
    """Export routed and control models, and measure their routed layer."""


@cli.command("export")
@click.option("--condition", required=True, help="The condition the checkpoint trained.")
@click.option("--checkpoint", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def export_command(condition, checkpoint, out):
    """Write one checkpoint of train_resting.py as a Hugging Face model folder.

    Args:
        condition: Condition key in ``CONDITIONS``.
        checkpoint: The saved state dict.
        out: The folder to write.
    """
    from resting_conditions import CONDITIONS
    from train_resting import TOKENIZER
    from train_resting_helpers import build_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    state = torch.load(checkpoint, map_location="cpu")
    vocab = state["transformer.wte.weight"].shape[0]
    model = build_model(CONDITIONS[condition], vocab, 0)
    model.load_state_dict(state)
    export_model(model, out, tokenizer)
    click.echo(f"wrote {out}", err=True)


@cli.command("measure")
@click.option("--model", "models", multiple=True, required=True, help="NAME=PATH, repeated.")
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--trace", "texts", multiple=True, help="A text to trace token by token.")
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def measure_command(models, corpus, texts, device, out):
    """Append rows for each model: the routed layer's measures for each concept, then traces.

    Args:
        models: ``NAME=PATH`` pairs of exported models.
        corpus: Path to the scan corpus JSONL file, which training left out.
        texts: Texts to trace with the routed neuron.
        device: Compute device name or ``"auto"``.
        out: Output JSONL path.
    """
    from default_on_poles import load_split, write_row
    from train_resting import TOKENIZER
    from transformers import AutoTokenizer, GPT2LMHeadModel

    from openinterpretability.cli import resolve_device
    from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    split = load_split(tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    device = resolve_device(device)
    for pair in models:
        name, path = pair.split("=", 1)
        model = GPT2LMHeadModel.from_pretrained(path).to(device).eval()
        acts = read_activations(model, split.ids, ROUTE_LAYER)
        for concept, (_, token_ids) in CONCEPTS.items():
            row = measure_model(model, split.ids, ROUTE_LAYER, ROUTE_NEURON, token_ids, acts)
            write_row(out, {"part": "routing", "model": name, "path": path, "concept": concept,
                            **row})  # fmt: skip
            click.echo(f"{name} {concept}: AUROC {row['auroc']:.3f}, rank {row['auroc_rank']}",
                       err=True)  # fmt: skip
        for text in texts:
            row = trace(model, tokenizer, text, ROUTE_LAYER, ROUTE_NEURON)
            write_row(out, {"part": "trace", "model": name, **row})


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import openinterpretability.cli  # noqa: F401  (cli_evidence expects it loaded first)

    cli()
