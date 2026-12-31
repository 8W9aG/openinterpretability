"""How the last token's state changes through the layers, for each prompt (issue #4917).

The maintainer asked on 2026-11-18 to see the embedding change over the layers in 3D, as a
frequency waterfall does. For each prompt and each layer, at the last position:

- **The logit lens:** the residual stream through the final norm and the unembedding, as
  probabilities over one shared set of candidate tokens. The set is the final top
  :data:`TOP` of every prompt, plus the claim's answer, so the prompts can be compared. The
  last layer is the model's real output.
- **The spectrum:** the residual stream at every token, scaled to unit RMS, as the model's
  norms see it. It is projected onto :data:`COMPONENTS` principal directions, fit on every
  prompt's tokens and layers together, so one direction means the same thing everywhere.
  The directions run from the most variance to the least, as frequencies run in a
  spectrum. The page reads it token by token, as the bracket paper's figure does.

The page's 3D explorer draws both as waterfalls, layer after layer. They are reported, not
gated.
"""

from __future__ import annotations

import torch

TOP = 1  # each prompt's final top tokens that join the candidate set: more crowds the axis
COMPONENTS = 16  # principal directions in the spectrum: a record holds one per token and layer


@torch.no_grad()
def states(runner, prompt: str, hooks=None) -> torch.Tensor:
    """The residual stream at every position after the embedding and each layer.

    The result is ``[layers + 1, tokens, d_model]``.

    ``hooks`` is a pair from :func:`openinterpretability.explain.mean_ablation`, to switch
    units off.

    Args:
        runner: Model runner that encodes prompts and installs ablation hooks.
        prompt: Prompt text to run through the model.
        hooks: Optional ``(neurons, heads)`` hook dicts that ablate units.

    Returns:
        Residual-stream tensor of shape ``[layers + 1, tokens, d_model]`` on CPU.
    """
    neurons, heads = hooks or ({}, {})
    with runner.hooks(neurons, None, heads):
        out = runner.model(**runner.encode(prompt), output_hidden_states=True)
    return torch.stack([h[0].float().cpu() for h in out.hidden_states])


@torch.no_grad()
def lens(runner, hidden: torch.Tensor) -> torch.Tensor:
    """Each layer's probabilities over the vocabulary, through the final norm.

    HF applies the final norm to the last hidden state already, so it is not applied again.

    Args:
        runner: Model runner providing the final norm and output unembedding.
        hidden: Residual-stream tensor of shape ``[layers + 1, tokens, d_model]``.

    Returns:
        Probability tensor of shape ``[layers + 1, vocab]`` on CPU.
    """
    hidden = hidden[:, -1]  # the lens reads the last position, where the answer is made
    norm, unembed = runner.final_norm(), runner.model.get_output_embeddings()
    weight = next(unembed.parameters())
    rows = []
    for i, h in enumerate(hidden):
        x = h.to(weight.device, weight.dtype)  # the model's own dtype, for its norm
        if norm is not None and i < len(hidden) - 1:
            x = norm(x)
        rows.append(torch.softmax(unembed(x).float(), -1).cpu())
    return torch.stack(rows)


def candidates(probs: dict[str, torch.Tensor], answer: int) -> list[int]:
    """The answer and every prompt's final top :data:`TOP` tokens, in first-seen order.

    Args:
        probs: Map from prompt text to per-layer vocabulary probability tensors.
        answer: Token id of the claim's target answer.

    Returns:
        Ordered list of distinct candidate token ids starting with ``answer``.

    Examples:
        >>> p = torch.tensor([[0.1, 0.7, 0.2]])
        >>> candidates({"p1": p}, answer=2)
        [2, 1]
    """
    out = [answer]
    for p in probs.values():
        out += [int(t) for t in p[-1].topk(TOP).indices if int(t) not in out]
    return out


def basis(hidden: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and the principal directions of every prompt's scaled layers.

    Args:
        hidden: Map from prompt text to residual-stream tensors across layers.

    Returns:
        Pair ``(mean, directions)`` with shapes ``[d_model]`` and ``[k, d_model]``.

    Examples:
        >>> h = {"p": torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])}
        >>> mean, dirs = basis(h)
        >>> tuple(mean.shape), tuple(dirs.shape)
        ((2,), (2, 2))
    """
    rows = torch.cat([_scaled(h).reshape(-1, h.shape[-1]) for h in hidden.values()])
    mean = rows.mean(0)
    _, _, v = torch.linalg.svd(rows - mean, full_matrices=False)
    return mean, v[:COMPONENTS]


def _scaled(h: torch.Tensor) -> torch.Tensor:
    """Scale each residual vector in ``h`` to unit RMS.

    Args:
        h: Residual-stream tensor whose last axis is the model width.
    """
    return h / h.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)


ROUTE_POINTS = 600  # corpus points in an answer's route space: each record holds its own


def route_space(runner, means, route, labels, prompt: str, texts) -> tuple[dict, dict]:
    """The space where the route writes (#4934), and its record's cloud and arrows.

    Args:
        runner: Model runner used to collect corpus states and route directions.
        means: Corpus mean activations for each unit.
        route: Parsed ``(layer, index, pole)`` units in the claim's route.
        labels: Unit labels matching ``route`` in order.
        prompt: Original prompt text on which route write directions are measured.
        texts: Corpus texts sampled to build the background state cloud.

    Returns:
        Pair ``(space, saved)`` of the fitted space dict and its rounded cloud and arrows.
    """
    from openinterpretability.crossmodel import embedding_space as es

    directions = es.route_directions(runner, means, route, prompt)
    space = es.fit(es.corpus_states(runner, texts, ROUTE_POINTS), directions)
    arrows = {label: [[round(x, 3) for x in (w @ d).tolist()] for w in space["w"]]
              for label, d in zip(labels, directions, strict=True)}  # fmt: skip
    cloud = [[[round(x, 3) for x in p] for p in layer] for layer in space["cloud"].tolist()]
    return space, {"cloud": cloud, "arrows": arrows}


def _fits(space, shape) -> dict | None:
    """``space``, or None when it was fitted for another width or depth.

    Args:
        space: Fitted embedding space dict, or ``None`` when none was loaded.
        shape: Residual-stream tensor shape ``(layers + 1, tokens, d_model)`` to match.
    """
    if space is not None and space["w"].shape[::2] != (shape[0], shape[-1]):
        return None
    return space


def _layer_view(
    runner,
    hidden: torch.Tensor,
    probs: torch.Tensor | None,
    token_names: list[tuple[str, int]],
    mean: torch.Tensor,
    directions: torch.Tensor,
    space: dict | None,
    routed: dict | None,
) -> dict:
    """Project one run's residual stream onto the lens, spectrum, and space axes.

    Args:
        runner: Model runner used to run the logit lens when ``probs`` is ``None``.
        hidden: Residual-stream tensor of shape ``[layers + 1, tokens, d_model]``.
        probs: Precomputed logit-lens probabilities for ``hidden``, or ``None`` to compute them.
        token_names: Ordered ``(decoded_token, token_id)`` pairs for the lens columns.
        mean: Mean scaled residual vector across clean prompts.
        directions: Principal directions matrix from :func:`basis`.
        space: Fitted model embedding space, or ``None`` when unavailable.
        routed: Fitted route embedding space, or ``None`` when no corpus texts were given.
    """
    from openinterpretability.crossmodel import embedding_space as es

    p = lens(runner, hidden) if probs is None else probs
    table = [{n: round(float(row[t]), 5) for n, t in token_names} for row in p]
    spectrum = ((_scaled(hidden) - mean) @ directions.T).tolist()  # [layer][token][direction]
    placed = es.project(space, hidden).tolist() if space is not None else []
    in_route = es.project(routed, hidden).tolist() if routed is not None else []
    return {
        "lens": table,
        "spectrum": [[[round(x, 3) for x in tok] for tok in layer] for layer in spectrum],
        "space": [[[round(x, 3) for x in tok] for tok in layer] for layer in placed],
        "route_place": [[[round(x, 3) for x in tok] for tok in layer] for layer in in_route],
    }


def measures(runner, means, prompts: list[str], answer: int, route: list,
             labels: list[str], model: str = "", texts=None) -> dict[str, dict]:  # fmt: skip
    """Each prompt's layers on the shared axes, clean and with units switched off.

    Every prompt gets ``clean`` and ``route_off``: the whole route mean-ablated. The first
    prompt, the original, also gets ``unit_off``: each route unit mean-ablated on its own,
    keyed by its label. Each is a ``LayerView`` dict: a lens row and a spectrum row per
    layer. The axes come from the clean runs only, so a switched-off run reads on them.

    Args:
        runner: Model runner that executes clean and ablated passes.
        means: Corpus mean activations used for mean ablation.
        prompts: Ordered prompts to measure, with the original prompt first.
        answer: Token id of the claim's answer.
        route: Parsed ``(layer, index, pole)`` units in the claim's route.
        labels: Unit labels matching ``route`` in order.
        model: Model name used to load a fitted embedding space, or empty to skip it.
        texts: Optional corpus texts used to fit the route space.

    Returns:
        Per-prompt dict of ``clean``, ``route_off``, and ``unit_off`` views, plus ``_route_space``.
    """
    from openinterpretability.crossmodel import embedding_space as es
    from openinterpretability.explain import mean_ablation

    space = es.load(es.path_for(model)) if model else None  # placed only when it is fitted
    hidden = {p: states(runner, p) for p in prompts}
    space = _fits(space, next(iter(hidden.values())).shape)
    probs = {p: lens(runner, h) for p, h in hidden.items()}
    routed, saved = (
        route_space(runner, means, route, labels, prompts[0], texts) if texts else (None, None)
    )
    tokens = candidates(probs, answer)
    token_names = [(runner.tokenizer.decode([t]), t) for t in tokens]
    mean, directions = basis(hidden)
    off = mean_ablation(route, means, runner)
    out = {
        p: {
            "clean": _layer_view(runner, h, probs[p], token_names, mean, directions, space, routed),
            "route_off": _layer_view(
                runner, states(runner, p, off), None, token_names, mean, directions, space, routed
            ),
        }
        for p, h in hidden.items()
    }
    first = prompts[0]
    out[first]["unit_off"] = {
        label: _layer_view(
            runner,
            states(runner, first, mean_ablation([unit], means, runner)),
            None,
            token_names,
            mean,
            directions,
            space,
            routed,
        )
        for unit, label in zip(route, labels, strict=True)
    }
    out["_route_space"] = saved  # the route space's record, under a key no prompt has
    return out
