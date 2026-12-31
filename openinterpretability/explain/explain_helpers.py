"""Private helper functions for :mod:`openinterpretability.explain`."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from openinterpretability.explain.explain_dtype import site_dtype
from openinterpretability.explain.explain_groups import HEAD, GroupAttribution
from openinterpretability.harness.hooks import NeuronHookRunner


def first_tokens(tokenizer, texts, tokens: int) -> list[int]:
    """The first ``tokens`` token ids of ``texts``, read one after the other (#13006).

    Tokenization stops at the text that reaches ``tokens``. A large corpus is not
    tokenized in full for a small sample.

    Args:
        tokenizer: Has ``encode(text)``, which gives a list of token ids.
        texts: The corpus texts, in order.
        tokens: How many token ids to give at most.

    Returns:
        The token ids of the texts, joined, cut at ``tokens``.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> seen = []
        >>> tok = N(encode=lambda t: seen.append(t) or [ord(c) for c in t])
        >>> first_tokens(tok, ["ab", "cd", "ef"], 3), seen
        ([97, 98, 99], ['ab', 'cd'])
        >>> seen.clear(); first_tokens(tok, ["ab", "cd"], 2), seen
        ([97, 98], ['ab'])
        >>> first_tokens(tok, ["ab"], 0)
        []
    """
    ids: list[int] = []
    for text in texts:
        if len(ids) >= tokens:
            break
        ids.extend(tokenizer.encode(text))
    return ids[:tokens]


def _observe(store: dict[int, torch.Tensor], layer: int):
    """Return a hook that records ``layer`` activations into ``store``.

    Args:
        store: Mapping from layer index to captured tensor.
        layer: Layer index to record.
    """

    def hook(act: torch.Tensor) -> None:
        """Save ``act`` in ``store`` under ``layer``.

        Args:
            act: Activation tensor from the forward hook.
        """
        store[layer] = act

    return hook


def _captured(runner: NeuronHookRunner, encoded, heads: bool):
    """Logits, and each layer's neuron activations and head outputs, from one forward.

    Args:
        runner: Model hook runner for the forward pass.
        encoded: Encoded prompt inputs for the runner.
        heads: Capture attention head outputs when ``True``.
    """
    neurons: dict[int, torch.Tensor] = {}
    outputs: dict[int, torch.Tensor] = {}
    layers = range(runner.n_layers)
    head_hooks = {la: _observe(outputs, la) for la in layers} if heads else None
    with runner.hooks({la: _observe(neurons, la) for la in layers}, None, head_hooks):
        logits = runner.forward(encoded)
    return logits, neurons, outputs


def _head_scores(
    runner: NeuronHookRunner, layer: int, offset: torch.Tensor, contribution: torch.Tensor
):
    """A head's score sums its slice; its peak is the largest ``|W_O (z − z̄)|``.

    Args:
        runner: Model hook runner for head widths and output projections.
        layer: Layer index of the attention heads.
        offset: Mean-centered head output tensor past token 0.
        contribution: Elementwise product of ``offset`` and head gradients.
    """
    out = {}
    d = runner.head_dim(layer)
    for h in range(runner.n_heads):
        cols = slice(h * d, (h + 1) * d)
        w_o = runner.head_output_weights(layer, h).detach().to(offset)
        peak = (offset[:, cols] @ w_o.T).norm(dim=1).amax()
        out[(layer, h, HEAD)] = (float(contribution[:, cols].sum()), float(peak))
    return out


def _unit_scores(
    graph,
    grads: dict[tuple[str, int], torch.Tensor],
    units: Sequence[tuple[int, int, str]],
) -> dict:
    """Score only ``units`` by indexing their site tensors directly.

    Args:
        graph: Forward-pass attribution graph with cached site tensors and means.
        grads: Per-site gradients mapped by ``(kind, layer)``.
        units: Unit keys ``(layer, index, pole)`` to score.

    Returns:
        Scores for active requested units whose site is in ``grads``.
    """
    out = {}
    for layer, index, pole in dict.fromkeys(units):
        kind = "H" if pole == HEAD else "N"
        grad = grads.get((kind, layer))
        if grad is None:
            continue
        if kind == "H":
            # Slice only this head so wide layers avoid full-layer copies and weight reads.
            d = graph.runner.head_dim(layer)
            cols = slice(index * d, (index + 1) * d)
            raw = graph.heads[layer].detach()[0, 1:, cols]
            offset = raw.to(site_dtype(raw)).cpu() - graph.means.heads[layer][cols]
            w_o = graph.runner.head_output_weights(layer, index).detach().to(offset)
            peak = (offset @ w_o.T).norm(dim=1).amax()
            out[(layer, index, HEAD)] = (float((offset * grad[:, cols]).sum()), float(peak))
            continue
        raw = graph.neurons[layer].detach()[0, 1:, index]
        act_n = raw.to(site_dtype(raw)).cpu()
        mask = act_n > 0 if pole == "positive" else act_n < 0
        if mask.any():  # omit inactive poles, matching full-model Graph.scores
            offset_n = act_n - graph.means.neurons[layer][index]
            out[(layer, index, pole)] = (
                float((offset_n * grad[:, index] * mask).sum()),
                float((act_n.abs() * mask).amax()),
            )
    return out


def _neurons_ablation_hook(entries: list[tuple[int, str]], layer_mean: torch.Tensor):
    """Build a neuron ablation hook for one layer.

    Args:
        entries: ``(neuron, pole)`` pairs to ablate in the layer.
        layer_mean: Corpus mean activation tensor for the layer.
    """

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Replace active listed poles in ``act`` with their corpus means.

        Args:
            act: Layer neuron activation tensor.
        """
        act = act.clone()
        for neuron, pole in entries:
            a = act[..., neuron]
            active = a > 0 if pole == "positive" else a < 0
            active[..., 0] = False  # the first token stays, as in the attribution
            act[..., neuron] = torch.where(active, layer_mean[neuron].to(act), a)
        return act

    return intervene


def _heads_ablation_hook(
    layer: int, entries: list[tuple[int, str]], layer_mean: torch.Tensor, runner
):
    """Build a head ablation hook for ``layer``.

    Args:
        layer: Layer index.
        entries: ``(head, pole)`` pairs to ablate in the layer.
        layer_mean: Corpus mean head output tensor for the layer.
        runner: Model hook runner used to get head widths.
    """

    def intervene(z: torch.Tensor) -> torch.Tensor:
        """Replace listed heads in ``z`` with their corpus means past token 0.

        Args:
            z: Layer attention output tensor.
        """
        z, d = z.clone(), runner.head_dim(layer)
        for head, _ in entries:
            cols = slice(head * d, (head + 1) * d)
            z[..., 1:, cols] = layer_mean[cols].to(z)
        return z

    return intervene


def _slug(model: str, unit: tuple[int, int, str]) -> str:
    """Return the registry slug for ``unit`` in ``model``.

    Args:
        model: Model name for the identifier.
        unit: Unit key ``(layer, index, pole)``.
    """
    from openinterpretability.core.identifiers import HeadIdentifier, NeuronIdentifier

    layer, index, pole = unit
    if pole == HEAD:
        return HeadIdentifier(model_name=model, layer=layer, head_idx=index).slug
    return NeuronIdentifier(model_name=model, layer=layer, neuron_idx=index, pole=pole).slug


def _ranked(model: str, scores: dict, labels: dict, top: int, covered=frozenset()):
    """The top units, labelled, and the total and explained sums of |attribution|.

    A unit is explained when it is VERIFIED, or in ``covered``: a VERIFIED group has it.
    The last item is every unit in rank order, as ``(unit, |attribution|, status,
    explained)``, for the experiment plan (:mod:`openinterpretability.explain.explain_plan`).

    Args:
        model: Model name for slug lookups.
        scores: Per-unit ``(attribution, peak)`` scores.
        labels: Registry label tuples mapped by unit slug.
        top: Number of top units to return as ``PoleAttribution`` items.
        covered: Unit keys already covered by verified groups.
    """
    from openinterpretability.explain import PoleAttribution

    ranked = sorted(scores.items(), key=lambda kv: abs(kv[1][0]), reverse=True)
    total = verified = 0.0
    units, order = [], []
    for rank, (unit, (score, strength)) in enumerate(ranked):
        status, text, max_act = labels.get(_slug(model, unit), ("unstudied", None, None))
        explained = status == "VERIFIED" or unit in covered
        total += abs(score)
        verified += abs(score) if explained else 0.0
        order.append((unit, abs(score), status, explained))
        if rank < top:
            shown = text if status == "VERIFIED" else None  # only a VERIFIED one is shown
            units.append(PoleAttribution(*unit, score, strength, status, shown, max_act))
    return units, total, verified, order


def _check(runner, prompt, means, units, base, token, position, confirm) -> dict:
    """Mean-ablate the first ``confirm`` units alone, then the VERIFIED ones together.

    Args:
        runner: Model hook runner for forward passes.
        prompt: Prompt text to evaluate.
        means: Corpus mean activations for neurons and heads.
        units: Ranked ``PoleAttribution`` items to check.
        base: Unablated logits at ``position``.
        token: Target answer token id.
        position: Answer token position.
        confirm: Number of top units to ablate individually.
    """
    from openinterpretability.explain import logits_with, mean_ablation

    for u in units[:confirm]:
        ablated = logits_with(runner, prompt, mean_ablation([u.key], means, runner), position)
        u.ablation_change = float(ablated[token] - base[token])
    chosen = [u.key for u in units if u.status == "VERIFIED"]
    joint: dict = {"poles": len(chosen)}
    if chosen:
        ablated = logits_with(runner, prompt, mean_ablation(chosen, means, runner), position)
        joint |= {
            "logit_change": float(ablated[token] - base[token]),
            "top_token_changed": int(ablated.argmax()) != token,
            "new_top_token": runner.tokenizer.decode([int(ablated.argmax())]),
        }
    return joint


def _groups(graph, scores, defs, labels: dict, group_labels: dict):
    """The superpositions and circuits by |attribution|, labelled from the registry.

    Args:
        graph: Forward-pass attribution graph for the prompt.
        scores: Per-unit ``(attribution, peak)`` scores.
        defs: Superposition and circuit group definitions.
        labels: Unit registry labels mapped by slug.
        group_labels: Circuit labels mapped by circuit id.
    """
    from openinterpretability.explain import explain_groups

    found = []
    for g in defs:
        if g.kind == "superposition":
            status, text, _ = labels.get(g.slug, ("unstudied", None, None))
        else:
            status, text = group_labels.get(g.slug, ("unstudied", None))
        shown = text if status == "VERIFIED" else None
        attribution = explain_groups.score(graph, scores, g)
        members = len(g.neurons) + len(g.heads)
        found.append(GroupAttribution(g.kind, g.name, members, attribution, status, shown))
    return sorted(found, key=lambda a: abs(a.attribution), reverse=True)


def _check_groups(runner, prompt, means, found, defs, base, token, position, confirm) -> None:
    """Remove each of the first ``confirm`` groups, and record the change in the logit.

    Args:
        runner: Model hook runner for forward passes.
        prompt: Prompt text to evaluate.
        means: Corpus mean activations for neurons and heads.
        found: Ranked ``GroupAttribution`` items to update in place.
        defs: Superposition and circuit group definitions.
        base: Unablated logits at ``position``.
        token: Target answer token id.
        position: Answer token position.
        confirm: Number of top groups to ablate.
    """
    from openinterpretability.explain import logits_with, mean_ablation
    from openinterpretability.explain.explain_groups import remove_direction

    by_name = {(g.kind, g.name): g for g in defs}
    for a in found[:confirm]:
        g = by_name[(a.kind, a.name)]
        if g.kind == "superposition":
            hooks = remove_direction(g, means)
        else:
            hooks = mean_ablation(g.units, means, runner)
        a.ablation_change = float(logits_with(runner, prompt, hooks, position)[token] - base[token])
