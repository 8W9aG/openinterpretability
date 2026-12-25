"""The measured data of an explanation page's figures, taken when the record is written (#4479).

The site draws the figures at build time with no model, so ``explain`` stores what they
need in the record
(:class:`~openinterpretability.core.records.explanation_records.ExplanationFigures`):

- the prompt's tokens, the top units with their signed attribution, and the traced edges;
- the sum of every unit's signed attribution, for the waterfall's last bar;
- the explained units' coverage and each random draw's, for the coverage figure;
- each of the top :data:`READ` units' strength at each token, for the reading figure;
- the answer's top :data:`TOP_TOKENS` tokens, with the explained units in place and then
  mean-ablated, for the ablation figure;
- the answer's own log-probability in the same two runs, for the steps of a multi-token
  answer (#15497);
- the superpositions, circuits and hubs that hold top units, for the groups figure.
"""

from __future__ import annotations

import torch

READ = 8  # top units whose strength along the prompt is stored
TOP_TOKENS = 5  # the answer's top tokens, before and after ablation
GROUPS = 10  # groups whose members are stored


@torch.no_grad()
def figure_data(runner, means, result, coverage: dict, planned, groups=()):
    """The :class:`ExplanationFigures` of ``result`` (module docstring).

    Args:
        runner: Model hook runner for forward passes and tokenization.
        means: Corpus mean activations for neurons and heads.
        result: Prompt explanation result to turn into figure data.
        coverage: Prompt coverage summary dictionary.
        planned: Experiment plan with blocked unit targets.
        groups: Superposition and circuit definitions for the model.

    Returns:
        Measured :class:`~openinterpretability.core.records.explanation_records.ExplanationFigures`
        for the prompt.
    """
    from openinterpretability.core.records.explanation_records import ExplanationFigures, FigureUnit
    from openinterpretability.explain import HEAD

    blocked = {b["target"] for b in planned.blocked_units}
    explained = {unit for unit, _, _, done in result.order if done}
    units = [FigureUnit(label=u.label, layer=u.layer, kind="head" if u.pole == HEAD else "pole",
                        attribution=round(u.attribution, 4), status=u.status,
                        explained=u.key in explained, blocked=u.label in blocked)
             for u in result.poles]  # fmt: skip
    encoded = runner.encode(result.prompt)
    ids = encoded["input_ids"][0].tolist()
    before, after = _answer_logits(runner, means, result, sorted(explained))
    return ExplanationFigures(
        tokens=[runner.tokenizer.decode([i]) for i in ids], logit=round(result.logit, 4),
        units=units,
        net=round(result.net, 4), edges=[_edge(e) for e in result.edges],
        coverage=coverage.get("coverage"),
        random_draws=[round(d, 4) for d in coverage.get("random_draws", [])],
        reading=_reading(runner, means, result, encoded),
        ablation=_ablation(runner, before, after),
        answer_logprob=_logprob(before, result.token_id),
        answer_logprob_ablated=_logprob(after, result.token_id),
        groups=_groups(result, groups),
    )  # fmt: skip


def _edge(e: dict) -> dict:
    """Round an edge record's weight for figure serialization.

    Args:
        e: Edge dictionary with ``source``, ``target``, and ``weight``.
    """
    return {"source": e["source"], "target": e["target"], "weight": round(e["weight"], 4)}


def _reading(runner, means, result, encoded) -> dict[str, list[float]]:
    """Each top unit's strength at each token.

    A pole's strength is its magnitude. A head's is its output's distance from its mean.

    Args:
        runner: Model hook runner for capturing activations.
        means: Corpus mean activations for neurons and heads.
        result: Prompt explanation result with top poles.
        encoded: Tokenized prompt inputs for the forward pass.
    """
    from openinterpretability.explain import HEAD, _captured, has_heads

    _, neurons, outputs = _captured(runner, encoded, has_heads(runner))
    out = {}
    for u in result.poles[:READ]:
        if u.pole == HEAD:  # the outputs are flat: each head is a slice of the columns
            out_layer = outputs[u.layer][0].float()
            width = out_layer.shape[-1] // runner.n_heads
            cols = slice(u.neuron * width, (u.neuron + 1) * width)
            values = head_strength(out_layer[:, cols], means.heads.get(u.layer), cols)
        else:
            act = neurons[u.layer][0, :, u.neuron].float()
            values = act.clamp(min=0) if u.pole == "positive" else (-act).clamp(min=0)
        out[u.label] = [round(float(v), 4) for v in values.cpu()]
    return out


def head_strength(out: torch.Tensor, mean: torch.Tensor | None, cols: slice) -> torch.Tensor:
    """Return a head's strength at each token: its output's distance from its mean.

    ``out`` is the head's slice of the attention output, ``[tokens, width]``. ``mean`` is
    the whole layer's mean output, or None. :func:`explain.unit_means` keeps the means on
    the CPU, so the mean goes to ``out``'s device first. On a GPU, a mean left on the CPU
    failed the subtraction, and the command then ran again on the CPU (#4623).

    Args:
        out: Head slice of the attention output, shape ``[tokens, width]``.
        mean: Whole layer's mean head output, or ``None``.
        cols: Column slice for this head within the layer's output.

    Returns:
        Per-token Euclidean distance tensor of shape ``[tokens]``.

    Examples:
        >>> head_strength(torch.tensor([[3.0, 4.0]]), None, slice(0, 2)).tolist()
        [5.0]
    """
    if mean is None:
        return out.norm(dim=-1)
    return (out - mean[cols].to(out)).norm(dim=-1)


def _answer_logits(runner, means, result, explained: list) -> tuple[torch.Tensor, torch.Tensor]:
    """The logits at the answer's position: the model's, then with ``explained`` mean-ablated.

    Args:
        runner: Model hook runner for forward passes.
        means: Corpus mean activations for neurons and heads.
        result: Prompt explanation result with the prompt and position.
        explained: Unit keys to mean-ablate.
    """
    from openinterpretability.explain import logits_with, mean_ablation

    before = logits_with(runner, result.prompt, {}, result.position)
    if not explained:
        return before, before
    ablated = mean_ablation(explained, means, runner)
    return before, logits_with(runner, result.prompt, ablated, result.position)


def _logprob(logits: torch.Tensor, token_id: int) -> float:
    """The log-probability of one token.

    Args:
        logits: The logits over the vocabulary.
        token_id: The token's id.
    """
    return round(float(torch.log_softmax(logits, -1)[token_id]), 6)


def _ablation(runner, before: torch.Tensor, after: torch.Tensor) -> list[dict]:
    """The model's top tokens' probabilities, with the explained units, then mean-ablated.

    Args:
        runner: Model hook runner whose tokenizer names the tokens.
        before: The model's logits at the answer's position.
        after: The logits there with the explained units mean-ablated.
    """
    before, after = torch.softmax(before, -1), torch.softmax(after, -1)
    top = torch.topk(before, TOP_TOKENS).indices.tolist()
    return [{"token": runner.tokenizer.decode([i]), "before": round(float(before[i]), 4),
             "after": round(float(after[i]), 4)} for i in top]  # fmt: skip


def _groups(result, groups) -> list[dict]:
    """The groups that carry the answer, with the top units they hold, and the hubs.

    Args:
        result: Prompt explanation result with ranked groups and poles.
        groups: Superposition and circuit definitions for the model.
    """
    from openinterpretability.explain import PoleAttribution

    defs = {(g.kind, g.name): g for g in groups}
    top = {u.key for u in result.poles}
    out = []
    for g in result.groups[:GROUPS]:
        d = defs.get((g.kind, g.name))
        held = [PoleAttribution(*k, 0.0, 0.0).label for k in (d.units if d else []) if k in top]
        if held:
            out.append({"name": g.name, "kind": g.kind, "status": g.status, "members": held})
    for u in result.poles:
        if getattr(u, "hub", None):
            out.append({"name": u.hub["hub"], "kind": "hub", "status": u.status,
                        "members": [u.label]})  # fmt: skip
    return out
