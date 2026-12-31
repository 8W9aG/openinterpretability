"""The route on each prompt of an answer experiment, for its page's figures (issue #4917).

For each prompt, :func:`read` measures what the claim's route does there:

- each route unit's strength at each token. A neuron pole's strength is its activation
  past zero on its side. A head's strength is ``|W_O (z − z̄)|``, as ``explain`` measures it.
- each unit's first-order attribution to the claim's answer, and the edges between the
  route's units (:func:`openinterpretability.explain.paths`).
- the route's share: the cut from mean-ablating the route, over the cut from every unit.
- "patched back": the answer's log-probability with the original prompt's route values
  put into this prompt's run. It needs the same token count.

The readings are reported, not gated (the maintainer decided on 2026-11-18).
"""

from __future__ import annotations

import torch

from openinterpretability.core.records.answer_records import (
    AnswerClaim,
    LayerView,
    RouteReading,
    parse_unit,
)
from openinterpretability.explain import (
    Graph,
    PoleAttribution,
    _captured,
    mean_ablation,
    paths,
)
from openinterpretability.explain.explain_coverage import _log_prob, keep_hooks
from openinterpretability.explain.explain_groups import HEAD


def _strength(runner, means, prompt: str, route) -> dict[tuple, list[float]]:
    """Each route unit's strength at each token of ``prompt``; the first token is 0.

    Args:
        runner: Model runner used to capture activations and head output weights.
        means: Corpus mean activations for heads and neurons.
        prompt: Prompt text to measure.
        route: Parsed ``(layer, index, pole)`` units in the claim's route.
    """
    with torch.no_grad():
        _, neurons, heads = _captured(runner, runner.encode(prompt), bool(means.heads))
    out = {}
    for layer, index, pole in route:
        if pole == HEAD:
            d = runner.head_dim(layer)
            cols = slice(index * d, (index + 1) * d)
            offset = heads[layer][0, :, cols].float().cpu() - means.heads[layer][cols]
            w_o = runner.head_output_weights(layer, index).float().cpu()
            values = (offset @ w_o.T).norm(dim=1)
        else:
            act = neurons[layer][0, :, index].float().cpu()
            values = act.clamp(min=0) if pole == "positive" else (-act).clamp(min=0)
        values[0] = 0.0  # the first token is an attention sink, left out as in explain
        out[(layer, index, pole)] = [round(float(v), 4) for v in values]
    return out


def _prompt_lp(runner, default_prompt: str, token: int):
    """Build a callable that scores ``token`` at the last position.

    Args:
        runner: Model runner used to evaluate log-probabilities.
        default_prompt: Prompt scored when the callable receives no prompt.
        token: Token id of the answer to score.
    """

    def lp(p: str = default_prompt, hooks=None) -> float:
        """Return the log-probability of ``token`` after ``p`` under ``hooks``.

        Args:
            p: Prompt text to score; defaults to ``default_prompt``.
            hooks: Optional ablation or patching hooks for the forward pass.
        """
        return _log_prob(runner, p, token, -1, hooks)

    return lp


def read(runner, means, claim: AnswerClaim, token: int, prompt: str) -> RouteReading:
    """The route on ``prompt`` (module docstring).

    Args:
        runner: Model runner that executes clean, ablated, and patched passes.
        means: Corpus mean activations used for ablation and attribution.
        claim: Answer claim supplying the route and original prompt.
        token: Token id of the claim's answer.
        prompt: Prompt text to measure.

    Returns:
        :class:`RouteReading` with tokens, top token, log-probabilities, strengths, and edges.
    """
    route_pairs = [(parse_unit(u), u) for u in claim.route]
    route = [u for u, _ in route_pairs]
    label = dict(route_pairs)
    lp = _prompt_lp(runner, prompt, token)
    clean, ablated = lp(), lp(hooks=keep_hooks(runner, means, []))
    cut = clean - lp(hooks=mean_ablation(route, means, runner))
    ids = runner.tokenizer.encode(prompt)
    scores, edges = {}, []
    if len(ids) > 1:  # attribution leaves out the first token, so one token has none
        graph = Graph(runner, prompt, means, token, -1)
        scores = graph.scores(graph.grads, route)
        pole = {
            PoleAttribution(*u, 0.0, 0.0).label: label[u]  # pragma: no mutate, equivalent
            for u in route
        }
        edges = [e | {"source": pole[e["source"]], "target": pole[e["target"]]}
                 for e in paths(graph, route, len(route))]  # fmt: skip
        del graph
    with torch.no_grad():
        top = int(runner.forward(runner.encode(prompt))[0, -1].argmax())
    return RouteReading(
        tokens=[runner.tokenizer.decode([i]) for i in ids],
        top=runner.tokenizer.decode([top]),
        answer_log_prob=clean,
        route_share=cut / (clean - ablated) if clean - ablated > 1e-9 else None,
        strength={label[u]: v for u, v in _strength(runner, means, prompt, route).items()},
        attribution={label[u]: round(scores.get(u, (0.0,))[0], 4) for u in route},
        edges=[e | {"weight": round(e["weight"], 4)} for e in edges],
        patched_log_prob=_patched(runner, claim, route, prompt, lp) if prompt != claim.prompt
        else None,
    )  # fmt: skip


def _patched(runner, claim, route, prompt: str, lp) -> float | None:
    """The answer's log-probability here, with the original prompt's route values patched in.

    Args:
        runner: Model runner providing the tokenizer and activation patching hooks.
        claim: Answer claim supplying the original prompt to patch from.
        route: Parsed ``(layer, index, pole)`` units to patch.
        prompt: Target prompt receiving patched activations.
        lp: Callable returning ``prompt``'s answer log-probability under given hooks.
    """
    from openinterpretability.answers.answer_review import patch_hooks

    tok = runner.tokenizer
    if len(tok.encode(prompt)) != len(tok.encode(claim.prompt)):
        return None
    return lp(hooks=patch_hooks(runner, claim.prompt, route))


def read_all(runner, means, claim: AnswerClaim, probes, token: int,
             texts=None) -> tuple[dict[str, RouteReading], dict | None]:  # fmt: skip
    """The readings of the original prompt, the proposer's and the reviewer's prompts.

    With the corpus ``texts``, the second item is the space where the route writes (#4934).

    Args:
        runner: Model runner used for layer views and per-prompt readings.
        means: Corpus mean activations for ablation and route directions.
        claim: Answer claim supplying the original prompt, counterfactuals, and route.
        probes: Reviewer probes supplying more prompts to read.
        token: Token id of the claim's answer.
        texts: Optional corpus texts used to fit the route space.

    Returns:
        Pair ``(readings, route_space)`` of per-prompt readings and optional saved route space.
    """
    from openinterpretability.answers.answer_lens import measures

    prompts = list(dict.fromkeys([claim.prompt, *(c.prompt for c in claim.counterfactuals),
                                  *(c.prompt for c in probes.prompts)]))  # fmt: skip
    route = [parse_unit(u) for u in claim.route]
    layers = measures(runner, means, prompts, token, route, claim.route, claim.model_name, texts)
    saved = layers.pop("_route_space")
    out = {}
    for p in prompts:
        v = layers[p]
        out[p] = read(runner, means, claim, token, p).model_copy(update={
            "lens": v["clean"]["lens"], "spectrum": v["clean"]["spectrum"],
            "space": v["clean"]["space"], "route_place": v["clean"]["route_place"],
            "route_off": LayerView(**v["route_off"]),
            "unit_off": {u: LayerView(**x) for u, x in v.get("unit_off", {}).items()},
        })  # fmt: skip
    return out, saved
