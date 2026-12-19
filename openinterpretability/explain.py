"""Explain one answer of a model as fully as the registry allows (issues #3250, #3617).

``open-interpretability explain "<prompt>"`` attributes the logit of the model's answer to
every MLP neuron pole and every attention head. It labels the units from the registry, and
says how much of the answer is explained. A sparse registry is fine: the output's job is
also to show how little is explained so far.

- *Attribute.* One prompt has no corrupted twin, so the baseline is each neuron's mean
  activation over a corpus sample. At each position, a neuron's contribution is
  (a − mean) · ∂logit/∂a. That is first order, like ``attribution_patching``. Each
  contribution goes to the pole that the sign of ``a`` names at that position. The
  first token, an attention sink, is left out, as scans leave it out. A head's
  contribution is (z − z̄) · ∂logit/∂z over its slice of the attention output's input.
  A head has no pole.
- *Explain.* Each unit gets its newest record's status and explanation, or *stopped*
  (a scan found it dead or default-on), or *unstudied*. Only a VERIFIED explanation is
  shown as one.
- *Gaps.* The share of the total |attribution| that VERIFIED units hold.
- *Check.* Mean-ablate single top units, then the VERIFIED ones together, and measure
  the change in the answer's logit.
- *Paths.* The same rule attributes each top unit's own contribution to the units
  upstream of it. The logit's gradient stays fixed. The result is a set of first-order
  edges between the native units, as in the attribution graphs of Ameisen et al. (2025).
  Unlike those graphs, they need no replacement model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from labinacan.progress import Progress

from openinterpretability.core.cache_dirs import cache_root
from openinterpretability.explain_dtype import (
    default_attribution_dtype,
    in_attribution_dtype,
    parse_dtype,
    site_dtype,
)
from openinterpretability.explain_groups import HEAD, GroupAttribution, GroupDef
from openinterpretability.explain_helpers import (
    _captured,
    _check,
    _check_groups,
    _groups,
    _head_scores,
    _heads_ablation_hook,
    _neurons_ablation_hook,
    _observe,  # noqa: F401
    _ranked,
    _slug,  # noqa: F401
    first_tokens,
)
from openinterpretability.harness.hooks import NeuronHookRunner

MEANS_ENV = "OPENINTERPRETABILITY_MEANS"  # the cache of per-neuron means, or "off"
WINDOW = 128  # tokens per window of the mean's corpus sample
MEANS_VERSION = 3  # in the cache key: 2 leaves each window's first token out; 3 adds heads


@dataclass
class PoleAttribution:
    """One unit's attribution to the answer, with what the registry says of it.

    The unit is a neuron pole, or an attention head when ``pole`` is :data:`HEAD`. Then
    ``neuron`` holds the head's index.
    """

    layer: int
    neuron: int
    pole: str
    attribution: float  # summed (a − mean) · grad over the positions where it is this pole
    strength: float  # the pole's peak strength on the prompt
    status: str = "unstudied"  # VERIFIED, NEEDS_REVISION, REJECTED, stopped, unstudied
    explanation: str | None = None
    max_activation: float | None = None
    ablation_change: float | None = None  # target logit change when mean-ablated alone
    hub: dict | None = None  # a HubNote, when the unit is a hub's center (#4472)

    @property
    def label(self) -> str:
        """``L3/N7+`` for a pole, ``L3/H2`` for a head."""
        if self.pole == HEAD:
            return f"L{self.layer}/H{self.neuron}"
        return f"L{self.layer}/N{self.neuron}{'+' if self.pole == 'positive' else '−'}"

    @property
    def key(self) -> tuple[int, int, str]:
        """``(layer, neuron or head, pole or HEAD)``, the key of :func:`attribute`."""
        return self.layer, self.neuron, self.pole


@dataclass
class Explanation:
    """Everything ``open-interpretability explain`` reports for one prompt."""

    prompt: str
    position: int
    token: str
    logit: float
    poles: list[PoleAttribution]  # the top poles, by |attribution|
    total: float  # the sum of |attribution| over every pole of every layer
    verified: float  # the same sum over VERIFIED poles only
    joint: dict = field(default_factory=dict)  # the VERIFIED units ablated together
    edges: list[dict] = field(default_factory=list)  # {source, target, weight} between top units
    groups: list[GroupAttribution] = field(default_factory=list)  # all of them, by |attribution|
    order: list = field(default_factory=list, repr=False)  # every unit, ranked (_ranked)
    token_id: int = -1  # the answer token's id
    net: float = 0.0  # the signed attribution of every unit, summed (the page's waterfall)
    attribution_dtype: str = "float32"  # dtype that Graph used (#9162)

    @property
    def verified_share(self) -> float:
        """The share of the total unit |attribution| that is explained (:func:`_ranked`)."""
        return self.verified / self.total if self.total else 0.0


@dataclass
class Means:
    """The attribution's baseline: each layer's mean neuron activation and head output."""

    neurons: dict[int, torch.Tensor]  # layer → [d_mlp]
    heads: dict[int, torch.Tensor]  # layer → [n_heads × head_dim]; empty without heads


def has_heads(runner: NeuronHookRunner) -> bool:
    """Whether the runner can address the model's attention heads.

    Args:
        runner: Model hook runner to inspect.
    """
    from openinterpretability.harness.hooks import ArchitectureNotSupportedError

    try:
        return runner.attn_out(0) is not None and runner.n_heads > 0
    except ArchitectureNotSupportedError:
        return False


@torch.no_grad()
def unit_means(runner: NeuronHookRunner, model: str, texts: Sequence[str], tokens: int) -> Means:
    """Each layer's mean neuron activation and head output, cached (:class:`Means`).

    The sample is the first ``tokens`` tokens of ``texts``, in windows of :data:`WINDOW`.
    Each window's first token is left out, as the attribution leaves out the prompt's.

    Args:
        runner: Model hook runner for forward passes and tokenization.
        model: Model name for the cache key.
        texts: Corpus texts to sample tokens from.
        tokens: Maximum number of tokens to average over.
    """
    tag = f"{model}|{tokens}|{WINDOW}|{MEANS_VERSION}|"
    key = hashlib.sha256(tag.encode() + "\n".join(texts).encode())
    root = cache_root(MEANS_ENV, "means")
    path = root / f"{key.hexdigest()[:24]}.pt" if root else None
    if path is not None and path.exists():
        return Means(**torch.load(path))
    from openinterpretability.harness.memory import stream_rows

    ids = first_tokens(runner.tokenizer, texts, tokens)
    windows = [ids[i : i + WINDOW] for i in range(0, len(ids) - WINDOW + 1, WINDOW)]
    heads = has_heads(runner)
    sums: list[dict[int, torch.Tensor]] = [{}, {}]
    batch = stream_rows(runner, WINDOW, 1, logits=True)
    progress = Progress("windows read for the mean activations", len(windows))
    for start in range(0, len(windows), batch):
        chunk = windows[start : start + batch]
        encoded = runner.encode(torch.tensor(chunk))
        for store, acts in zip(sums, _captured(runner, encoded, heads)[1:], strict=True):
            for la, act in acts.items():  # a window's first token is an attention sink
                store[la] = store.get(la, 0) + act[:, 1:].float().sum(dim=(0, 1)).cpu()
        progress.step(len(chunk))
    count = max(sum(len(w) - 1 for w in windows), 1)
    means = Means(*({la: s / count for la, s in store.items()} for store in sums))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"neurons": means.neurons, "heads": means.heads}, path)
    return means


class Graph:
    """One prompt's forward pass with its graph kept, for attribution and paths.

    It keeps each layer's neuron activations and head outputs, and their mean offsets
    from :class:`Means`, with the first token left out.

    Args:
        runner: Model hook runner for the forward pass.
        prompt: Prompt text to attribute.
        means: Corpus mean activations for neurons and heads.
        token: Target answer token id.
        position: Token position of the target logit.
    """

    def __init__(self, runner: NeuronHookRunner, prompt: str, means: Means, token, position):
        def ensure_grad(_module, _args, output):
            """Attach gradient tracking to the input embeddings when missing.

            Args:
                _module: Hooked embedding module.
                _args: Positional arguments to the forward hook.
                output: Embedding output tensor.
            """
            return output if output.requires_grad else output.detach().requires_grad_(True)

        handle = runner.model.get_input_embeddings().register_forward_hook(ensure_grad)
        try:
            with torch.enable_grad():
                logits, self.neurons, self.heads = _captured(
                    runner, runner.encode(prompt), bool(means.heads)
                )
        finally:
            handle.remove()
        self.runner, self.means = runner, means
        self.logit = logits[0, position, token]
        self.grads = self.gradients(self.logit)  # ∂logit/∂unit, kept for the paths

    def tensors(self) -> list[tuple[str, int, torch.Tensor]]:
        """``(kind, layer, tensor)`` for every captured site; kind is ``N`` or ``H``."""
        return [("N", la, t) for la, t in sorted(self.neurons.items())] + [
            ("H", la, t) for la, t in sorted(self.heads.items())
        ]

    def gradients(self, target: torch.Tensor) -> dict[tuple[str, int], torch.Tensor]:
        """``∂target/∂site`` at every site, past the first token, on the CPU.

        Args:
            target: Scalar tensor to differentiate with respect to each site.
        """
        sites = self.tensors()
        grads = torch.autograd.grad(
            target, [t for *_, t in sites], retain_graph=True, allow_unused=True
        )
        # autograd.grad returns one entry per site, so zip's strict flag never trips.
        return {
            (kind, la): (torch.zeros_like(t) if g is None else g)[0, 1:].to(site_dtype(t)).cpu()
            for (kind, la, t), g in zip(sites, grads, strict=True)  # pragma: no mutate, equivalent
        }

    def offset(self, kind: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The site's values past the first token, and their offset from the mean.

        Args:
            kind: Site kind, ``"N"`` for neurons or ``"H"`` for heads.
            layer: Layer index to read.
        """
        store, mean = (
            (self.neurons, self.means.neurons) if kind == "N" else (self.heads, self.means.heads)
        )
        raw = store[layer].detach()[0, 1:]
        act = raw.to(site_dtype(raw)).cpu()
        return act, act - mean[layer]

    def scores(self, grads: dict[tuple[str, int], torch.Tensor]) -> dict:
        """Per unit, ``{(layer, index, pole or HEAD): (attribution, peak)}`` under ``grads``.

        Args:
            grads: Per-site gradients mapped by ``(kind, layer)``.
        """
        out = {}
        for kind, layer, _ in self.tensors():
            act, offset = self.offset(kind, layer)
            contribution = offset * grads[(kind, layer)]
            if kind == "H":
                out |= _head_scores(self.runner, layer, offset, contribution)
                continue
            for pole, mask in (("positive", act > 0), ("negative", act < 0)):
                score, peak = (contribution * mask).sum(0), (act.abs() * mask).amax(0)
                for n in torch.nonzero(mask.any(0)).flatten().tolist():
                    out[(layer, n, pole)] = (float(score[n]), float(peak[n]))
        return out

    def contribution(self, unit: tuple[int, int, str]) -> torch.Tensor:
        """The unit's attribution as a function of its value, with ∂logit/∂unit held fixed.

        Args:
            unit: Unit key ``(layer, index, pole)``.
        """
        layer, index, pole = unit
        if pole == HEAD:
            d = self.runner.head_dim(layer)
            cols = slice(index * d, (index + 1) * d)
            value = self.heads[layer][0, 1:, cols]
            grad = self.grads[("H", layer)][:, cols]
        else:
            value = self.neurons[layer][0, 1:, index]
            active = (value > 0) if pole == "positive" else (value < 0)
            grad = self.grads[("N", layer)][:, index] * active.cpu()
        return (value * grad.to(value.device)).sum()


def attribute(runner: NeuronHookRunner, prompt: str, means: Means, token: int, position: int):
    """Per unit, ``{(layer, index, pole or HEAD): (attribution, peak strength)}``, and the logit.

    The metric is the logit of ``token`` at ``position``. The prompt's first token is left out.

    Args:
        runner: Model hook runner for the forward pass.
        prompt: Prompt text to attribute.
        means: Corpus mean activations for neurons and heads.
        token: Target answer token id.
        position: Token position of the target logit.
    """
    graph = Graph(runner, prompt, means, token, position)
    return graph.scores(graph.grads), float(graph.logit.detach())


def paths(graph: Graph, units: Sequence[tuple[int, int, str]], targets: int) -> list[dict]:
    """Edges between ``units``: how much each one drives the contribution of the first ``targets``.

    An edge's weight is the source's attribution to the target's contribution
    (:meth:`Graph.contribution`). Only sources upstream of the target get a weight.

    Args:
        graph: Forward-pass attribution graph for the prompt.
        units: Ordered unit keys to trace edges between.
        targets: Number of leading units in ``units`` to trace as targets.
    """
    labels = {u: PoleAttribution(*u, 0.0, 0.0).label for u in units}
    edges = []
    for target in units[:targets]:
        weights = graph.scores(graph.gradients(graph.contribution(target)))
        for source in units:
            weight = weights.get(source, (0.0, 0.0))[0]
            if source != target and weight:
                edges.append({"source": labels[source], "target": labels[target], "weight": weight})
    return sorted(edges, key=lambda e: abs(e["weight"]), reverse=True)


def mean_ablation(units: Sequence[tuple[int, int, str]], means: Means, runner=None):
    """``(interventions, head_interventions)`` that set each unit to its mean.

    A pole is set to its neuron's mean where the pole is active, and a head's output to its
    mean everywhere. The first token keeps its value, as the attribution leaves it out.
    Heads need ``runner``, for their width.

    Args:
        units: Unit keys ``(layer, index, pole)`` to ablate.
        means: Corpus mean activations for neurons and heads.
        runner: Model hook runner used to get head widths.
    """
    by_layer: dict[tuple[str, int], list[tuple[int, str]]] = {}
    for layer, index, pole in units:
        by_layer.setdefault(("H" if pole == HEAD else "N", layer), []).append((index, pole))
    return (
        {
            la: _neurons_ablation_hook(by_layer[("N", la)], means.neurons[la])
            for kind, la in by_layer
            if kind == "N"
        },
        {
            la: _heads_ablation_hook(la, by_layer[("H", la)], means.heads[la], runner)
            for kind, la in by_layer
            if kind == "H"
        },
    )


@torch.no_grad()
def logits_with(runner: NeuronHookRunner, prompt: str, interventions, position: int):
    """The logits at ``position`` with ``interventions`` applied.

    ``interventions`` is a dict of neuron interventions, or a pair from :func:`mean_ablation`.

    Args:
        runner: Model hook runner for the forward pass.
        prompt: Prompt text to run.
        interventions: Neuron hook dict or ``(neuron_hooks, head_hooks)`` pair.
        position: Token position to read logits from.
    """
    neurons, heads = interventions if isinstance(interventions, tuple) else (interventions, {})
    with runner.hooks(neurons, None, heads):
        return runner.forward(runner.encode(prompt))[0, position].float().cpu()


def registry_labels(wiki_dir: Path, model: str, states: dict | None = None) -> dict:
    """``{unit slug: (status, explanation, max_activation)}`` for ``model``'s poles and heads.

    The status is the newest record's verdict. A pole that a scan stopped on, with no
    record, is ``stopped``. ``states`` are ``load_states(wiki_dir)``, when the caller has
    them already: each call reads the whole archive.

    Args:
        wiki_dir: Root wiki directory holding experiment records.
        model: Model name to filter records for.
        states: Optional preloaded unit states mapping.
    """
    from openinterpretability.planner import load_states, stopped

    out: dict[str, tuple[str, str | None, float | None]] = {}
    for ident in stopped(wiki_dir):
        if ident.model_name == model:
            out[ident.slug] = ("stopped", None, None)
    for slug, state in (load_states(wiki_dir, model=model) if states is None else states).items():
        status, record = state.standing  # the standing, not the newest record (#4900)
        sub = record.submission
        if sub.identifier.model_name == model:
            out[slug] = (status, sub.natural_language_explanation, sub.max_activation)
    return out


def explain(
    runner: NeuronHookRunner,
    model: str,
    prompt: str,
    means: Means,
    labels: dict,
    *,
    token: int | None = None,
    position: int = -1,
    top: int = 20,
    confirm: int = 10,
    edges: int = 8,
    groups: Sequence[GroupDef] = (),
    group_labels: dict | None = None,
    attribution_dtype: str | None = None,
) -> Explanation:
    """Attribute, label, measure the explained share, check by ablation and trace paths.

    The module docstring gives each step. ``edges`` is the number of top units whose
    incoming edges from the other top units are traced. ``groups`` are the model's
    superpositions and circuits (:mod:`openinterpretability.explain_groups`), and ``group_labels``
    gives each circuit's status and explanation. ``attribution_dtype`` overrides the dtype
    of :class:`Graph`; by default :func:`default_attribution_dtype` chooses it.

    Args:
        runner: Model hook runner for forward passes.
        model: Model name for unit slugs and labels.
        prompt: Prompt text to explain.
        means: Corpus mean activations for neurons and heads.
        labels: Registry labels mapped by unit slug.
        token: Target answer token id. Defaults to the top logit token.
        position: Prompt token position to explain.
        top: Number of top units to keep in the result.
        confirm: Number of top units and groups to check by ablation.
        edges: Number of top units to trace incoming edges for.
        groups: Superposition and circuit definitions for the model.
        group_labels: Circuit labels mapped by circuit id.
        attribution_dtype: Optional dtype override for :class:`Graph`.
    """
    base = logits_with(runner, prompt, {}, position)
    token = int(base.argmax()) if token is None else token
    graph_dtype_name = (
        default_attribution_dtype(runner) if attribution_dtype is None else attribution_dtype
    )
    graph_dtype = parse_dtype(graph_dtype_name)
    with in_attribution_dtype(runner, graph_dtype):
        graph = Graph(runner, prompt, means, token, position)
        scores = graph.scores(graph.grads)
        found_groups = _groups(graph, scores, groups, labels, group_labels or {})
        verified_groups = {(a.kind, a.name) for a in found_groups if a.status == "VERIFIED"}
        covered = {u for g in groups if (g.kind, g.name) in verified_groups for u in g.units}
        units, total, verified, order = _ranked(model, scores, labels, top, frozenset(covered))
        found = paths(graph, [u.key for u in units], edges) if edges else []
        logit = float(graph.logit.detach())
        del graph  # the kept graph is the largest thing here
    joint = _check(runner, prompt, means, units, base, token, position, confirm)
    _check_groups(runner, prompt, means, found_groups, groups, base, token, position, confirm)
    decoded = runner.tokenizer.decode([token])
    net = sum(score for score, _ in scores.values())
    return Explanation(
        prompt, position, decoded, logit, units, total, verified, joint, found, found_groups, order,
        token, net, graph_dtype_name,
    )  # fmt: skip
