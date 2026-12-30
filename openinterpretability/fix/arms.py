"""The trained and closed-form arms of a fix (#7006, #5220 §3, moved here for #13180).

Each arm makes the base model give the right unit on a family's train prompts.

- **A** trains a low-rank change of the copy heads' OV. It is a negative control.
- **B** trains a low-rank change of the fact layers' MLP outputs.
- **C** trains the same change on every MLP.
- **D** trains it on random heads, with as many parameters as B.
- **E** puts a few-shot prefix before each prompt. It changes no weight.
- **F** solves a closed-form edit at B's middle layer (``closed_form.py``).
- **P** is a placebo: arm B trained on random unit words (``removal.py``).
- **K** adds a new layer (``layer.py``).

A fit can be **gentle** (:class:`Gentle`, #5220). It adds μ × KL(base ‖ fixed) on corpus
windows to the loss. It also reads a sample of the retain prompts at each step.
``harness.py`` runs the arms from the command line, and ``plan.py`` runs them as a ladder.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from openinterpretability.fix.family import (
    SEED,
    Family,
    Fit,
    Item,
    Layout,
    last_logits,
    token,
)

LAMBDAS = (0.0, 0.1, 1.0, 10.0)  # the weights of the retain KL term (#5220 §3)
RANKS = (1, 4)  # the ranks of each trained change
BETA = 1.0  # the weight of the unlikelihood of the copied unit
STEPS, BATCH, LR = 200, 16, 1e-2  # optimiser steps, prompts per step, learning rate
INIT = 0.01  # the scale of the random start of each A factor. Each B factor starts at zero.
CHUNK = 128  # prompts in each forward pass of the retain set's base logits
RETAIN_SEED, WINDOW_SEED = 2, 1  # the draws of a gentle fit's retain prompts and corpus windows
CHECK_EVERY = 5  # steps between the checks of a fit that stops early


@dataclass(frozen=True)
class Gentle:
    """The settings of a gentle fit (#5220): a KL term on ordinary text, and retain samples.

    Attributes:
        mu: The weight of KL(base ‖ fixed) on the corpus windows. 0 turns the term off.
        windows: The corpus windows, ``[n, length]`` token ids.
        per_step: The windows in each step's KL term.
        retain_per_step: The retain prompts in each step's retain term.
    """

    mu: float
    windows: torch.Tensor
    per_step: int = 16
    retain_per_step: int = 24


def chunked_logits(model, tokenizer, prompts: list[str], chunk: int = CHUNK) -> torch.Tensor:
    """:func:`last_logits` in chunks of ``chunk`` prompts, so a large set fits the GPU.

    Args:
        model: The model.
        tokenizer: Its tokenizer.
        prompts: The prompts.
        chunk: The prompts in each forward pass.

    Returns:
        The logits at each prompt's last position, ``[n, vocab]``.
    """
    return torch.cat([last_logits(model, tokenizer, prompts[i : i + chunk])
                      for i in range(0, len(prompts), chunk)])  # fmt: skip


def corpus_kl(model, base_logp: torch.Tensor, windows: torch.Tensor) -> torch.Tensor:
    """The mean token KL(base ‖ model) on ``windows``.

    Args:
        model: The model, with any change hooked in.
        base_logp: The base model's log-probabilities on the windows.
        windows: The windows, ``[n, length]`` token ids.

    Returns:
        The KL, a scalar tensor.
    """
    logp = torch.log_softmax(model(windows).logits.float(), -1)
    return (base_logp.exp() * (base_logp - logp)).sum(-1).mean()


@dataclass(frozen=True)
class Site:
    """One weight that a trained arm changes, and the head it is limited to, if any."""

    target: str
    head: int | None = None


def shape(graph, site: Site) -> tuple[int, int]:
    """The ``[out, in]`` shape of the weight at ``site``.

    Args:
        graph: The model's canonical graph.
        site: The weight.

    Returns:
        ``(out, in)``.

    Examples:
        >>> from types import SimpleNamespace
        >>> g = SimpleNamespace(weight=lambda t: torch.zeros(4, 6), heads=2)
        >>> shape(g, Site("w"))
        (4, 6)
    """
    out, inp = graph.weight(site.target).shape
    return int(out), int(inp)


def site_params(graph, site: Site, rank: int) -> int:
    """The number of trained parameters of a rank-``rank`` change at ``site``.

    A change limited to one head trains only the head's columns of its A factor.

    Args:
        graph: The model's canonical graph.
        site: The weight.
        rank: The rank of the change.

    Returns:
        The count of trained parameters.

    Examples:
        >>> from types import SimpleNamespace
        >>> g = SimpleNamespace(weight=lambda t: torch.zeros(4, 6), heads=2)
        >>> site_params(g, Site("w"), 2), site_params(g, Site("w", head=1), 2)
        (20, 14)
    """
    out, inp = shape(graph, site)
    width = inp // graph.heads if site.head is not None else inp
    return rank * (out + width)


def sites(arm: str, graph, layout: Layout, rank: int = 1, seed: int = SEED) -> list[Site]:
    """The weights that arm ``arm`` (A to D) changes.

    D draws heads at random, outside A's heads, until it has about as many trained
    parameters as B at the same rank.

    Args:
        arm: ``A``, ``B``, ``C`` or ``D``.
        graph: The model's canonical graph.
        layout: Where the arms act.
        rank: The rank of each change, which sets D's parameter count.
        seed: The seed of D's draw.

    Raises:
        ValueError: ``arm`` is not a trained arm.

    Returns:
        The sites, in a fixed order.
    """
    if arm == "A":
        return [Site(f"blocks.{layer}.attn.W_O", head) for layer, head in layout.copy_heads]
    if arm == "B":
        return [Site(f"blocks.{layer}.mlp.W_out") for layer in layout.fact_layers]
    if arm == "C":
        return [Site(f"blocks.{layer}.mlp.W_out") for layer in range(len(graph.layers))]
    if arm == "D":
        budget = sum(site_params(graph, s, rank) for s in sites("B", graph, layout))
        pool = [Site(f"blocks.{layer}.attn.W_O", head)
                for layer in range(len(graph.layers)) for head in range(graph.heads)
                if (layer, head) not in layout.copy_heads]  # fmt: skip
        random.Random(seed).shuffle(pool)
        per = site_params(graph, pool[0], rank)
        return pool[: max(1, min(len(pool), round(budget / per)))]
    raise ValueError(f"arm {arm!r} is not a trained arm")


def head_mask(graph, site: Site) -> torch.Tensor:
    """A ``[1, in]`` mask of the columns that a change at ``site`` may use.

    Args:
        graph: The model's canonical graph.
        site: The weight. With a head, only that head's slice of ``hook_z`` is open.

    Returns:
        The mask, 1 on the open columns and 0 on the others.

    Examples:
        >>> from types import SimpleNamespace
        >>> g = SimpleNamespace(weight=lambda t: torch.zeros(4, 6), heads=3)
        >>> head_mask(g, Site("w", head=1)).tolist(), head_mask(g, Site("w")).sum().item()
        ([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]], 6.0)
    """
    _, inp = shape(graph, site)
    mask = torch.ones(1, inp)
    if site.head is not None:
        width = inp // graph.heads
        mask.zero_()
        mask[:, site.head * width : (site.head + 1) * width] = 1.0
    return mask


class Adapters:
    """Trainable low-rank changes at a list of sites, added through forward hooks.

    Each change is ``B @ (A * mask)``. B starts at zero, so the model is unchanged at
    the start. The model's own weights are never written.

    Args:
        graph: The model's canonical graph.
        chosen: The sites to change.
        rank: The rank of each change.
        seed: The seed of the A factors' random start.
    """

    def __init__(self, graph, chosen: list[Site], rank: int, seed: int = SEED):
        generator = torch.Generator().manual_seed(seed)
        self.graph, self.sites, self.handles = graph, chosen, []
        self.factors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for site in chosen:
            out, inp = shape(graph, site)
            a = (torch.randn(rank, inp, generator=generator) * INIT).requires_grad_()
            b = torch.zeros(out, rank, requires_grad=True)
            self.factors.append((a, b, head_mask(graph, site)))

    def parameters(self) -> list[torch.Tensor]:
        """The trained tensors.

        Returns:
            Each change's A and B factors, in site order.
        """
        return [t for a, b, _ in self.factors for t in (a, b)]

    def delta(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The A and B factors of change ``i``, with A masked.

        Args:
            i: The change's index in :attr:`sites`.

        Returns:
            ``(A, B)``, detached from the graph.
        """
        a, b, mask = self.factors[i]
        return (a * mask.to(a.device)).detach(), b.detach()

    @contextmanager
    def paused(self):
        """Take the hooks out for the block, so that the model is the base model in it.

        Yields:
            The adapters, unhooked until the block ends.
        """
        self.__exit__()
        try:
            yield self
        finally:
            self.__enter__()

    def __enter__(self):
        """Hook each change into the model, and return the adapters."""
        from openinterpretability.patches.graph import parameter_hook

        for site, (a, b, mask) in zip(self.sites, self.factors, strict=True):

            def add(x, a=a, b=b, mask=mask):
                """The change's term ``x @ ΔWᵀ``, with ΔW = B @ (A * mask).

                Args:
                    x: The input of the changed layer.
                    a: The change's A factor.
                    b: The change's B factor.
                    mask: The columns that A may use.
                """
                return x @ (b @ (a * mask.to(a.device))).to(x.device).t()

            self.handles += parameter_hook(self.graph, site.target, add)
        return self

    def __exit__(self, *_):
        """Remove every hook, so that the model is the base model again.

        Args:
            *_: The exception, if any, which is not handled here.
        """
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def to(self, device) -> Adapters:
        """Move every factor to ``device``, as a leaf that still trains.

        Args:
            device: The model's device.

        Returns:
            The adapters.
        """
        self.factors = [(a.detach().to(device).requires_grad_(),
                         b.detach().to(device).requires_grad_(),
                         mask.to(device)) for a, b, mask in self.factors]  # fmt: skip
        return self


def fit_loss(model, tokenizer, items: list[Item], retain: tuple | None, lam: float,
             beta: float = BETA) -> torch.Tensor:  # fmt: skip
    """CE(right unit) + β·unlikelihood(copied unit) on ``items``, + λ·KL(base ‖ fixed) on retain.

    Args:
        model: The model, with the trained changes hooked in.
        tokenizer: Its tokenizer.
        items: The train prompts of this step.
        retain: The retain prompts and the base model's log-probabilities at their last
            positions, or None when λ is 0.
        lam: The weight of the KL term.
        beta: The weight of the unlikelihood term.

    Returns:
        The loss, a scalar tensor.
    """
    logp = torch.log_softmax(last_logits(model, tokenizer, [i.prompt for i in items]), -1)
    rows = torch.arange(len(items), device=logp.device)
    right = torch.tensor([token(tokenizer, i.right) for i in items], device=logp.device)
    copied = torch.tensor([token(tokenizer, i.copied) for i in items], device=logp.device)
    p_copied = logp[rows, copied].exp().clamp(max=1 - 1e-6)
    loss = -logp[rows, right].mean() - beta * torch.log1p(-p_copied).mean()
    if retain is not None and lam:
        prompts, base = retain
        fixed = torch.log_softmax(last_logits(model, tokenizer, prompts), -1)
        loss = loss + lam * torch.sum(base.exp() * (base - fixed), -1).mean()
    return loss


def train(runner, adapters, family: Family, lam: float, steps: int = STEPS,
          seed: int = SEED, gentle: Gentle | None = None, replicate: int = 0, lr: float = LR,
          stop: float | None = None, objective=fit_loss) -> list[float]:  # fmt: skip
    """Fit ``adapters`` with Adam, and return the loss at each step.

    Args:
        runner: The base model's runner.
        adapters: The changes to fit: :class:`Adapters`, or a new layer of ``layer.py``.
        family: The family. Its train prompts are fitted, and its retain prompts are kept.
        lam: The weight of the retain KL term.
        steps: The optimiser steps.
        seed: The seed of the batches.
        gentle: The settings of a gentle fit, or None for a plain fit.
        replicate: The training replicate. Each one moves every random stream by its number.
        lr: The learning rate.
        objective: Differentiable batch loss for the task.
        stop: Stop when this share of the train prompts answers right, checked every
            :data:`CHECK_EVERY` steps, or None to run every step.

    Returns:
        The loss at each step. Its length is the number of steps taken.
    """
    model, tokenizer = runner.model, runner.tokenizer
    retain = None
    if lam and family.retain:
        prompts = [i.prompt for i in family.retain]
        with torch.no_grad():
            retain = (prompts, torch.log_softmax(chunked_logits(model, tokenizer, prompts), -1))
    opt = torch.optim.Adam(adapters.parameters(), lr=lr)
    rng, losses = random.Random(seed + replicate), []
    # A gentle fit draws its retain prompts and windows from streams of their own.
    pick = random.Random(RETAIN_SEED + replicate)
    window_rng = random.Random(WINDOW_SEED + replicate)
    with adapters:
        for step in range(steps):
            batch = rng.sample(family.train, min(BATCH, len(family.train)))
            step_retain = retain
            if gentle and retain is not None:
                k = pick.sample(range(len(retain[0])), min(gentle.retain_per_step, len(retain[0])))
                step_retain = ([retain[0][i] for i in k], retain[1][k])
            loss = objective(model, tokenizer, batch, step_retain, lam)
            if gentle and gentle.mu:
                rows = window_rng.sample(range(len(gentle.windows)), gentle.per_step)
                windows = gentle.windows[rows]
                with adapters.paused(), torch.no_grad():
                    base = torch.log_softmax(model(windows).logits.float(), -1)
                loss = loss + gentle.mu * corpus_kl(model, base, windows)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            if stop is not None and (step + 1) % CHECK_EVERY == 0 and right_share(
                model, tokenizer, family.train) >= stop:  # fmt: skip
                break
    return losses


@torch.no_grad()
def right_share(model, tokenizer, items: list[Item]) -> float:
    """The share of ``items`` whose top token is the right unit.

    Args:
        model: The model, with any change hooked in.
        tokenizer: Its tokenizer.
        items: The prompts.

    Returns:
        The share, or 0.0 for no items.
    """
    from openinterpretability.fix.family import top_tokens

    if not items:
        return 0.0
    got = top_tokens(model, tokenizer, [i.prompt for i in items])
    return sum(t == token(tokenizer, i.right) for t, i in zip(got, items, strict=True)) / len(items)


def fit_trained(runner, arm: str, family: Family, layout: Layout, lam: float, rank: int,
                steps: int = STEPS, gentle: Gentle | None = None,
                chosen: list[Site] | None = None, replicate: int = 0,
                objective=fit_loss) -> Fit:  # fmt: skip
    """Fit arm ``arm`` (A to D) at one λ and rank.

    Args:
        runner: The base model's runner.
        arm: ``A``, ``B``, ``C`` or ``D``.
        family: The family.
        layout: Where the arms act.
        lam: The weight of the retain KL term.
        rank: The rank of each change.
        steps: The optimiser steps.
        gentle: The settings of a gentle fit, or None for a plain fit.
        chosen: The sites to change, in place of the arm's own.
        objective: Batch loss to use during training.
        replicate: The training replicate (:func:`train`).

    Returns:
        The fit, with its factors and losses.
    """
    from openinterpretability.patches.graph import Graph

    graph = Graph(runner.model)
    device = next(runner.model.parameters()).device
    where = chosen if chosen is not None else sites(arm, graph, layout, rank)
    adapters = Adapters(graph, where, rank, SEED + replicate).to(device)
    losses = train(
        runner,
        adapters,
        family,
        lam,
        steps,
        gentle=gentle,
        replicate=replicate,
        objective=objective,
    )
    ops = [(s.target, *adapters.delta(i)) for i, s in enumerate(adapters.sites)]
    return Fit(arm, {"lambda": lam, "rank": rank}, ops, losses)
