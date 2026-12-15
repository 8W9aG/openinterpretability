"""Arm I: a mechanism-gated corrector after the last layer (#13278, #5220 §3).

The corrector is a residual MLP block after the model's last block, as in arm K
(``fix/layer.py``). A gate multiplies its output at each position. The gate is a linear
probe on the same residual stream. It is fitted as #5233's ``logistic_corpus`` probe was.
Wrong copies are positives, and right copies and corpus tokens are negatives. Its threshold lets at
most :data:`FALSE_OPEN` of the fitted right copies and corpus tokens through, read from
out-of-fold scores. #5233 found no usable gate inside the network, so the corrector sits
after the last layer. The maintainer chose on 2026-12-14 to build the arm although #5220's
gate condition did not hold.

The fit is two ops of the patch format: a ``gate`` op (``linear_probe``, hard output) and an
``add_layer`` op that names it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from openinterpretability.fix.family import SEED, Family, Fit, encode
from openinterpretability.fix.layer import LAYER_LR, STOP_SHARE, NewLayer

FALSE_OPEN = 0.05  # the most of the fitted negatives that the gate may let through
CORPUS_NEGATIVES = 2000  # corpus tokens that the gate fits on as negatives, as in #5233
GATE_L2 = 1e-2  # the weight of the probe's L2 penalty, as in #5233
GATE_FOLDS = 5  # out-of-fold scores set the threshold
CHUNK = 64  # prompts in each forward pass


@dataclass
class Gate:
    """A linear probe on raw residual states: it opens where ``x·w + b > threshold``.

    Attributes:
        hook: The hook point that the probe reads.
        w: The weights, ``[hidden]``.
        b: The bias.
        threshold: The score above which the gate opens.
    """

    hook: str
    w: torch.Tensor
    b: float
    threshold: float

    def opens(self, x: torch.Tensor) -> torch.Tensor:
        """1.0 where the gate opens on ``x`` (``[..., hidden]``), else 0.0.

        Args:
            x: Residual states.

        Returns:
            The gate's output, ``[...]``.

        Examples:
            >>> g = Gate("h", torch.tensor([1.0, 0.0]), 0.0, 0.5)
            >>> g.opens(torch.tensor([[1.0, 5.0], [0.2, 9.0]])).tolist()
            [1.0, 0.0]
        """
        return ((x.float() @ self.w.to(x.device) + self.b) > self.threshold).float()

    def op_params(self) -> dict:
        """The gate as the ``params`` of a ``gate`` op.

        Returns:
            A ``linear_probe`` function with a hard output.

        Examples:
            >>> p = Gate("h", torch.tensor([1.0]), 0.5, 2.0).op_params()
            >>> p["function"]["kind"], p["function"]["input"], p["output"], p["threshold"]
            ('linear_probe', 'h', 'hard', 2.0)
        """
        probe = {"kind": "linear_probe", "input": self.hook, "w": self.w, "b": self.b}
        return {"function": probe, "output": "hard", "threshold": self.threshold}


def logistic(x: torch.Tensor, y: torch.Tensor, l2: float = GATE_L2) -> tuple[torch.Tensor, float]:
    """An L2-regularised logistic regression with balanced groups: weights and bias.

    Args:
        x: The features, one row per example, standardised.
        y: 1.0 for a positive, 0.0 for a negative.
        l2: The weight of the L2 penalty.

    Returns:
        The weights and the bias.

    Examples:
        >>> x = torch.tensor([[2.0], [1.5], [-1.0], [-2.0]])
        >>> w, b = logistic(x, torch.tensor([1.0, 1.0, 0.0, 0.0]))
        >>> bool(w[0] > 0)
        True
    """
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    weight = torch.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def step():
        """One LBFGS evaluation of the loss and its gradient.

        Returns:
            The loss.
        """
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y, weight=weight)
        loss = loss + l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(step)
    return w.detach(), float(b.detach())


def cut(neg: torch.Tensor, share: float = FALSE_OPEN) -> float:
    """The score that at most ``share`` of the negatives' scores ``neg`` are above.

    Args:
        neg: The negatives' scores.
        share: The share allowed above it.

    Returns:
        The threshold.

    Examples:
        >>> cut(torch.arange(100.0))
        94.0
    """
    ranked = neg.sort(descending=True).values
    return float(ranked[min(len(ranked) - 1, int(share * len(ranked)))])


def fit_gate(pos: torch.Tensor, right: torch.Tensor, corpus: torch.Tensor, hook: str,
             folds: int = GATE_FOLDS) -> Gate:  # fmt: skip
    """Fit the gate on wrong copies ``pos``, right copies ``right`` and corpus tokens.

    The probe fits on standardised states, and the scaling is folded into ``w`` and ``b``,
    so that the gate reads raw states. The threshold is the higher of the two cuts on
    out-of-fold scores: one for the right copies and one for the corpus tokens.

    Args:
        pos: Wrong-copy states, ``[n, hidden]``.
        right: Right-copy states, ``[m, hidden]``.
        corpus: Corpus token states, ``[c, hidden]``.
        hook: The hook point that the states come from.
        folds: The folds of the out-of-fold scores.

    Returns:
        The gate.
    """
    x = torch.cat([pos, right, corpus]).float().cpu()
    y = torch.cat([torch.ones(len(pos)), torch.zeros(len(right) + len(corpus))])
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / std
    fold = torch.arange(len(x)) % folds
    oof = torch.empty(len(x))
    for k in range(folds):
        w, b = logistic(z[fold != k], y[fold != k])
        oof[fold == k] = z[fold == k] @ w + b
    w, b = logistic(z, y)
    n, m = len(pos), len(right)
    threshold = max(cut(oof[n : n + m]), cut(oof[n + m :]))
    raw_w = w / std
    return Gate(hook, raw_w, b - float(mean @ raw_w), threshold)


@torch.no_grad()
def last_states(model, tokenizer, prompts: list[str], hook: str) -> torch.Tensor:
    """The states at ``hook`` at each prompt's last position, ``[n, hidden]``.

    Args:
        model: The model.
        tokenizer: Its tokenizer.
        prompts: The prompts.
        hook: The hook point.

    Returns:
        One row for each prompt.
    """
    from openinterpretability.patches.graph import Graph, hook_point

    seen: list[torch.Tensor] = []
    handle = hook_point(Graph(model), hook, lambda x: seen.append(x.detach().float()) or None)
    device = next(model.parameters()).device
    rows = []
    try:
        for i in range(0, len(prompts), CHUNK):
            ids, mask, last = encode(tokenizer, prompts[i : i + CHUNK], device)
            model(input_ids=ids, attention_mask=mask)
            rows.append(seen.pop()[torch.arange(len(last), device=device), last])
    finally:
        handle.remove()
    return torch.cat(rows)


@torch.no_grad()
def window_states(model, windows: torch.Tensor, hook: str, tokens: int) -> torch.Tensor:
    """The states at ``hook`` of the first ``tokens`` tokens of ``windows``, ``[tokens, hidden]``.

    Args:
        model: The model.
        windows: Corpus windows, ``[n, length]``.
        hook: The hook point.
        tokens: How many tokens to keep.

    Returns:
        One row for each token, in window order.
    """
    from openinterpretability.patches.graph import Graph, hook_point

    seen: list[torch.Tensor] = []
    handle = hook_point(Graph(model), hook, lambda x: seen.append(x.detach().float()) or None)
    rows, have = [], 0
    try:
        for i in range(len(windows)):
            if have >= tokens:
                break
            model(input_ids=windows[i : i + 1])
            rows.append(seen.pop()[0])
            have += rows[-1].shape[0]
    finally:
        handle.remove()
    return torch.cat(rows)[:tokens]


class GatedLayer(NewLayer):
    """Arm K's new layer, with its output multiplied by ``gate`` at each position.

    The gate reads the block's output before the new layer adds to it, as the patch format's
    gate recorders do.

    Args:
        graph: The model's canonical graph.
        layer: The block that the corrector follows.
        width: Hidden units of the corrector.
        hidden: The residual stream's width.
        gate: The gate.
        seed: The seed of W1's random start.
    """

    def __init__(self, graph, layer: int, width: int, hidden: int, gate: Gate,
                 seed: int = SEED):  # fmt: skip
        super().__init__(graph, layer, width, hidden, seed)
        self.gate = gate

    def term(self, out: torch.Tensor) -> torch.Tensor:
        """The corrector's output where the gate opens, and zero elsewhere.

        Args:
            out: The block's output, ``[batch, positions, hidden]``.

        Returns:
            The gated term, as float32.
        """
        return super().term(out) * self.gate.opens(out).unsqueeze(-1)


def fit_gated(runner, family: Family, windows: torch.Tensor, lam: float, steps: int,
              gentle=None, replicate: int = 0) -> Fit:  # fmt: skip
    """Fit arm I: a gate after the last block, then a corrector behind it.

    Args:
        runner: The base model's runner.
        family: The family. Its train prompts are the positives, its retain prompts the
            right copies.
        windows: Corpus windows. The first :data:`CORPUS_NEGATIVES` tokens are negatives.
        lam: The weight of the retain KL term.
        steps: The most optimiser steps.
        gentle: The settings of a gentle fit, or None for a plain fit.
        replicate: The training replicate.

    Returns:
        The fit, with one ``(target, params, gate)`` op and ``kind="corrector"``.
    """
    from openinterpretability.fix.arms import train
    from openinterpretability.patches.graph import Graph

    model, tokenizer = runner.model, runner.tokenizer
    graph = Graph(model)
    layer = len(graph.layers) - 1
    hook = f"blocks.{layer}.hook_resid_post"
    gate = fit_gate(last_states(model, tokenizer, [i.prompt for i in family.train], hook),
                    last_states(model, tokenizer, [i.prompt for i in family.retain], hook),
                    window_states(model, windows, hook, CORPUS_NEGATIVES), hook)  # fmt: skip
    w_out = graph.weight(f"blocks.{layer}.mlp.W_out")
    device = next(model.parameters()).device
    new = GatedLayer(graph, layer, int(w_out.shape[1]), int(w_out.shape[0]), gate,
                     SEED + replicate).to(device)  # fmt: skip
    losses = train(runner, new, family, lam, steps, gentle=gentle, replicate=replicate,
                   lr=LAYER_LR, stop=STOP_SHARE)  # fmt: skip
    params = {k: t.detach() for k, t in zip(("W1", "b1", "W2", "b2"), new.parameters(),
                                            strict=True)}  # fmt: skip
    return Fit("I", {"lambda": lam, "layer": layer, "steps": len(losses)},
               [(new.target, params, gate)], losses, kind="corrector")  # fmt: skip
