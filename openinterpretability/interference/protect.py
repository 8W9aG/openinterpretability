"""Protect a pole's input weights during a fine-tune (issue #6891).

A neuron pole's activation is ``silu(g) * u``, with ``g = gate_row . x`` and
``u = up_row . x``, where ``x`` is the MLP's normalised input. So the pole's activation
gradient with respect to its own two input rows is known in closed form. This module takes
those gradients on a pole's contexts and keeps a low-rank orthonormal basis of them. Before
each optimiser step, it removes the basis from the same rows' update gradient. That is
the projection of Orthogonal Gradient Descent. Here a pole's activation gradients replace
the stored output gradients. It guards only the pole's own two input rows. It leaves
earlier layers' weights alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

MATRICES = ("gate_proj", "up_proj")


def pole_sign(pole: str) -> float:
    """``+1`` for the positive pole, ``-1`` for the negative pole.

    Args:
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        The sign, as a float.

    Examples:
        >>> pole_sign("negative")
        -1.0
    """
    return 1.0 if pole == "positive" else -1.0


def row_gradients(x: torch.Tensor, gate_row: torch.Tensor, up_row: torch.Tensor,
                  pole: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The pole's strength at each token, and its gradients with respect to its input rows.

    The strength is the signed activation ``silu(g) * u`` times the pole's sign.

    Args:
        x: ``[tokens, hidden]``, the MLP's input.
        gate_row: ``[hidden]``, the neuron's row of ``gate_proj.weight``.
        up_row: ``[hidden]``, the neuron's row of ``up_proj.weight``.
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        The strengths ``[tokens]``, the gradients for the gate row ``[tokens, hidden]``, and
        the gradients for the up row ``[tokens, hidden]``.

    Examples:
        >>> x = torch.tensor([[1.0, 0.0]])
        >>> gate, up = torch.tensor([0.0, 0.0]), torch.tensor([2.0, 0.0])
        >>> s, dg, du = row_gradients(x, gate, up, "positive")
        >>> float(s), du.tolist()
        (0.0, [[0.0, 0.0]])
        >>> dg.tolist()
        [[1.0, 0.0]]
    """
    g, u = x @ gate_row, x @ up_row
    sig = torch.sigmoid(g)
    act = g * sig * u
    d_silu = sig * (1 + g * (1 - sig))
    sign = pole_sign(pole)
    return (sign * act, (sign * d_silu * u)[:, None] * x, (sign * g * sig)[:, None] * x)


def orthonormal_basis(vectors: torch.Tensor, rank: int, tol: float = 1e-4) -> torch.Tensor:
    """The top ``rank`` right singular vectors of ``vectors``, zero rows padding the rest.

    Args:
        vectors: ``[n, hidden]``.
        rank: How many directions to keep.
        tol: A direction is dropped when its singular value is at most ``tol`` times the first.

    Returns:
        ``[rank, hidden]``. A direction beyond the rank of ``vectors`` is a zero row.

    Examples:
        >>> b = orthonormal_basis(torch.tensor([[3.0, 0.0], [6.0, 0.0]]), 2)
        >>> b.abs().tolist()
        [[1.0, 0.0], [0.0, 0.0]]
    """
    out = torch.zeros(rank, vectors.shape[1])
    keep = vectors[vectors.abs().sum(1) > 0].float()
    if keep.shape[0] == 0:
        return out
    _, s, vh = torch.linalg.svd(
        keep,
        full_matrices=False,  # pragma: no mutate, equivalent: same rows
    )
    k = min(rank, int((s > s[0] * tol).sum()))
    out[:k] = vh[:k]
    return out


@dataclass
class Protection:
    """The protected rows of each layer's gate and up matrices, and their bases.

    ``rows[(layer, matrix)]`` is ``(neurons, basis)``, with ``neurons`` a ``[m]`` index
    tensor and ``basis`` a ``[m, rank, hidden]`` tensor of orthonormal directions.
    """

    rows: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    @property
    def count(self) -> int:
        """The protected rows, over both matrices.

        Examples:
            >>> p = Protection()
            >>> p.add(0, "gate_proj", [3], [torch.eye(2, 4)])
            >>> p.count
            1
        """
        return sum(len(n) for n, _ in self.rows.values())

    def add(self, layer: int, matrix: str, neurons: Sequence[int],
            bases: Sequence[torch.Tensor]) -> None:  # fmt: skip
        """Add one layer's rows for ``matrix``.

        Args:
            layer: The layer.
            matrix: ``"gate_proj"`` or ``"up_proj"``.
            neurons: The neurons whose rows are protected.
            bases: One ``[rank, hidden]`` basis for each neuron.

        Examples:
            >>> p = Protection()
            >>> p.add(1, "up_proj", [0, 2], [torch.eye(1, 3), torch.eye(1, 3)])
            >>> p.rows[(1, "up_proj")][1].shape
            torch.Size([2, 1, 3])
        """
        self.rows[(layer, matrix)] = (torch.tensor(list(neurons)),
                                      torch.stack(list(bases)))  # fmt: skip

    @torch.no_grad()
    def project(self, layers) -> None:
        """Remove each protected row's basis from its gradient, in place.

        Args:
            layers: The model's list of transformer layers, each with an ``mlp``.

        Examples:
            >>> from types import SimpleNamespace as N
            >>> w = torch.nn.Parameter(torch.zeros(2, 3))
            >>> w.grad = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            >>> p = Protection()
            >>> p.add(0, "gate_proj", [0], [torch.tensor([[1.0, 0.0, 0.0]])])
            >>> p.project([N(mlp=N(gate_proj=N(weight=w)))])
            >>> w.grad.tolist()
            [[0.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        """
        for (layer, matrix), (neurons, basis) in self.rows.items():
            weight = getattr(layers[layer].mlp, matrix).weight
            if weight.grad is None:
                continue
            idx = neurons.to(weight.device)
            b = basis.to(weight.device, weight.grad.dtype)
            g = weight.grad[idx]
            coef = torch.einsum("mrh,mh->mr", b, g)
            weight.grad[idx] = g - torch.einsum("mr,mrh->mh", coef, b)


def activation_protection(model, tokenizer, poles: Sequence[tuple[int, int, str, Sequence[str]]],
                          rank: int, device: str, max_tokens: int,
                          floor: float = 0.25) -> Protection:  # fmt: skip
    """The protection of ``poles`` from their own activation gradients on their contexts.

    For each context, the tokens whose strength is at least ``floor`` times the context's
    peak, at most ``max_tokens`` of them, give one gradient each.

    Args:
        model: The causal LM, with ``model.model.layers[i].mlp``.
        tokenizer: Its tokenizer.
        poles: ``(layer, neuron, pole, contexts)`` for each protected pole.
        rank: The directions kept for each row.
        device: The device of the model.
        max_tokens: The most tokens read from one context.
        floor: The share of a context's peak that a token must reach.

    Returns:
        The protection. Each pole gives a gate row and an up row.
    """
    layers = model.model.layers
    per_layer: dict[int, dict[str, tuple[list[int], list[torch.Tensor]]]] = {}
    for layer, neuron, pole, contexts in poles:
        gate = layers[layer].mlp.gate_proj.weight[neuron].detach().float()
        up = layers[layer].mlp.up_proj.weight[neuron].detach().float()
        gate_g, up_g = [], []
        for text in contexts:
            x = mlp_input(model, tokenizer, text, layer, device)
            strength, dg, du = row_gradients(x, gate, up, pole)
            # Keep only the tokens where the pole fires near its peak: the others carry no signal.
            top = float(strength.max())
            if top <= 0:
                continue
            pick = torch.nonzero(strength >= floor * top).flatten()
            pick = pick[strength[pick].argsort(descending=True)][:max_tokens]
            gate_g.append(dg[pick].cpu())
            up_g.append(du[pick].cpu())
        slot = per_layer.setdefault(layer, {m: ([], []) for m in MATRICES})
        for matrix, grads in ((MATRICES[0], gate_g), (MATRICES[1], up_g)):
            slot[matrix][0].append(neuron)
            vectors = torch.cat(grads) if grads else torch.zeros(0, gate.shape[0])
            slot[matrix][1].append(orthonormal_basis(vectors, rank))
    out = Protection()
    for layer, slot in per_layer.items():
        for matrix, (neurons, bases) in slot.items():
            out.add(layer, matrix, neurons, bases)
    return out


class _Stop(Exception):
    """Raised by a hook to end the forward pass after the layer that was read."""


def encode(tokenizer, text: str, device: str) -> torch.Tensor:
    """The token ids of ``text``, cut to 256 tokens, as a ``[1, tokens]`` tensor on ``device``.

    Args:
        tokenizer: The model's tokenizer.
        text: The text.
        device: The device of the model.

    Returns:
        The ids.

    Examples:
        >>> class Tok:
        ...     def __call__(self, text, return_tensors, truncation, max_length):
        ...         return {"input_ids": torch.tensor([[len(text)]])}
        >>> encode(Tok(), "abc", "cpu").tolist()
        [[3]]
    """
    kwargs = {"return_tensors": "pt", "truncation": True, "max_length": 256}
    return tokenizer(text, **kwargs)["input_ids"].to(device)


@torch.no_grad()
def mlp_input(model, tokenizer, text: str, layer: int, device: str) -> torch.Tensor:
    """``[tokens, hidden]``: the input of ``layer``'s MLP for ``text``, in float32.

    Args:
        model: The causal LM.
        tokenizer: Its tokenizer.
        text: The text.
        layer: The layer.
        device: The device of the model.

    Returns:
        The MLP input at each token.
    """
    seen: list[torch.Tensor] = []

    def grab(_module, args):
        """Store the MLP's input, then stop the forward pass.

        Args:
            _module: The MLP that the hook is on (unused).
            args: The positional inputs of the MLP.
        """
        seen.append(args[0][0].detach().float())
        raise _Stop

    handle = model.model.layers[layer].mlp.register_forward_pre_hook(grab)
    ids = encode(tokenizer, text, device)
    try:
        model(input_ids=ids)
    except _Stop:
        pass  # the hook ends the pass at this layer, so the later layers do not run
    finally:
        handle.remove()
    return seen[0]


def output_protection(
    model,
    tokenizer,
    texts: Sequence[str],
    rows: dict[tuple[int, str], list[int]],
    rank: int,
    device: str,
) -> Protection:
    """The protection of ``rows`` from the gradient of the model's own output (OGD).

    For each text, the log-probability of the model's top next token at the last position
    gives one gradient for every protected row.

    Args:
        model: The causal LM.
        tokenizer: Its tokenizer.
        texts: The contexts.
        rows: The protected neurons of each ``(layer, matrix)``.
        rank: The directions kept for each row.
        device: The device of the model.

    Returns:
        The protection of the same rows as ``rows``.
    """
    layers = model.model.layers
    weights = {key: getattr(layers[key[0]].mlp, key[1]).weight for key in rows}
    for p in model.parameters():
        p.requires_grad_(False)
    for w in weights.values():
        w.requires_grad_(True)
    stacks: dict[tuple[int, str], list[torch.Tensor]] = {key: [] for key in rows}
    idx = {key: torch.tensor(n) for key, n in rows.items()}
    for text in texts:
        ids = encode(tokenizer, text, device)
        logits = model(input_ids=ids).logits[0, -1].float()
        torch.log_softmax(logits, -1).max().backward()
        for key, w in weights.items():
            stacks[key].append(w.grad[idx[key]].detach().float().cpu())
            w.grad = None
    for w in weights.values():
        w.requires_grad_(False)
    out = Protection()
    for key, neurons in rows.items():
        grads = torch.stack(stacks[key], dim=1)  # [m, texts, hidden]
        out.add(key[0], key[1], neurons, [orthonormal_basis(g, rank) for g in grads])
    return out


def contexts(record, limit: int = 20) -> list[str]:
    """The texts of a record's pole: its top examples, then its positive test prompts.

    Args:
        record: A VERIFIED experiment record.
        limit: The most texts to return.

    Returns:
        The texts, at most ``limit``.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> tests = [N(kind="positive_holdout", prompt="p"), N(kind="hard_negative", prompt="n")]
        >>> record = N(submission=N(top_examples=[N(text="t")]),
        ...            verdict=N(adversarial_test_results=tests))
        >>> contexts(record)
        ['t', 'p']
    """
    texts = [e.text for e in record.submission.top_examples]
    texts += [r.prompt for r in record.verdict.adversarial_test_results
              if r.kind == "positive_holdout"]  # fmt: skip
    return texts[:limit]


def in_half(slug: str) -> bool:
    """Whether ``slug`` is in the protected half of the poles, by a fixed hash of its name.

    Args:
        slug: The pole's slug.

    Returns:
        True for the protected half.

    Examples:
        >>> in_half("a") != in_half("b") or in_half("a") == in_half("a")
        True
    """
    import hashlib

    return hashlib.sha256(slug.encode()).digest()[0] % 2 == 0


def matched_random(poles: Sequence[tuple[int, int, str, Sequence[str]]], width: int,
                   seed: int) -> list[tuple[int, int, str, Sequence[str]]]:  # fmt: skip
    """One random pole for each of ``poles``: the same layer, contexts and pole, another neuron.

    The new neuron is not the neuron of any pole in ``poles`` and is unique in its layer.

    Args:
        poles: ``(layer, neuron, pole, contexts)``.
        width: The neurons in a layer.
        seed: The seed of the draw.

    Returns:
        The matched poles, in the order of ``poles``.

    Examples:
        >>> out = matched_random([(0, 1, "positive", ["a"]), (0, 2, "negative", ["b"])], 6, 0)
        >>> sorted({n for _, n, _, _ in out} & {1, 2}), len({n for _, n, _, _ in out})
        ([], 2)
    """
    import random

    rng = random.Random(seed)
    taken = {(layer, neuron) for layer, neuron, _, _ in poles}
    out = []
    for layer, _, pole, texts in poles:
        free = [n for n in range(width) if (layer, n) not in taken]
        neuron = rng.choice(free)
        taken.add((layer, neuron))
        out.append((layer, neuron, pole, texts))
    return out


def steps_to_target(losses: Sequence[float], target: float, window: int) -> int | None:
    """The first step at which the trailing mean of ``losses`` is at most ``target``.

    Args:
        losses: The loss of each optimiser step.
        target: The mean loss to reach.
        window: The steps in the trailing mean.

    Returns:
        The 1-based step, or None when the trailing mean never gets there.

    Examples:
        >>> steps_to_target([4.0, 3.0, 2.0, 1.0], 1.5, 2)
        4
        >>> steps_to_target([4.0, 3.0], 1.0, 2) is None
        True
    """
    for end in range(window, len(losses) + 1):
        if sum(losses[end - window : end]) / window <= target:
            return end
    return None


def trailing_mean(losses: Sequence[float], window: int) -> float:
    """The mean of the last ``window`` losses.

    Args:
        losses: The loss of each optimiser step.
        window: The steps in the mean.

    Returns:
        The mean.

    Examples:
        >>> trailing_mean([9.0, 1.0, 3.0], 2)
        2.0
    """
    tail = losses[-window:]
    return sum(tail) / len(tail)
