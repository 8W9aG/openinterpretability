"""The pure steps of the base-to-instruct patch: KL, positions, poles and passes (#5140).

``scripts/base_instruct_patch.py`` runs the models and writes the rows. These functions need
no model, so tests reach them directly.
"""

from __future__ import annotations

import random

import torch

DRAWS, SEED = 5, 0  # random draws for each layer, and the seed of the conversations
LAYER_GROUP = 7  # layers read together, so that the activations fit in RAM
EARLY = (1, 10)  # response tokens 2 to 10, 0-based


def kl_per_position(target: torch.Tensor, patched: torch.Tensor) -> torch.Tensor:
    """KL(target ‖ patched) of the next-token distributions at each position.

    Args:
        target: The instruct model's logits, ``[seq, vocab]``.
        patched: The patched base model's logits, ``[seq, vocab]``.

    Returns:
        The KL at each position, ``[seq]``.

    Examples:
        >>> same = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
        >>> kl_per_position(same, same).tolist()
        [0.0, 0.0]
    """
    log_p = torch.log_softmax(target.float(), -1)  # float32: MPS has no float64
    log_q = torch.log_softmax(patched.float(), -1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def response_means(kl: torch.Tensor, start: int, end: int) -> tuple[float, float]:
    """The mean KL over the predictions of response tokens ``start`` to ``end``, all and early.

    The logits at position ``i`` predict token ``i + 1``, so the response's predictions are
    at ``start - 1`` to ``end - 2``.

    Args:
        kl: The KL at each position.
        start: The first response token's position.
        end: One past the last response token.

    Returns:
        The mean over every response token, and over response tokens 2 to 10.

    Examples:
        >>> response_means(torch.arange(10.0), 4, 8)
        (4.5, 5.0)
    """
    over = kl[start - 1 : end - 1]
    early = over[EARLY[0] : EARLY[1]]
    return float(over.mean()), float(early.mean()) if early.numel() else float("nan")


def template_positions(tokens: list[str]) -> list[int]:
    """The positions of the chat template's own tokens in a conversation (#6606).

    They are each ``<|im_start|>`` and ``<|im_end|>``, the role word after an ``<|im_start|>``,
    and the newline after a role word or after an ``<|im_end|>``. Minder et al. (2025) find the
    chat difference concentrated on such tokens.

    Args:
        tokens: The conversation's tokens, as the tokenizer spells them.

    Returns:
        The positions, in order.

    Examples:
        >>> start, end = "<|im_start|>", "<|im_end|>"
        >>> template_positions([start, "user", "Ċ", "Hi", end, "Ċ", start, "assistant", "Ċ", "Yo"])
        [0, 1, 2, 4, 5, 6, 7, 8]
    """
    found: set[int] = set()
    for i, piece in enumerate(tokens):
        if piece == "<|im_start|>":
            found.update(range(i, min(i + 3, len(tokens))))  # the marker, the role, the newline
        elif piece == "<|im_end|>":
            found.add(i)
            if i + 1 < len(tokens) and tokens[i + 1].startswith("Ċ"):
                found.add(i + 1)
    return sorted(found)


def read_means(kl: torch.Tensor, read: torch.Tensor) -> tuple[float, float]:
    """The mean KL over the predictions at ``read``, twice: the early part is not defined there.

    Args:
        kl: The KL at each position.
        read: The positions to read.

    Returns:
        The mean, twice, so that a row has the same shape as one from :func:`response_means`.

    Examples:
        >>> read_means(torch.arange(10.0), torch.tensor([1, 3]))
        (2.0, 2.0)
    """
    mean = float(kl[read].mean())
    return mean, mean


def random_poles(width: int, exclude: set[tuple[int, str]], count: int, seed: int) -> list:
    """``count`` poles of a layer drawn with ``seed``, none of them in ``exclude``.

    Args:
        width: The layer's neurons.
        exclude: The ``(neuron, pole)`` pairs not to draw.
        count: How many to draw.
        seed: The draw's seed.

    Returns:
        The ``(neuron, pole)`` pairs.

    Examples:
        >>> random_poles(3, {(0, "positive")}, 5, 0) == random_poles(3, {(0, "positive")}, 5, 0)
        True
        >>> (0, "positive") in random_poles(3, {(0, "positive")}, 5, 0)
        False
    """
    pool = [(n, p) for n in range(width) for p in ("positive", "negative") if (n, p) not in exclude]
    return random.Random(seed).sample(pool, min(count, len(pool)))


def patch_poles(poles: list, source: torch.Tensor, positions: torch.Tensor | None = None):
    """An intervention that gives each pole of ``poles`` its activation in ``source``.

    A positive pole takes the source's positive part and keeps its own negative part, and a
    negative pole the reverse (``hooks.replace_pole``). Positions past the end of
    ``source`` keep the base activation. A neuron with both poles takes the whole source
    activation. With ``positions``, only those positions are
    patched (#6606).

    Args:
        poles: The ``(neuron, pole)`` pairs.
        source: The instruct activation of the layer, ``[seq, width]``.
        positions: The positions to patch, or None for every position.

    Returns:
        The intervention, for ``hooks``'s ``interventions``.

    Examples:
        >>> base = torch.tensor([[[1.0, -1.0], [2.0, -2.0]]])
        >>> src = torch.tensor([[-3.0, 3.0], [4.0, -4.0]])
        >>> patch_poles([(0, "positive"), (1, "negative")], src)(base).tolist()
        [[[0.0, 0.0], [4.0, -4.0]]]
        >>> patch_poles([(0, "positive"), (0, "negative")], src)(base).tolist()
        [[[-3.0, -1.0], [4.0, -2.0]]]
        >>> patch_poles([(0, "positive")], src, torch.tensor([1]))(base).tolist()
        [[[1.0, -1.0], [4.0, -2.0]]]
    """
    by_pole = {p: torch.tensor(sorted({n for n, q in poles if q == p}), dtype=torch.long)
               for p in ("positive", "negative")}  # fmt: skip

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """The base activation with the poles' parts swapped.

        Args:
            act: The layer's activation, ``[1, seq, width]``.

        Returns:
            The patched activation.
        """
        out = act.clone()
        n = min(act.shape[1], source.shape[0])
        rows = torch.arange(n) if positions is None else positions[positions < n]
        rows = rows.to(act.device)[:, None]
        for pole, index in by_pole.items():
            if not index.numel():
                continue
            cols = index.to(act.device)[None, :]
            here, src = out[0, rows, cols], source[rows.cpu(), cols.cpu()].to(act.device, act.dtype)
            if pole == "positive":
                out[0, rows, cols] = here.clamp(max=0) + src.clamp(min=0)
            else:
                out[0, rows, cols] = here.clamp(min=0) + src.clamp(max=0)
        return out

    return intervene


def conditions(poles: list, width: int, layer: int) -> dict[str, list]:
    """Each condition's poles at one layer: verified, the random draws and every neuron.

    Args:
        poles: The layer's VERIFIED ``(neuron, pole)`` pairs.
        width: The layer's neurons.
        layer: The layer, which seeds the random draws.

    Returns:
        The poles of each condition, by name.
    """
    out = {
        "verified": poles,
        "all": [(n, p) for n in range(width) for p in ("positive", "negative")],
    }
    for draw in range(DRAWS):
        out[f"random{draw}"] = random_poles(
            width, set(poles), len(poles), SEED + 1000 * layer + draw
        )
    return out


def rows_per_pass(seq: int, vocab: int, budget: int) -> int:
    """How many rows of ``seq`` float32 logits over ``vocab`` fit in ``budget`` bytes, at least 1.

    Args:
        seq: The conversation's tokens.
        vocab: The vocabulary's size.
        budget: The bytes.

    Returns:
        The rows.
    """
    return max(1, budget // (seq * vocab * 4))


def layer_at_base(act: torch.Tensor, at_base: torch.Tensor, positions: torch.Tensor | None):
    """The instruct activation with the layer at its base activation, at ``positions``.

    Args:
        act: The instruct activation, ``[1, seq, width]``.
        at_base: The base activation of the layer, ``[seq, width]``.
        positions: The positions to put at base, or None for every position.

    Returns:
        The activation ``[1, seq, width]``.

    Examples:
        >>> act = torch.zeros(1, 3, 1)
        >>> layer_at_base(act, torch.ones(3, 1), torch.tensor([1]))[0, :, 0].tolist()
        [0.0, 1.0, 0.0]
        >>> layer_at_base(act, torch.ones(3, 1), None)[0, :, 0].tolist()
        [1.0, 1.0, 1.0]
    """
    if positions is None:
        return at_base[None].to(act.device, act.dtype)
    out = act.clone()
    out[0, positions] = at_base[positions].to(act.device, act.dtype)
    return out


def partner(lengths: list[int], i: int) -> int:
    """Another conversation at least as long as conversation ``i``, or the longest other one.

    Args:
        lengths: Each conversation's length.
        i: The conversation.

    Returns:
        The next such conversation after ``i``, in order.

    Examples:
        >>> partner([5, 3, 9, 4], 0), partner([5, 3, 9, 4], 2), partner([5, 3, 9, 4], 3)
        (2, 0, 0)
    """
    n = len(lengths)
    later = [(i + k) % n for k in range(1, n)]
    return next(
        (j for j in later if lengths[j] >= lengths[i]), max(later, key=lambda j: lengths[j])
    )


def groups(layers: list[int], size: int = LAYER_GROUP) -> list[list[int]]:
    """``layers`` in runs of at most ``size``, in order.

    Args:
        layers: The layers.
        size: The most layers in a run.

    Returns:
        The runs.

    Examples:
        >>> groups([0, 1, 2, 3, 4], 2)
        [[0, 1], [2, 3], [4]]
    """
    return [layers[i : i + size] for i in range(0, len(layers), size)]


def finished(rows: list[dict]) -> tuple[set[int], bool]:
    """The layers that the rows of an earlier, stopped run already cover (#6606).

    Args:
        rows: The rows that the run wrote.

    Returns:
        The layers with rows, and whether the base model alone has a row.

    Examples:
        >>> rows = [{"table": "setup"}, {"table": "kl", "layer": 3}]
        >>> finished(rows + [{"table": "kl", "layer": None}])
        ({3}, True)
        >>> finished([])
        (set(), False)
    """
    kl = [r for r in rows if r.get("table") == "kl"]
    return {r["layer"] for r in kl if r["layer"] is not None}, any(r["layer"] is None for r in kl)
