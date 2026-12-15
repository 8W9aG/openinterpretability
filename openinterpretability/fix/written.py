"""Arm G: written keyed neurons added to one MLP, with no gradients (#13278, #5220 §3).

One ReLU neuron is written for each right unit in the fit set, at the first fact layer. Its
input direction separates wrong copies of that unit from other wrong copies, right copies and
corpus tokens. Its bias holds the ReLU silent on negatives, letting through at most
:data:`~openinterpretability.fix.gated.FALSE_OPEN` of each negative group. Its output direction
reads the model's unembedding: the right unit minus the mean of the copied units seen with it,
scaled by :data:`SCALE`. The fix-proposer subagent chose the layer, key and value recipe,
threshold and gain from fit-split evidence, with no gradients. The fit is one ``add_neurons``
op of the patch format.
"""

from __future__ import annotations

import torch

from openinterpretability.fix.family import Family, Fit, Layout, token
from openinterpretability.fix.gated import CORPUS_NEGATIVES, FALSE_OPEN, cut

SCALE = 16.0  # output norm of each written neuron, chosen by the fix-proposer (#13278)
MIN_STEP = 1e-3  # floor on the median active excess, so scaling never divides by zero


def key_direction(pos: torch.Tensor, negatives: list[torch.Tensor]) -> torch.Tensor:
    """Unit direction from the mean of the negative group means to the positive mean.

    Args:
        pos: Positive states, ``[n, d]``.
        negatives: Non-empty list of negative state tensors, each ``[m, d]``.

    Returns:
        Unit vector, ``[d]``.

    Examples:
        >>> p = torch.tensor([[3.0, 0.0], [1.0, 0.0]])
        >>> key_direction(p, [torch.tensor([[0.0, 0.0]])]).tolist()
        [1.0, 0.0]
    """
    neg_mean = sum(g.float().mean(0) for g in negatives) / len(negatives)
    return torch.nn.functional.normalize(pos.float().mean(0) - neg_mean, dim=0)


def key_params(pos: torch.Tensor, negatives: list[torch.Tensor],
               share: float = FALSE_OPEN) -> tuple[torch.Tensor, float]:  # fmt: skip
    """Key weight and bias for one written ReLU neuron, scaled so active positives average 1.

    Args:
        pos: Positive states, ``[n, d]``.
        negatives: Negative state groups, each ``[m, d]``.
        share: Most of each negative group allowed to open.

    Returns:
        ``(w_in, b_in)`` with ``w_in`` of shape ``[d]`` and scalar ``b_in``.

    Examples:
        >>> p = torch.tensor([[3.0, 0.0], [5.0, 0.0]])
        >>> w, b = key_params(p, [torch.tensor([[1.0, 0.0]])], share=0.0)
        >>> (p @ w + b).tolist()
        [1.0, 2.0]
    """
    w = key_direction(pos, negatives)
    threshold = max(cut(g.float() @ w, share) for g in negatives)
    excess = torch.relu(pos.float() @ w - threshold)
    active = excess[excess > 0]
    step = max(float(active.median()) if len(active) else 1.0, MIN_STEP)
    return w / step, -threshold / step


def value_direction(unembed: torch.Tensor, right: int, copied: list[int],
                    scale: float = SCALE) -> torch.Tensor:  # fmt: skip
    """Output vector for one written neuron: right unembedding minus mean copied unembeddings.

    Args:
        unembed: The model's output embedding matrix, ``[vocab, d]``.
        right: Token id of the right unit.
        copied: Token ids of the copied units seen with ``right``, or empty.
        scale: Norm of the returned vector.

    Returns:
        Output vector, ``[d]``.

    Examples:
        >>> u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        >>> value_direction(u, 0, [], scale=2.0).tolist()
        [2.0, 0.0]
    """
    vec = unembed[right].float()
    if copied:
        vec = vec - unembed[copied].float().mean(0)
    return torch.nn.functional.normalize(vec, dim=0) * scale


def fit_written(runner, family: Family, layout: Layout, windows: torch.Tensor,
                scale: float = SCALE) -> Fit:  # fmt: skip
    """Write one keyed ReLU neuron per right unit at the first fact layer, with no gradients.

    Args:
        runner: The base model's runner.
        family: The family. Its train prompts give the units and positive states, and its
            retain prompts are right-copy negatives.
        layout: Where the arms act. The neurons sit at the first fact layer.
        windows: Corpus windows. Their first tokens are corpus negatives.
        scale: Output norm of each written neuron.

    Returns:
        The fit, with one ``(target, W_in, b_in, W_out)`` op and ``kind="written"``.
    """
    from openinterpretability.fix.gated import last_states, window_states

    model, tokenizer = runner.model, runner.tokenizer
    layer = layout.fact_layers[0]
    hook_in, hook_out = f"blocks.{layer}.mlp.hook_in", f"blocks.{layer}.mlp.hook_out"
    train_states = last_states(model, tokenizer, [i.prompt for i in family.train], hook_in)
    right_states = (
        last_states(model, tokenizer, [i.prompt for i in family.retain], hook_in)
        if family.retain
        else None
    )
    corpus_states = window_states(model, windows, hook_in, CORPUS_NEGATIVES)
    unembed = model.get_output_embeddings().weight.detach().float()
    units = sorted({i.right for i in family.train})
    w_ins, b_ins, w_outs = [], [], []
    for unit in units:
        pos_idx = [k for k, item in enumerate(family.train) if item.right == unit]
        other_idx = [k for k, item in enumerate(family.train) if item.right != unit]
        negatives = [corpus_states]
        if right_states is not None:
            negatives.append(right_states)
        if other_idx:
            negatives.append(train_states[other_idx])
        w_in, b_in = key_params(train_states[pos_idx], negatives)
        copied = sorted({token(tokenizer, family.train[k].copied) for k in pos_idx})
        w_ins.append(w_in)
        b_ins.append(b_in)
        w_outs.append(value_direction(unembed, token(tokenizer, unit), copied, scale))
    w_in_t = torch.stack(w_ins).cpu()
    b_in_t = torch.tensor(b_ins)
    w_out_t = torch.stack(w_outs, dim=1).cpu()
    return Fit("G", {"layer": layer, "units": len(units), "scale": scale},
               [(hook_out, w_in_t, b_in_t, w_out_t)], kind="written")  # fmt: skip
