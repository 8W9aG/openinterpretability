"""MEMIT edits of one fact at a time, over a range of layers (#15703).

MEMIT (Meng et al., 2023) finds a target hidden state z for the last layer L of its range,
at the subject's last token. It then goes up through the range. Layer l takes the share
(z − h_L) / (L − l + 1) of what remains, and the keys and h_L are read again after each
layer. For one fact, the update of a layer is r uᵀ with u = (λC + kkᵀ)⁻¹k.

pythia adds the MLP's output straight into the block's output. So a δ on layer L's MLP
output is the same change as a δ on its hidden state, and ROME's fit gives z. With a range
of one layer and λ = 0, the edit is ROME's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import changed  # noqa: E402
from rome_fit import fit, prompt_batches, read_at  # noqa: E402
from rome_keep import CLAMP, contexts, down, param_name, random_rank_one  # noqa: E402

HIDDEN_CAP = 0.75  # MEMIT's clamp_norm_factor in the authors' code, times ‖h_L‖
CAPS = ("hidden", "output")  # MEMIT's own cap on δ, or ROME's: 4 times the MLP output's norm
LAYER_SEED_STEP = 100_000  # keeps the random draws of two layers of one edit apart


def factor(cov: torch.Tensor) -> torch.Tensor:
    """The Cholesky factor of C in float64 on the CPU, for the solves of a whole sequence.

    Args:
        cov: The second moment C, with its ridge, ``[hidden, hidden]``.
    """
    return torch.linalg.cholesky(cov.cpu().double())


def memit_u(chol: torch.Tensor, key: torch.Tensor, lam: float) -> torch.Tensor:
    """U = (λC + kkᵀ)⁻¹k, so that an update r uᵀ writes the share uᵀk of r at k.

    By the Sherman–Morrison formula, u = c / (λ + kᵀc) with c = C⁻¹k.

    Args:
        chol: From :func:`factor`.
        key: k, ``[hidden]``.
        lam: MEMIT's λ, the weight of the old keys.

    Examples:
        >>> k = torch.tensor([2.0, 0.0])
        >>> u = memit_u(torch.eye(2).double(), k, 4.0)
        >>> u.tolist(), float(u @ k)
        ([0.25, 0.0], 0.5)
    """
    k = key.cpu().double()
    c = torch.cholesky_solve(k[:, None], chol)[:, 0]
    return (c / (lam + k @ c)).float()


def edit_fact(model, tokenizer, ctxs, fact, layers: list[int], chols: dict, lam: float,
              change: dict, cap: str = "hidden",
              hold_scale: float | None = None) -> list[tuple]:  # fmt: skip
    """One fact's MEMIT edit, on the model as the earlier edits left it.

    Args:
        model: The base model. It is put back as it was.
        tokenizer: Its tokenizer.
        ctxs: The contexts, from ``rome_keep.contexts``.
        fact: ``(subject, relation, object)``.
        layers: The edited layers, in ascending order.
        chols: From :func:`factor`, by layer.
        lam: λ.
        change: The earlier edits' summed change, by parameter name. This edit is added to it.
        hold_scale: Multiplier of the base cap, or None to use the current model.
        cap: ``hidden`` caps δ at :data:`HIDDEN_CAP` times the norm of the hidden state after
            the last layer, as the authors' code does. ``output`` caps it as ROME does.

    Returns:
        The ``(r, u, k)`` of each layer, on the CPU.
    """
    last, block = layers[-1], model.gpt_neox.layers[layers[-1]]
    batches = prompt_batches(tokenizer, ctxs, fact[1], next(model.parameters()).device)
    # Read the base before the accumulated changes enter the model.
    if hold_scale is not None:
        module, multiplier = (block, HIDDEN_CAP) if cap == "hidden" else (down(model, last), CLAMP)
        limit = hold_scale * multiplier * float(read_at(model, module, batches, output=True).norm())
    with changed(model, change):
        hidden = read_at(model, block, batches, output=True)
        if hold_scale is None:
            limit = HIDDEN_CAP * float(hidden.norm()) if cap == "hidden" else None
        goal = hidden + fit(model, tokenizer, ctxs, fact, last, limit)["delta"]
    parts = []
    for layer in layers:
        with changed(model, change):
            resid = (goal - read_at(model, block, batches, output=True)) / (last - layer + 1)
            key = read_at(model, down(model, layer), batches, output=False)
        resid, key = resid.cpu(), key.cpu()
        u = memit_u(chols[layer], key, lam)
        change[param_name(layer)] = change[param_name(layer)] + torch.outer(resid, u)
        parts.append((resid, u, key))
    return parts


def zero_change(model, layers: list[int]) -> dict[str, torch.Tensor]:
    """A zero change of each layer's output matrix, on the CPU, by parameter name.

    Args:
        model: The model.
        layers: The edited layers.
    """
    return {param_name(lay): torch.zeros_like(down(model, lay).weight, device="cpu")
            for lay in layers}  # fmt: skip


def fit_sequence(model, tokenizer, facts, ctx_windows, layers: list[int], chols: dict, lam: float,
                 done: list | None = None, save=None, cap: str = "hidden",
                 hold_scale: float | None = None) -> list:  # fmt: skip
    """Fit each fact's MEMIT edit in turn.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        facts: The facts, in the order of the sequence.
        ctx_windows: Corpus batches that give the fit's prefixes.
        layers: The edited layers, in ascending order.
        chols: From :func:`factor`, by layer.
        lam: λ.
        done: The edits fitted before, to continue from.
        save: Called with the list after each edit.
        hold_scale: Multiplier of the base cap, or None to use the current model.
        cap: One of :data:`CAPS`.

    Returns:
        Each edit's :func:`edit_fact`, in order.
    """
    edits, change = list(done or []), zero_change(model, layers)
    for parts in edits:
        for layer, (resid, u, _) in zip(layers, parts, strict=True):
            change[param_name(layer)] += torch.outer(resid, u)
    for fact in facts[len(edits) :]:
        ctxs = contexts(tokenizer, ctx_windows, fact[0])
        parts = edit_fact(model, tokenizer, ctxs, fact, layers, chols, lam, change, cap, hold_scale)
        edits.append(parts)
        if save is not None:
            save(edits)
    return edits


def deltas_at(edits: list, layers: list[int], counts, kind: str, null_seed: int) -> dict:
    """The summed change after ``n`` edits, at each index ``n - 1`` for ``n`` in ``counts``.

    Args:
        edits: From :func:`fit_sequence`.
        layers: The edited layers.
        counts: The edit counts to keep. A count of 0 is left out.
        kind: ``random`` for random rank-one edits, each with its layer's norms.
        null_seed: The n-th random edit (from 0) at the last layer is drawn with
            ``null_seed + n``, as in ``rome_sequence.deltas``.

    Returns:
        ``{n - 1: {parameter name: change}}``.
    """
    out, total = {}, {}
    for i, parts in enumerate(edits):
        for layer, (resid, u, _) in zip(layers, parts, strict=True):
            a, b = resid, u
            if kind == "random":
                seed = null_seed + i + LAYER_SEED_STEP * (layers[-1] - layer)
                a, b = random_rank_one(resid, u, seed)
            name, step = param_name(layer), torch.outer(a, b)
            total[name] = total[name] + step if name in total else step
        if i + 1 in counts:
            out[i] = dict(total)
    return out


def fact_rows(facts: list, edits: list) -> list[dict]:
    """A ``fact`` row for each edit: its norm, and each layer's norm, residual and write.

    Args:
        facts: The facts.
        edits: Their edits, from :func:`fit_sequence`.
    """
    rows = []
    for i, (fact, parts) in enumerate(zip(facts, edits, strict=True)):
        norms = [float(r.norm() * u.norm()) for r, u, _ in parts]
        rows.append({"table": "fact", "index": i, "subject": fact[0], "object": fact[2].strip(),
                     "edit_norm": round(sum(n * n for n in norms) ** 0.5, 6),
                     "layer_norms": [round(n, 6) for n in norms],
                     "resid_norms": [round(float(r.norm()), 6) for r, _, _ in parts],
                     "written": [round(float(u @ k), 6) for _, u, k in parts]})  # fmt: skip
    return rows
