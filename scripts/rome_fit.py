"""ROME's fit of one fact, batched, with the parts of the edit's size kept apart (#15703).

``rome_keep.fit_value`` runs each prompt alone. The prompts have only two lengths, so
:func:`fit` runs the prompts of one length as one batch. The loss, the optimiser and the
clamp are the same. :func:`fit` also returns δ, the unedited output and the clamp's limit.
``rome_growth`` needs these. It can also take a fixed limit in place of the usual one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rome_keep import CLAMP, KL_WEIGHT, V_LR, V_STEPS, down  # noqa: E402

from openinterpretability.harness.attention_kernels import exact_attention_grads  # noqa: E402


def prompt_batches(tokenizer, ctxs, relation: str, device) -> list[tuple[torch.Tensor, int]]:
    """The prompts of one fact, one batch for each length and subject position.

    Args:
        tokenizer: The model's tokenizer.
        ctxs: The ``(prefix ids, subject ids)`` pairs, from ``rome_keep.contexts``.
        relation: The relation's text.
        device: The device of the batches.

    Returns:
        ``(ids, position)`` pairs. The position is that of the subject's last token.
    """
    rel_ids = tokenizer(relation)["input_ids"]
    groups: dict[tuple[int, int], list[list[int]]] = {}
    for prefix, subject in ctxs:
        ids, pos = prefix + subject + rel_ids, len(prefix) + len(subject) - 1
        groups.setdefault((len(ids), pos), []).append(ids)
    return [(torch.tensor(rows, device=device), pos) for (_, pos), rows in groups.items()]


def read_at(model, module, batches, output: bool) -> torch.Tensor:
    """The mean, over all prompts, of a module's input or output at the subject's last token.

    Args:
        model: The model, as it is now.
        module: The module to read.
        batches: From :func:`prompt_batches`.
        output: Read the module's output. If false, read its first input.
    """
    got = []

    def keep(_m, args, out) -> None:
        """Keep the module's input or output, and leave the output as it is.

        Args:
            _m: The module.
            args: Its positional inputs.
            out: Its output, a tensor or a tuple that starts with one.
        """
        value = (out[0] if isinstance(out, tuple) else out) if output else args[0]
        got.append(value.detach()[:, pos])

    hook = module.register_forward_hook(keep)
    try:
        with torch.no_grad():
            for ids, pos in batches:  # noqa: B007 - keep() reads pos
                model(ids)
    finally:
        hook.remove()
    return torch.cat(got).mean(0)


def _logp(model, ids: torch.Tensor, pos: int, delta: torch.Tensor, layer: int) -> torch.Tensor:
    """The last token's log-probabilities, with ``delta`` added to the MLP output at ``pos``.

    Args:
        model: The model.
        ids: The prompts, ``[batch, seq]``.
        pos: The position of the subject's last token.
        delta: The vector to add.
        layer: The layer.
    """

    def add(_m, _args, out):
        """The projection's output with ``delta`` added at ``pos``.

        Args:
            _m: The module.
            _args: Its positional inputs.
            out: Its output.
        """
        out = out.clone()
        out[:, pos] = out[:, pos] + delta
        return out

    hook = down(model, layer).register_forward_hook(add)
    try:
        return torch.log_softmax(model(ids).logits[:, -1], -1)
    finally:
        hook.remove()


def fit(model, tokenizer, ctxs, fact, layer: int, limit: float | None = None) -> dict:
    """k*, the unedited output and the fitted δ of one fact, as ``rome_keep.fit_value`` fits them.

    Args:
        model: The model, as the earlier edits left it.
        tokenizer: Its tokenizer.
        ctxs: The contexts, from ``rome_keep.contexts``.
        fact: ``(subject, relation, object)``.
        layer: The layer whose MLP output δ is added to.
        limit: The largest norm of δ, or None for ROME's :data:`CLAMP` times the norm of the
            output now.

    Returns:
        ``key``, ``out`` (the MLP's mean output at the subject), ``delta`` and ``limit``.
        v* is ``out + delta``.
    """
    subject, relation, obj = fact
    device = next(model.parameters()).device
    batches = prompt_batches(tokenizer, ctxs, relation, device)
    target, count = tokenizer(obj)["input_ids"][0], len(ctxs)
    subject_ids = tokenizer(" " + subject)["input_ids"]
    essence = torch.tensor([subject_ids + tokenizer(" is a")["input_ids"]], device=device)
    pos0 = len(subject_ids) - 1
    key = read_at(model, down(model, layer), batches, output=False)
    out = read_at(model, down(model, layer), batches, output=True)
    # δ starts at 0, so the first step sees the model as it is.
    delta = torch.zeros_like(out, requires_grad=True)
    with torch.no_grad():
        base = _logp(model, essence, pos0, torch.zeros_like(out), layer)
    limit = float(CLAMP * out.norm()) if limit is None else limit
    optimizer = torch.optim.Adam([delta], lr=V_LR)
    for _ in range(V_STEPS):
        with exact_attention_grads(device):
            kl = (base.exp() * (base - _logp(model, essence, pos0, delta, layer))).sum()
            loss = KL_WEIGHT * kl
            for ids, pos in batches:
                loss = loss - _logp(model, ids, pos, delta, layer)[:, target].sum() / count
            optimizer.zero_grad()
            loss.backward()
        optimizer.step()
        with torch.no_grad():  # the cap: δ is scaled back when it grows past the limit
            if delta.norm() > limit:
                delta.mul_(limit / delta.norm())
    return {"key": key, "out": out, "delta": delta.detach(), "limit": limit}
