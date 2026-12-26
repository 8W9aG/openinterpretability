"""Plants of one attention head and one neuron, for long-span rules (issue #9081).

The first two ground-truth studies planted one neuron. A rule that no layer holds
linearly on the MLP input ("inside quotes", "inside brackets") needs context from earlier
tokens. Here one head of GPT-2 small, at layer ``La``, is rewritten as well, and the neuron
sits in the next layer. The head's query, key, value and output slices are fitted by
gradient descent, so that the neuron's logistic probe reads the label rule. The rest of
the model is frozen. This is ALTA's idea (``docs/literature/alta.md``) in a fitted form:
the head copies context, and the neuron reads it.
"""

from __future__ import annotations

import contextlib

import torch

from openinterpretability.harness.attention_kernels import exact_attention_grads

HEAD_DIM = 64


class _Stop(Exception):
    """Raised by the capture hook, to stop the forward pass after the layer that is read."""


def head_slices(model, layer: int, head: int) -> dict:
    """The tensors of one head of GPT-2: its query, key and value columns, and output rows.

    Args:
        model: A Hugging Face GPT-2 language model.
        layer: Zero-based layer of the head.
        head: Zero-based index of the head in the layer.

    Returns:
        Map with ``qkv_w`` ``[d_model, 3 * 64]``, ``qkv_b`` ``[3 * 64]`` and ``o_w``
        ``[64, d_model]``. They are copies.
    """
    attn = model.transformer.h[layer].attn
    cols = _columns(attn.c_attn.weight.shape[0], head)
    return {
        "qkv_w": attn.c_attn.weight.data[:, cols].clone(),
        "qkv_b": attn.c_attn.bias.data[cols].clone(),
        "o_w": attn.c_proj.weight.data[head * HEAD_DIM : (head + 1) * HEAD_DIM].clone(),
    }


def _columns(d_model: int, head: int) -> torch.Tensor:
    """The column indices of a head in GPT-2's fused ``c_attn`` (query, key, value blocks).

    Args:
        d_model: The model width, which is the size of each block.
        head: Zero-based index of the head.
    """
    base = torch.arange(head * HEAD_DIM, (head + 1) * HEAD_DIM)
    return torch.cat([base, base + d_model, base + 2 * d_model])


def set_head(model, layer: int, head: int, state: dict) -> None:
    """Write ``state`` (from ``head_slices``) into one head of the model, in place.

    Args:
        model: A Hugging Face GPT-2 language model.
        layer: Zero-based layer of the head.
        head: Zero-based index of the head in the layer.
        state: The head's tensors, as ``head_slices`` returns them.
    """
    attn = model.transformer.h[layer].attn
    cols = _columns(attn.c_attn.weight.shape[0], head)
    attn.c_attn.weight.data[:, cols] = state["qkv_w"].to(attn.c_attn.weight)
    attn.c_attn.bias.data[cols] = state["qkv_b"].to(attn.c_attn.bias)
    attn.c_proj.weight.data[head * HEAD_DIM : (head + 1) * HEAD_DIM] = state["o_w"].to(
        attn.c_proj.weight
    )


def probe_inputs(model, ids: list[int], layer: int, grad: bool = False) -> torch.Tensor:
    """What the MLP of ``layer`` reads for one document, ``[tokens - 1, d_model]``.

    The first token is left out. The forward pass stops at that MLP.

    Args:
        model: A Hugging Face GPT-2 language model.
        ids: The document's token ids.
        layer: Zero-based layer whose MLP input is captured.
        grad: Whether to keep the graph, so that the head can be fitted through it.

    Returns:
        The MLP input of each token but the first.
    """
    seen = []
    # A forward hook cannot read the input and also stop the pass, so the hook raises.

    def capture(_module, args):
        """Keep the MLP input, then stop the forward pass.

        Args:
            _module: The hooked MLP (unused).
            args: The positional inputs of the MLP.
        """
        seen.append(args[0][0, 1:])
        raise _Stop

    handle = model.transformer.h[layer].mlp.register_forward_pre_hook(capture)
    device = model.transformer.wte.weight.device
    try:
        with torch.set_grad_enabled(grad), contextlib.suppress(_Stop):
            model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        handle.remove()
    return seen[0]


def fit_head(
    model,
    docs: list[list[int]],
    labels: torch.Tensor,
    fit: torch.Tensor,
    layer: int,
    head: int,
    epochs: int = 3,
    lr: float = 2e-3,
    seed: int = 0,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Fit one head and a probe on the next layer's MLP input, so that the probe reads ``labels``.

    Only the head's slices and the probe move. The model is left as it was, with the head
    as it was. The caller installs the fitted head.

    Args:
        model: A Hugging Face GPT-2 language model, on its device.
        docs: The documents, as token ids.
        labels: Whether each token (first tokens left out) matches the rule.
        fit: The mask of the fit tokens, in the same order as ``labels``.
        layer: Zero-based layer of the head. The probe reads the MLP of ``layer + 1``.
        head: Zero-based index of the head in the layer.
        epochs: How many passes over the fit documents.
        lr: The learning rate of Adam.
        seed: Seed of the document order.

    Returns:
        Tuple of the head's fitted tensors, the probe's weight and its bias.
    """
    device = model.transformer.wte.weight.device
    # Adam moves every tensor that it holds, so a gradient mask keeps all but one head fixed.
    attn = model.transformer.h[layer].attn
    start = head_slices(model, layer, head)
    cols = _columns(attn.c_attn.weight.shape[0], head)
    offsets = torch.tensor([0, *(len(ids) - 1 for ids in docs)]).cumsum(0)
    in_fit = [bool(fit[offsets[d]]) for d in range(len(docs))]
    w = torch.zeros(attn.c_attn.weight.shape[0], device=device, requires_grad=True)
    b = torch.zeros((), device=device, requires_grad=True)
    train = [attn.c_attn.weight, attn.c_attn.bias, attn.c_proj.weight]
    originals = [p.data.clone() for p in train]
    model.requires_grad_(False)
    for p in train:
        p.requires_grad_(True)
    masks = _masks(attn, head, cols)
    opt = torch.optim.Adam([*train, w, b], lr=lr)
    order = [d for d, flag in enumerate(in_fit) if flag]
    gen = torch.Generator().manual_seed(seed)
    try:
        for _ in range(epochs):
            for d in torch.randperm(len(order), generator=gen).tolist():
                doc = order[d]
                y = labels[offsets[doc] : offsets[doc + 1]].float().to(device)
                # The fused CUDA kernels give wrong gradients through attention (#8774).
                with exact_attention_grads(device):
                    x = probe_inputs(model, docs[doc], layer + 1, grad=True)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
                    opt.zero_grad()
                    loss.backward()
                for p, m in zip(train, masks, strict=True):
                    p.grad *= m
                opt.step()
        fitted = head_slices(model, layer, head)
    finally:
        for p, o in zip(train, originals, strict=True):
            p.data.copy_(o)
            p.requires_grad_(False)
    set_head(model, layer, head, start)
    return fitted, w.detach().cpu(), b.detach().cpu()


def _masks(attn, head: int, cols: torch.Tensor) -> list[torch.Tensor]:
    """The 0/1 masks that keep a gradient only inside one head's slices.

    Args:
        attn: The layer's GPT-2 attention module.
        head: Zero-based index of the head.
        cols: The head's columns in ``c_attn``, from ``_columns``.
    """
    qkv_w = torch.zeros_like(attn.c_attn.weight)
    qkv_w[:, cols] = 1
    qkv_b = torch.zeros_like(attn.c_attn.bias)
    qkv_b[cols] = 1
    o_w = torch.zeros_like(attn.c_proj.weight)
    o_w[head * HEAD_DIM : (head + 1) * HEAD_DIM] = 1
    return [qkv_w, qkv_b, o_w]
