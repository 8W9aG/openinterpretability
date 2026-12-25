"""LayerNorm intervention, residual statistic, and route slope helpers for ``ln_offset.py``."""

from __future__ import annotations

import click
import torch
from torch import nn

from openinterpretability.harness.attention_kernels import exact_attention_grads

KINDS = ("full", "shrink", "shift")
DIRECTIONS = ("mean", "mlp", "random", "per_token")
ROUTES = ("final", "blocks", "all")
BATCH = 16


class Offset(nn.Module):
    """``ln_f`` with an offset added to its input, in one of :data:`KINDS`.

    Args:
        norm: Wrapped LayerNorm module.
        kind: Intervention mode from :data:`KINDS`.
        offset: Constant or per-token offset tensor, or ``None`` for no offset.
    """

    def __init__(self, norm: nn.LayerNorm, kind: str, offset: torch.Tensor | None):
        super().__init__()
        self.norm, self.kind, self.offset = norm, kind, offset
        self.shrinks: list[float] = []  # mean divisor without the offset over the divisor with it

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The LayerNorm of ``x`` with the offset, in the way that ``kind`` says.

        Args:
            x: Input activation tensor to normalize.

        Returns:
            Normalized tensor after applying the configured offset intervention.
        """
        if self.offset is None:
            return self.norm(x)
        c = self.offset
        if c.dim() == 2:  # one direction for each token
            c = c[: x.shape[0] * x.shape[1]].reshape(x.shape)
        moved = x + c
        with torch.no_grad():
            ratio = (x.var(-1, unbiased=False) + self.norm.eps) / (
                moved.var(-1, unbiased=False) + self.norm.eps
            )
            self.shrinks.append(float(ratio.sqrt().mean()))
        if self.kind == "full":
            return self.norm(moved)
        source = x if self.kind == "shrink" else moved
        scale_from = moved if self.kind == "shrink" else x
        centred = source - source.mean(-1, keepdim=True)
        std = (scale_from.var(-1, unbiased=False, keepdim=True) + self.norm.eps).sqrt()
        return centred / std * self.norm.weight + self.norm.bias


@torch.no_grad()
def residual_stats(model, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The mean input to ``ln_f`` over tokens, the MLPs' summed mean output, and the spread.

    The spread is the mean norm of each token's input to ``ln_f`` minus the mean.

    Args:
        model: Transformer language model to inspect.
        ids: Batched token ID tensor of evaluation windows.

    Returns:
        Tuple of mean ``ln_f`` input, summed MLP mean output, and mean residual spread.
    """
    seen, mlp = [], []
    hooks = [
        model.transformer.ln_f.register_forward_pre_hook(
            lambda _m, args: seen.append(args[0].reshape(-1, args[0].shape[-1]).float().cpu())
        )
    ]
    for block in model.transformer.h:
        hooks.append(
            block.mlp.register_forward_hook(
                lambda _m, _a, out: mlp.append(out.reshape(-1, out.shape[-1]).float().mean(0).cpu())
            )
        )
    for batch in ids.split(BATCH):
        model(batch.to(next(model.parameters()).device))
    for hook in hooks:
        hook.remove()
    x = torch.cat(seen)
    mean = x.mean(0)
    batches = len(ids.split(BATCH))
    mlp_mean = torch.stack(mlp).sum(0) / batches  # summed over layers, averaged over batches
    return mean, mlp_mean, float((x - mean).norm(dim=-1).mean())


@torch.no_grad()
def measure(model, ids: torch.Tensor) -> dict:
    """The loss and the mean entropy of the next-token distribution.

    Args:
        model: Transformer language model to evaluate.
        ids: Batched token ID tensor of evaluation windows.

    Returns:
        Dict with ``"loss"`` and ``"entropy"`` averages per token.
    """
    device = next(model.parameters()).device
    loss, entropy, count = 0.0, 0.0, 0
    for batch in ids.split(BATCH):
        batch = batch.to(device)
        logits = model(batch).logits[:, :-1].float()
        logp = logits.log_softmax(-1)
        target = batch[:, 1:]
        n = target.numel()
        loss += float(-logp.gather(-1, target.unsqueeze(-1)).sum())
        entropy += float(-(logp.exp() * logp).sum())
        count += n
    return {"loss": loss / count, "entropy": entropy / count}


def offsets(direction: str, means: dict, norm: float, tokens: int) -> torch.Tensor:
    """An offset of norm ``norm``: one vector, or one for each of ``tokens`` tokens.

    Args:
        direction: Offset direction name from :data:`DIRECTIONS`.
        means: Measured ``"mean"`` and ``"mlp"`` residual vectors.
        norm: Target L2 norm of each offset vector.
        tokens: Number of token vectors to generate for ``"per_token"``.

    Returns:
        Offset tensor scaled to ``norm``.
    """
    width = means["mean"].shape[0]
    generator = torch.Generator().manual_seed(0)
    if direction in ("mean", "mlp"):
        unit = means[direction] / means[direction].norm()
    elif direction == "random":
        unit = torch.randn(width, generator=generator)
        unit = unit / unit.norm()
    else:
        unit = torch.randn(tokens, width, generator=generator)
        unit = unit / unit.norm(dim=-1, keepdim=True)
    return unit * norm


@torch.no_grad()
def layer_means(model, ids: torch.Tensor) -> list[torch.Tensor]:
    """Each MLP's mean output over the tokens of ``ids``.

    Args:
        model: Transformer language model to inspect.
        ids: Batched token ID tensor of evaluation windows.

    Returns:
        List of mean MLP output vectors, one per transformer block.
    """
    sums, count = [0.0] * len(model.transformer.h), 0
    outs: list = []
    hooks = [
        block.mlp.register_forward_hook(lambda _m, _a, out, i=i: outs.append((i, out)))
        for i, block in enumerate(model.transformer.h)
    ]
    for batch in ids.split(BATCH):
        outs.clear()
        model(batch.to(next(model.parameters()).device))
        for i, out in outs:
            sums[i] = sums[i] + out.reshape(-1, out.shape[-1]).float().sum(0).cpu()
        count += batch.numel()
    for hook in hooks:
        hook.remove()
    return [total / count for total in sums]


def readers(model, layer: int, route: str) -> list[tuple[nn.Module, str]]:
    """The LayerNorms, as (parent, name), that read layer ``layer``'s output on ``route``.

    The blocks after ``layer`` read it through ``ln_1`` and ``ln_2``, and the head
    through ``ln_f``.

    Args:
        model: Transformer language model to inspect.
        layer: Source block index whose output is tracked.
        route: Reader group name from :data:`ROUTES`.

    Returns:
        List of ``(parent_module, attr_name)`` pairs for the target LayerNorms.
    """
    found = []
    if route in ("blocks", "all"):
        for block in model.transformer.h[layer + 1 :]:
            found += [(block, "ln_1"), (block, "ln_2")]
    if route in ("final", "all"):
        found.append((model.transformer, "ln_f"))
    return found


def _site_slope(model, ids: torch.Tensor, sites: list, kind: str, unit: torch.Tensor) -> float:
    """d(loss)/dε per token, with ``unit × ε`` added at each LayerNorm in ``sites``.

    Args:
        model: Transformer language model to differentiate through.
        ids: Batched token ID tensor of evaluation windows.
        sites: List of ``(parent, attr)`` LayerNorm locations to wrap.
        kind: Intervention mode from :data:`KINDS`.
        unit: Unit-scale offset vector differentiated with respect to ``eps``.

    Returns:
        Mean per-token loss derivative with respect to ``eps``.
    """
    device = next(model.parameters()).device
    originals = [getattr(parent, attr) for parent, attr in sites]
    eps = torch.zeros((), device=device, requires_grad=True)
    d_loss, count = 0.0, 0
    for batch in ids.split(BATCH):
        batch = batch.to(device)
        for (parent, attr), norm in zip(sites, originals, strict=True):
            setattr(parent, attr, Offset(norm, kind, unit * eps))
        with exact_attention_grads(device):
            logp = model(batch).logits[:, :-1].float().log_softmax(-1)
            target = batch[:, 1:]
            loss = -logp.gather(-1, target.unsqueeze(-1)).sum()
            d_loss += float(torch.autograd.grad(loss, eps)[0])
        count += target.numel()
    for (parent, attr), norm in zip(sites, originals, strict=True):
        setattr(parent, attr, norm)
    return d_loss / count


def route_slopes(model, name: str, ids: torch.Tensor, spread: float) -> list[dict]:
    """d(loss)/dε for each layer's MLP mean output as an offset ε × spread, by route and kind.

    A route is the set of LayerNorms that see the offset. Every other reader sees the
    residual stream as it is. The kinds are those of :class:`Offset`.

    Args:
        model: Transformer language model to evaluate.
        name: Model label written to each output row.
        ids: Batched token ID tensor of evaluation windows.
        spread: Mean deviation norm used to scale each layer's offset.

    Returns:
        List of route slope result dicts ready for JSONL output.
    """
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    rows = []
    for layer, mean in enumerate(layer_means(model, ids)):
        unit = (mean / mean.norm() * spread).to(device)
        for route in ROUTES:
            sites = readers(model, layer, route)
            if not sites:  # the last layer: no later block reads it
                continue
            for kind in KINDS:
                rows.append(
                    {
                        "part": "ln_offset_route",
                        "model": name,
                        "layer": layer,
                        "route": route,
                        "kind": kind,
                        "loss_slope": _site_slope(model, ids, sites, kind, unit),
                        "mean_norm": float(mean.norm()),
                        "spread": spread,
                    }
                )
        click.echo(f"  routes of L{layer} done", err=True)
    for p in model.parameters():
        p.requires_grad_(True)
    return rows
