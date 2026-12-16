"""A top-k skip transcoder with an AuxK loss, exported as a JumpReLU.

``train_transcoders.py`` trains one per layer. The method and its sources are in that
script's docstring.
"""

from __future__ import annotations

import torch
from torch import nn


class TopKTranscoder(nn.Module):
    """Trains on inputs and outputs scaled to an average norm of sqrt(d).

    Args:
        d_in: Input dimension of each MLP activation vector.
        d_out: Output dimension of each MLP output vector.
        n: Number of dictionary latents in the transcoder.
        k: Active latent count kept per token by top-k selection.
        k_aux: Auxiliary latent count used to revive dead latents.
        generator: Random generator for initializing decoder directions.
    """

    def __init__(self, d_in: int, d_out: int, n: int, k: int, k_aux: int, generator):
        super().__init__()
        w_dec = torch.randn(n, d_out, generator=generator)
        w_dec /= w_dec.norm(dim=-1, keepdim=True)
        self.w_dec = nn.Parameter(w_dec)
        self.w_enc = nn.Parameter(
            w_dec.T.clone() if d_in == d_out else torch.randn(d_in, n, generator=generator)
        )
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.b_dec = nn.Parameter(torch.zeros(d_out))
        self.w_skip = nn.Parameter(torch.zeros(d_out, d_in))
        self.k, self.k_aux = k, k_aux
        self.register_buffer("idle", torch.zeros(n, dtype=torch.long))  # tokens since it fired
        self.register_buffer("scale_in", torch.tensor(0.0))
        self.register_buffer("scale_out", torch.tensor(0.0))

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        """The latents' pre-activations for ``x``.

        Args:
            x: Scaled MLP input tensor.
        """
        return x @ self.w_enc + self.b_enc

    def loss(self, x: torch.Tensor, y: torch.Tensor, dead_after: int, aux_coef: float) -> dict:
        """The top-k reconstruction loss plus the AuxK loss, and its parts.

        Args:
            x: Scaled MLP input tensor for the batch.
            y: Scaled MLP output target tensor for the batch.
            dead_after: Token count without firing before a latent counts as dead.
            aux_coef: Weight on the AuxK loss term.
        """
        pre = self.pre(x)
        top = pre.topk(self.k, dim=-1)
        acts = torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())
        linear = self.b_dec + x @ self.w_skip.T
        recon = acts @ self.w_dec + linear
        error = y - recon
        mse = error.pow(2).sum(-1).mean()
        fired = (acts > 0).any(0)
        self.idle += x.shape[0]
        self.idle[fired] = 0
        dead = self.idle > dead_after
        aux = torch.zeros((), device=x.device)
        if dead.any():  # dead latents learn to explain what the live ones miss
            k_aux = min(self.k_aux, int(dead.sum()))
            masked = pre.masked_fill(~dead, -torch.inf).topk(k_aux, dim=-1)
            # No ReLU: a dead latent's pre-activation is usually negative, and a ReLU
            # would zero the very gradient that is meant to revive it.
            aux_acts = torch.zeros_like(pre).scatter(-1, masked.indices, masked.values)
            target = error.detach()
            aux_err = (aux_acts @ self.w_dec - target).pow(2).sum(-1).mean()
            aux = aux_err / target.pow(2).sum(-1).mean().clamp(min=1e-8)
        variance = (y - y.mean(0)).pow(2).sum(-1).mean()
        return {
            "loss": mse / variance + aux_coef * aux,
            "fvu": float((mse / variance).detach()),
            "dead": float(dead.float().mean()),
        }

    @torch.no_grad()
    def renorm(self) -> None:
        """Scale each decoder row to unit norm."""
        self.w_dec /= self.w_dec.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def threshold_for(self, x: torch.Tensor) -> float:
        """Return the one JumpReLU threshold that keeps as many pre-activations as top-k.

        The pre-activations are of these T tokens. Top-k keeps the positive values among
        each token's k largest. When each token has at least k positive values, top-k
        keeps k·T values, and the converted L0 is k on average. When fewer are positive,
        top-k keeps fewer, and the threshold keeps that many. Then the threshold stays
        above 0 (#13657). A threshold of 0 would fire every positive latent.

        Args:
            x: Scaled held-out MLP input tensor.

        Raises:
            ValueError: No pre-activation is positive, so no threshold above 0 exists.
        """
        pre = self.pre(x)
        keep = int((pre.topk(self.k, dim=-1).values > 0).sum())
        if keep == 0:
            raise ValueError("no positive pre-activation: no JumpReLU threshold above 0")
        pre = pre.relu().flatten().cpu()  # hundreds of millions of values
        return float(pre.kthvalue(pre.numel() - keep + 1).values)

    @torch.no_grad()
    def evaluate(self, x: torch.Tensor, y: torch.Tensor, threshold: float | None) -> dict:
        """Explained variance and L0 on ``x``, with top-k or with the JumpReLU ``threshold``.

        Args:
            x: Scaled held-out MLP input tensor.
            y: Scaled held-out MLP output target tensor.
            threshold: JumpReLU threshold to test, or None for top-k mode.
        """
        pre = self.pre(x)
        if threshold is None:
            top = pre.topk(self.k, dim=-1)
            acts = torch.zeros_like(pre).scatter(-1, top.indices, top.values.relu())
        else:
            acts = pre * (pre > threshold)
        recon = acts @ self.w_dec + self.b_dec + x @ self.w_skip.T
        variance = (y - y.mean(0)).pow(2).sum(-1).sum()
        latents = (acts > 0).float()
        return {
            "explained_variance": round(1 - float((y - recon).pow(2).sum() / variance), 4),
            "mean_l0": round(float(latents.sum(-1).mean()), 2),
            "fired_share": round(float(latents.amax(0).mean()), 4),
        }

    @torch.no_grad()
    def export(self, threshold: float) -> dict[str, torch.Tensor]:
        """Return the weights on the model's own scale.

        x is the raw MLP input, and the output is the raw MLP output. W_skip is
        ``[d_out, d_in]``, applied as ``x @ W_skip.T``.

        Args:
            threshold: JumpReLU firing threshold for exported latents.
        """
        s_in, s_out = float(self.scale_in), float(self.scale_out)
        n = self.b_enc.shape[0]
        return {
            "W_enc": (self.w_enc * s_in).contiguous(),
            "b_enc": self.b_enc.clone(),
            "threshold": torch.full((n,), threshold),
            "W_dec": (self.w_dec / s_out).contiguous(),
            "b_dec": self.b_dec / s_out,
            "W_skip": (self.w_skip * (s_in / s_out)).contiguous(),
        }
