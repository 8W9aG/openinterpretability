"""A top-k skip transcoder with an AuxK loss, exported as a JumpReLU.

``train_transcoders.py`` trains one per layer. The method and its sources are in that
script's docstring.
"""

from __future__ import annotations

import torch
from torch import nn

# The scales that ``TopKTranscoder.thresholds_for`` tries on the rate-matched thresholds.
THRESHOLD_SCALES = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0)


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
    def rate_thresholds(self, x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """Return one JumpReLU threshold per latent, so it fires as often as under top-k.

        On these T tokens, top-k fires latent j on c_j tokens. On each of them, j's
        pre-activation is positive and among the token's k largest. Its threshold is
        halfway between its c_j-th and (c_j + 1)-th largest pre-activation, and at least
        0. So the JumpReLU fires j on c_j of these tokens too. A latent that top-k never
        fires here gets its largest pre-activation on these tokens, and at least 0. So it
        stays alive, and fires only above every value that it took here.

        Args:
            x: Scaled held-out MLP input tensor.
            chunk: Number of latents to sort at a time, to bound the memory.
        """
        pre = self.pre(x)
        top = pre.topk(self.k, dim=-1)
        fired = torch.zeros_like(pre).scatter(-1, top.indices, (top.values > 0).to(pre.dtype))
        counts = fired.sum(0).long()
        del fired, top
        tokens, n = pre.shape
        thresholds = torch.empty(n, device=pre.device)
        for start in range(0, n, chunk):
            values = pre[:, start : start + chunk].sort(0, descending=True).values
            values = torch.cat([values, values[-1:].clamp(max=0)])  # a (T + 1)-th value
            c = counts[start : start + chunk]
            at = values.gather(0, (c - 1).clamp(min=0)[None])[0]
            below = values.gather(0, c.clamp(max=tokens)[None])[0]
            mid = ((at + below) / 2).clamp(min=0)
            thresholds[start : start + chunk] = torch.where(c > 0, mid, values[0].clamp(min=0))
        return thresholds

    @torch.no_grad()
    def thresholds_for(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Return the JumpReLU thresholds for these tokens, and the scale they were given.

        Each latent's threshold is its ``rate_thresholds`` value times one scale from
        ``THRESHOLD_SCALES``, the scale with the highest explained variance on ``x`` and
        ``y``. A scale above 1 can only lower the L0. Top-k caps each token at k latents,
        and a JumpReLU has no cap. So on a few tokens the JumpReLU can fire thousands of
        latents, and the higher scale stops most of them. In Pythia-70m (#13671), one
        threshold for all latents lost up to 2.35 explained variance against top-k. This
        rule lost at most 0.04, at an L0 near or below top-k's.

        Args:
            x: Scaled held-out MLP input tensor.
            y: Scaled held-out MLP output target tensor.
        """
        rate = self.rate_thresholds(x)
        ev = {s: self.evaluate(x, y, rate * s)["explained_variance"] for s in THRESHOLD_SCALES}
        scale = max(THRESHOLD_SCALES, key=lambda s: (ev[s], -s))
        return rate * scale, scale

    @torch.no_grad()
    def evaluate(self, x: torch.Tensor, y: torch.Tensor, threshold: torch.Tensor | None) -> dict:
        """Explained variance and L0 on ``x``, with top-k or with the JumpReLU ``threshold``.

        Args:
            x: Scaled held-out MLP input tensor.
            y: Scaled held-out MLP output target tensor.
            threshold: The JumpReLU thresholds ``[n]`` to test, or None for top-k.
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
    def export(self, threshold: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the weights on the model's own scale.

        x is the raw MLP input, and the output is the raw MLP output. W_skip is
        ``[d_out, d_in]``, applied as ``x @ W_skip.T``.

        Args:
            threshold: Each latent's JumpReLU threshold ``[n]``, on the scaled input.
        """
        s_in, s_out = float(self.scale_in), float(self.scale_out)
        return {
            "W_enc": (self.w_enc * s_in).contiguous(),
            "b_enc": self.b_enc.clone(),
            "threshold": threshold.float().contiguous(),
            "W_dec": (self.w_dec / s_out).contiguous(),
            "b_dec": self.b_dec / s_out,
            "W_skip": (self.w_skip * (s_in / s_out)).contiguous(),
        }
