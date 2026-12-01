"""``open-interpretability sweep``: cheap statistics for every MLP neuron pole of a model (#3961).

An experiment scans the corpus for one pole. A sweep reads a short slice of the corpus once,
with every neuron hooked, and records a few statistics for every pole at once. They are the
inputs that a predictor of the verdict can use before any agent runs (#3960):

- **Activation.** The pole's maximum, and the share of tokens above a quarter of it. Also
  the mean, spread and upper share of its histogram.
- **Confounds.** The share of the activation's variance that the token's identity explains,
  and the share that the position in the window explains. Each is an R². Also the
  correlation with the token's log frequency in the slice.
- **Weights.** The norm of the neuron's output weights. Also the kurtosis of those weights,
  read through the unembedding (the logit lens).

A pole is one sign of a neuron's activation, so the negative pole reads ``-a``. The R²
values and the weight statistics are the same for both poles of a neuron. The first token
of each window is left out, as ``explain`` leaves it out.

A sweep is a prediction's input, never a verdict. Its rows don't enter the registry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

POLES = (("positive", 1.0), ("negative", -1.0))
BINS = 30  # bins of a pole's histogram, from 0 to its maximum
ACTIVE = 0.25  # a token is active above this share of the pole's maximum
CHUNK = 256  # neurons read through the unembedding at once, to bound the memory


@dataclass
class LayerSums:
    """Running sums of one layer's activations, for the pass after the maxima are known."""

    width: int
    hist: dict[str, torch.Tensor] = field(default_factory=dict)  # pole -> [width, BINS]
    count: int = 0
    total: torch.Tensor | None = None  # sum of a
    square: torch.Tensor | None = None  # sum of a²
    by_token: dict[int, torch.Tensor] = field(default_factory=dict)  # token -> [sum, n]
    by_position: dict[int, torch.Tensor] = field(default_factory=dict)
    freq: torch.Tensor | None = None  # sum of a · log f
    freq_square: float = 0.0  # sum of (log f)²
    freq_total: float = 0.0  # sum of log f

    def add(self, act: torch.Tensor, ids: list[int], log_freq: list[float], maxima) -> None:
        """Add one window's activations, ``[tokens, width]``, after its first token.

        Args:
            act: The window's activations, its first token left out.
            ids: The window's token ids, its first token left out.
            log_freq: Each token's log frequency in the slice.
            maxima: ``{pole: [width]}``, each pole's maximum from the first pass.
        """
        act = act.double()
        # The log frequencies are float32-exact enough that the sums agree to 1e-6.
        f = torch.tensor(log_freq, dtype=torch.float64)  # pragma: no mutate, equivalent: see above
        for pole, sign in POLES:
            top = maxima[pole].clamp(min=1e-12)
            scaled = (sign * act / top).clamp(0, 1 - 1e-9)  # the pole's share of its maximum
            bins = (scaled * BINS).long()
            hist = self.hist.setdefault(pole, torch.zeros(self.width, BINS, dtype=torch.float64))
            hist.scatter_add_(1, bins.T, torch.ones_like(bins.T, dtype=torch.float64))
        self.count += act.shape[0]
        self.total = act.sum(0) + (self.total if self.total is not None else 0)
        self.square = (act**2).sum(0) + (self.square if self.square is not None else 0)
        self.freq = (act * f[:, None]).sum(0) + (self.freq if self.freq is not None else 0)
        self.freq_total += float(f.sum())
        self.freq_square += float((f**2).sum())
        for k, token in enumerate(ids):
            _accumulate(self.by_token, token, act[k])
            _accumulate(self.by_position, k, act[k])


def _accumulate(store: dict[int, torch.Tensor], key: int, row: torch.Tensor) -> None:
    """Add ``row`` to the running sum at ``key``, and count it.

    Args:
        store: ``{key: [sum of rows..., count]}``.
        key: The token or the position.
        row: One token's activations, ``[width]``.
    """
    found = store.get(key)
    if found is None:
        # torch.cat promotes a float32 count to the row's dtype, so the dtype changes nothing.
        one = torch.ones(1, dtype=row.dtype)  # pragma: no mutate, equivalent: see above
        store[key] = torch.cat([row, one])
    else:
        found[:-1] += row
        found[-1] += 1


def explained(
    groups: dict[int, torch.Tensor], total: torch.Tensor, square: torch.Tensor, count: int
) -> torch.Tensor:
    """The share of each neuron's variance that the groups' means explain: R².

    Args:
        groups: ``{key: [sum of activations..., count]}``, one entry per group.
        total: Each neuron's sum of activations.
        square: Each neuron's sum of squared activations.
        count: The tokens.

    Returns:
        R² for each neuron, 0 where the variance is 0.

    Examples:
        >>> g = {0: torch.tensor([2.0, 2.0]), 1: torch.tensor([6.0, 2.0])}  # values 1,1 and 3,3
        >>> explained(g, torch.tensor([8.0]), torch.tensor([20.0]), 4)
        tensor([1.])
    """
    mean = total / count
    variance = square - count * mean**2
    between = sum(
        g[-1] * (g[:-1] / g[-1] - mean) ** 2 for g in groups.values()
    )  # the groups' weighted spread
    # A variance of exactly 1e-12 doesn't occur, so > and >= agree.
    varies = variance > 1e-12  # pragma: no mutate, equivalent: see above
    return torch.where(varies, between / variance.clamp(min=1e-12), 0.0)


def pole_rows(layer: int, sums: LayerSums, maxima, weights: dict[str, torch.Tensor]) -> list[dict]:
    """One row for each pole of the layer, from its sums.

    Args:
        layer: The layer.
        sums: The layer's running sums.
        maxima: ``{pole: [width]}``, each pole's maximum.
        weights: ``{"output_norm": [width], "logit_kurtosis": [width]}``.

    Returns:
        The rows, positive pole then negative, by neuron.
    """
    token_r2 = explained(sums.by_token, sums.total, sums.square, sums.count)
    position_r2 = explained(sums.by_position, sums.total, sums.square, sums.count)
    # The R² values and the weights belong to the neuron, so both poles share them. The sign
    # flips only the frequency correlation and the pole's own histogram.
    freq_corr = _correlation(sums)
    # The bins' indices are exact in float32 too, so the dtype changes no result.
    index = torch.arange(BINS, dtype=torch.float64)  # pragma: no mutate, equivalent: see above
    centres = (index + 0.5) / BINS
    rows = []
    for neuron in range(sums.width):
        for pole, sign in POLES:
            hist = sums.hist[pole][neuron]
            rows.append(
                {
                    "layer": layer,
                    "neuron": neuron,
                    "pole": pole,
                    "max_activation": float(maxima[pole][neuron]),
                    **_shape(hist, centres),
                    "token_r2": float(token_r2[neuron]),
                    "position_r2": float(position_r2[neuron]),
                    "frequency_correlation": float(sign * freq_corr[neuron]),
                    "output_norm": float(weights["output_norm"][neuron]),
                    "logit_kurtosis": float(weights["logit_kurtosis"][neuron]),
                }
            )
    return rows


def _shape(hist: torch.Tensor, centres: torch.Tensor) -> dict[str, float]:
    """The active share, and the mean, spread and upper share of one pole's histogram.

    Args:
        hist: The pole's counts in :data:`BINS` bins of its share of its maximum.
        centres: Each bin's centre.

    Returns:
        ``active_share``, ``hist_mean``, ``hist_std`` and ``hist_top_half``.
    """
    # An empty histogram only divides zeros, so the fallback's value changes nothing.
    n = float(hist.sum()) or 1.0  # pragma: no mutate, equivalent: see above
    above = int(ACTIVE * BINS)  # bins from a quarter of the maximum upward
    lit = hist[1:]  # the bin at 0 holds the tokens where the pole is silent
    lit_n = float(lit.sum())
    mean = float((lit * centres[1:]).sum() / lit_n) if lit_n else 0.0
    spread = float(((lit * (centres[1:] - mean) ** 2).sum() / lit_n) ** 0.5) if lit_n else 0.0
    return {
        "active_share": float(hist[above:].sum()) / n,
        "hist_mean": mean,
        "hist_std": spread,
        "hist_top_half": float(hist[BINS // 2 :].sum()) / n,
    }


def _correlation(sums: LayerSums) -> torch.Tensor:
    """Each neuron's Pearson correlation with the token's log frequency in the slice.

    Args:
        sums: The layer's running sums.

    Returns:
        The correlation for each neuron, 0 where either variance is 0.
    """
    n = sums.count
    cov = sums.freq - sums.total * sums.freq_total / n
    var_a = sums.square - sums.total**2 / n
    var_f = sums.freq_square - sums.freq_total**2 / n
    scale = (var_a.clamp(min=0) * max(var_f, 0.0)).sqrt()
    # A scale of exactly 1e-12 doesn't occur, so > and >= agree.
    spread = scale > 1e-12  # pragma: no mutate, equivalent: see above
    return torch.where(spread, cov / scale.clamp(min=1e-12), 0.0)


def kurtosis(rows: torch.Tensor) -> torch.Tensor:
    """The excess kurtosis of each row.

    Args:
        rows: ``[n, d]``.

    Returns:
        ``[n]``.

    Examples:
        >>> round(float(kurtosis(torch.tensor([[1.0, -1.0, 1.0, -1.0]]))[0]), 3)
        -2.0
    """
    centred = rows - rows.mean(1, keepdim=True)
    var = (centred**2).mean(1)
    return (centred**4).mean(1) / var.clamp(min=1e-12) ** 2 - 3.0


@torch.no_grad()
def weight_stats(runner: Any, layer: int) -> dict[str, torch.Tensor]:
    """Each neuron's output-weight norm, and the kurtosis of its logit-lens reading.

    Args:
        runner: The model's :class:`~openinterpretability.harness.hooks.NeuronHookRunner`.
        layer: The layer.

    Returns:
        ``{"output_norm": [width], "logit_kurtosis": [width]}``.
    """
    from openinterpretability.harness.memory import loaded

    proj = runner.down_proj(layer)
    with loaded(proj):  # streamed: the weights are real only inside this block
        w = proj.weight.detach().float()
        w_out = w.T if hasattr(proj, "in_features") else w  # [width, d_model]
        w_out = w_out.clone()
    unembed = runner.model.get_output_embeddings().weight.detach().float()  # [vocab, d_model]
    out = []
    for start in range(0, w_out.shape[0], CHUNK):  # the vocabulary is wide, so read in chunks
        out.append(kurtosis(w_out[start : start + CHUNK] @ unembed.T))
    return {"output_norm": w_out.norm(dim=1), "logit_kurtosis": torch.cat(out)}


def windows(runner: Any, texts: list[str], tokens: int, width: int) -> list[list[int]]:
    """The slice's token ids, cut into windows of ``width`` tokens.

    Args:
        runner: The model's runner, for its tokenizer.
        texts: The corpus.
        tokens: The tokens to read.
        width: The window's length.

    Returns:
        The windows. A last window shorter than ``width`` is left out.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> runner = N(tokenizer=N(encode=lambda t: list(range(len(t)))))
        >>> [len(w) for w in windows(runner, ["x" * 15, "y" * 16], 100, 8)]
        [8, 8, 8]
        >>> [len(w) for w in windows(runner, ["x" * 15], 100, 8)]
        [8]
    """
    ids = [i for t in texts for i in runner.tokenizer.encode(t)][:tokens]
    return [ids[i : i + width] for i in range(0, len(ids) - width + 1, width)]


@torch.no_grad()
def sweep(runner: Any, texts: list[str], tokens: int, width: int = 128) -> list[dict]:
    """Every pole's statistics, from two passes over the first ``tokens`` tokens of ``texts``.

    The first pass finds each pole's maximum. The second fills its histogram against that
    maximum, and the sums for the R² values and the frequency correlation.

    Args:
        runner: The model's runner.
        texts: The corpus.
        tokens: The tokens to read.
        width: The window's length.

    Returns:
        One row per pole, by layer, neuron and pole.
    """
    from openinterpretability.explain import _captured

    cut = windows(runner, texts, tokens, width)
    counts: dict[int, int] = {}
    for window in cut:
        for token in window[1:]:
            counts[token] = counts.get(token, 0) + 1
    total = sum(counts.values()) or 1
    maxima: dict[int, dict[str, torch.Tensor]] = {}
    for window in cut:  # pass 1: each pole's maximum
        acts = _captured(runner, runner.encode(torch.tensor([window])), False)[1]
        for la, act in acts.items():
            a = act[0, 1:].double().cpu()
            best = maxima.setdefault(
                la, {p: torch.zeros(a.shape[1], dtype=a.dtype) for p, _ in POLES}
            )
            for pole, sign in POLES:
                best[pole] = torch.maximum(best[pole], (sign * a).max(0).values)
    sums: dict[int, LayerSums] = {}
    for window in cut:  # pass 2: the histograms and the sums
        acts = _captured(runner, runner.encode(torch.tensor([window])), False)[1]
        logf = [math.log(counts[t] / total) for t in window[1:]]
        for la, act in acts.items():
            a = act[0, 1:].double().cpu()
            sums.setdefault(la, LayerSums(a.shape[1])).add(a, window[1:], logf, maxima[la])
    return [
        row
        for la in sorted(sums)
        for row in pole_rows(la, sums[la], maxima[la], weight_stats(runner, la))
    ]
