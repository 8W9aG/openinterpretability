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
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch

POLES = (("positive", 1.0), ("negative", -1.0))
BINS = 30  # bins of a pole's histogram, from 0 to its maximum
ACTIVE = 0.25  # a token is active above this share of the pole's maximum
CHUNK = 256  # neurons read through the unembedding at once, to bound the memory
BATCH_WINDOWS = 8  # windows per forward pass (all equal length, no padding)
TOKEN_SUM_BUDGET_BYTES = 512 * 1024 * 1024  # 512 MB cap on live float64 by-token sums (#8007)


@dataclass
class LayerSums:
    """Running sums of one layer's activations, for the pass after the maxima are known."""

    width: int
    n_tokens: int = 0
    n_positions: int = 0
    hist: dict[str, torch.Tensor] = field(default_factory=dict)  # pole -> [width, BINS]
    count: int = 0
    total: torch.Tensor | None = None  # sum of a
    square: torch.Tensor | None = None  # sum of a²
    token_sums: torch.Tensor | None = None  # [n_tokens, width], float64 (#8007)
    token_counts: torch.Tensor | None = None  # [n_tokens], float64
    singleton_sum: torch.Tensor | None = None  # sum of a over count==1 tokens
    singleton_sq: torch.Tensor | None = None  # sum of a² over count==1 tokens
    singleton_count: int = 0
    pos_sums: torch.Tensor | None = None  # [n_positions, width], float64
    pos_counts: torch.Tensor | None = None  # [n_positions], float64
    freq: torch.Tensor | None = None  # sum of a · log f
    freq_square: float = 0.0  # sum of (log f)²
    freq_total: float = 0.0  # sum of log f

    def __post_init__(self) -> None:
        """Pre-allocate dense float64 group sums and singleton accumulators."""
        self.token_sums = torch.zeros(self.n_tokens, self.width, dtype=torch.float64)
        self.token_counts = torch.zeros(self.n_tokens, dtype=torch.float64)
        self.singleton_sum = torch.zeros(self.width, dtype=torch.float64)
        self.singleton_sq = torch.zeros(self.width, dtype=torch.float64)
        self.pos_sums = torch.zeros(self.n_positions, self.width, dtype=torch.float64)
        self.pos_counts = torch.zeros(self.n_positions, dtype=torch.float64)

    def add(
        self,
        act: torch.Tensor,
        token_ids: Sequence[int] | torch.Tensor,
        log_freq: Sequence[float] | torch.Tensor,
        maxima: dict[str, torch.Tensor],
        pos_ids: torch.Tensor | None = None,
    ) -> None:
        """Add one or more windows' activations, ``[tokens, width]``, after each first token.

        Args:
            act: Activations on the CPU, first token of each window left out.
            token_ids: Dense repeated-token indices in ``0..n_tokens-1``, or ``-1`` for singletons.
            log_freq: Each row's log token frequency in the slice.
            maxima: ``{pole: [width]}``, each pole's maximum from the first pass.
            pos_ids: Optional position indices in ``0..n_positions-1``; defaults to ``0..len-1``.
        """
        act64 = act.double()
        # Log frequencies and group indices are exact in float64/int64.
        f = torch.as_tensor(log_freq, dtype=torch.float64)
        tok_idx = torch.as_tensor(token_ids, dtype=torch.long)
        pos_idx = torch.arange(act64.shape[0]) if pos_ids is None else pos_ids
        for pole, sign in POLES:
            top = maxima[pole].clamp(min=1e-12)
            scaled = (sign * act64 / top).clamp(0, 1 - 1e-9)  # the pole's share of its maximum
            bins = (scaled * BINS).long()
            hist = self.hist.setdefault(pole, torch.zeros(self.width, BINS, dtype=torch.float64))
            hist.scatter_add_(1, bins.T, torch.ones_like(bins.T, dtype=torch.float64))
        self.count += act64.shape[0]
        self.total = act64.sum(0) + (self.total if self.total is not None else 0)
        self.square = (act64**2).sum(0) + (self.square if self.square is not None else 0)
        self.freq = (act64 * f[:, None]).sum(0) + (self.freq if self.freq is not None else 0)
        self.freq_total += float(f.sum())
        self.freq_square += float((f**2).sum())
        ones = torch.ones(act64.shape[0], dtype=torch.float64)
        rep = tok_idx >= 0
        if rep.any():
            self.token_sums.index_add_(0, tok_idx[rep], act64[rep])
            self.token_counts.index_add_(0, tok_idx[rep], ones[rep])
        if not rep.all():
            single = act64[~rep]
            self.singleton_sum += single.sum(0)
            self.singleton_sq += (single**2).sum(0)
            self.singleton_count += single.shape[0]
        self.pos_sums.index_add_(0, pos_idx, act64)
        self.pos_counts.index_add_(0, pos_idx, ones)


def explained(
    sums: torch.Tensor,
    counts: torch.Tensor,
    total: torch.Tensor,
    square: torch.Tensor,
    count: int,
    singletons: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """The share of each neuron's variance that the groups' means explain: R².

    Args:
        sums: Dense ``[n_groups, width]`` group activation sums.
        counts: Dense ``[n_groups]`` token counts per group.
        total: Each neuron's sum of activations.
        square: Each neuron's sum of squared activations.
        count: Total tokens.
        singletons: Optional ``(sum_a, sum_a2, n)`` folded from count-1 groups.

    Returns:
        R² for each neuron, 0 where the variance is 0.

    Examples:
        >>> s = torch.tensor([[2.0], [6.0]], dtype=torch.float64)  # values 1,1 and 3,3
        >>> explained(s, torch.tensor([2.0, 2.0]), torch.tensor([8.0]), torch.tensor([20.0]), 4)
        tensor([1.], dtype=torch.float64)
    """
    mean = total / count
    variance = square - count * mean**2
    active = counts > 0
    c = counts[active].double().unsqueeze(1)
    between = (c * (sums[active].double() / c - mean) ** 2).sum(0)
    if singletons is not None:
        s_sum, s_sq, s_n = singletons
        between = between + s_sq - 2.0 * mean * s_sum + s_n * mean**2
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
    singles = (sums.singleton_sum, sums.singleton_sq, sums.singleton_count)
    token_r2 = explained(
        sums.token_sums, sums.token_counts, sums.total, sums.square, sums.count, singles
    )
    position_r2 = explained(sums.pos_sums, sums.pos_counts, sums.total, sums.square, sums.count)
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
def weight_stats(
    runner: Any, layer: int, unembed: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Each neuron's output-weight norm, and the kurtosis of its logit-lens reading.

    Args:
        runner: The model's :class:`~openinterpretability.harness.hooks.NeuronHookRunner`.
        layer: The layer.
        unembed: Optional pre-cast float32 unembedding ``[vocab, d_model]`` to avoid recasting.

    Returns:
        ``{"output_norm": [width], "logit_kurtosis": [width]}``.
    """
    from openinterpretability.harness.memory import loaded

    proj = runner.down_proj(layer)
    with loaded(proj):  # streamed: the weights are real only inside this block
        w = proj.weight.detach().float()
        w_out = w.T if hasattr(proj, "in_features") else w  # [width, d_model]
        w_out = w_out.clone()
    gain = runner.mlp_write_gain(layer)
    writes = w_out if gain is None else w_out * gain
    if unembed is None:
        unembed = runner.model.get_output_embeddings().weight.detach().float()  # [vocab, d_model]
    out = []
    for start in range(0, w_out.shape[0], CHUNK):  # the vocabulary is wide, so read in chunks
        out.append(kurtosis(writes[start : start + CHUNK] @ unembed.T))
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
    from openinterpretability.explain.explain_helpers import first_tokens

    ids = first_tokens(runner.tokenizer, texts, tokens)
    return [ids[i : i + width] for i in range(0, len(ids) - width + 1, width)]


def block_size(n_layers: int, width: int, n_tokens: int, layers: int | None = None) -> int:
    """Layers to accumulate in one second-pass block so running sums stay bounded (#8007).

    Args:
        n_layers: Total transformer layers in the model.
        width: MLP neuron width per layer.
        n_tokens: Repeated token count across the sweep windows.
        layers: Explicit caller block size override, or ``None`` for automatic sizing.

    Returns:
        Layer count per block, in ``1..n_layers``.

    Examples:
        >>> block_size(24, 4864, 2214)
        6
        >>> block_size(6, 2048, 2214)
        6
        >>> block_size(24, 4864, 2214, layers=4)
        4
    """
    if layers is not None:
        return max(1, min(layers, n_layers))
    per_layer = max(1, n_tokens * width * 8)  # float64 [n_tokens, width]
    return max(1, min(n_layers, TOKEN_SUM_BUDGET_BYTES // per_layer))


def _capture_layers(runner: Any, encoded, layer_ids: Sequence[int]) -> dict[int, torch.Tensor]:
    """Run one forward pass capturing MLP activations only for ``layer_ids``.

    Args:
        runner: Active model hook runner.
        encoded: Encoded batch tensor dict from ``runner.encode``.
        layer_ids: Layer indices to hook during the pass.

    Returns:
        Mapping ``{layer: activation_tensor}`` for each layer in ``layer_ids``.
    """
    neurons: dict[int, torch.Tensor] = {}
    hooks = {la: partial(neurons.__setitem__, la) for la in layer_ids}
    with runner.hooks(hooks, None, None):
        runner.forward(encoded)
    return neurons


def _update_maxima(
    act: torch.Tensor, layer: int, maxima: dict[int, dict[str, torch.Tensor]]
) -> None:
    """Update pass-1 pole maxima for ``layer`` without retaining ``act``.

    Args:
        act: Captured layer activation tensor.
        layer: Layer index.
        maxima: Running pole maxima per layer on CPU float64.
    """
    a = act[:, 1:].reshape(-1, act.shape[-1])
    best = maxima.setdefault(
        layer, {p: torch.zeros(a.shape[1], dtype=torch.float64) for p, _ in POLES}
    )
    for pole, sign in POLES:
        # Reduce on device before moving the 1D vector to CPU float64 (#8007).
        best[pole] = torch.maximum(best[pole], (sign * a).max(0).values.cpu().double())


def _pass_maxima(runner: Any, cut: list[list[int]]) -> dict[int, dict[str, torch.Tensor]]:
    """Pass 1: stream each pole's maximum activation across all layers and windows.

    Args:
        runner: Active model hook runner.
        cut: Equal-length token windows.

    Returns:
        Mapping ``{layer: {"positive": [width], "negative": [width]}}`` in float64 on CPU.
    """
    maxima: dict[int, dict[str, torch.Tensor]] = {}
    hooks = {la: partial(_update_maxima, layer=la, maxima=maxima) for la in range(runner.n_layers)}
    for start in range(0, len(cut), BATCH_WINDOWS):
        with runner.hooks(hooks, None, None):
            runner.forward(runner.encode(torch.tensor(cut[start : start + BATCH_WINDOWS])))
    return maxima


def _token_index(cut: list[list[int]]) -> tuple[dict[int, int], int, dict[int, float]]:
    """Map repeated non-first tokens to dense indices, singletons to ``-1``, and log frequencies.

    Args:
        cut: Equal-length token windows.

    Returns:
        Tuple ``(index_map, n_repeated, log_freq_map)`` keyed by raw token id.
    """
    counts = Counter(token for window in cut for token in window[1:])
    total = sum(counts.values())
    repeated = {token: i for i, token in enumerate(t for t, c in counts.items() if c >= 2)}
    index_map = {token: repeated.get(token, -1) for token in counts}
    log_freq = {token: math.log(c / total) for token, c in counts.items()}
    return index_map, len(repeated), log_freq


@torch.no_grad()
def sweep(
    runner: Any,
    texts: list[str],
    tokens: int,
    width: int = 128,
    layers: int | None = None,
) -> list[dict]:
    """Every pole's statistics, from two passes over the first ``tokens`` tokens of ``texts``.

    The first pass streams each pole's maximum. The second runs one block of layers at a time,
    accumulating dense float64 sums for repeated tokens and folding singletons (#8007).

    Args:
        runner: The model's runner.
        texts: The corpus.
        tokens: The tokens to read.
        width: The window's length.
        layers: Layers per second-pass block, or ``None`` for automatic memory-bounded sizing.

    Returns:
        One row per pole, by layer, neuron and pole.
    """
    cut = windows(runner, texts, tokens, width)
    if not cut:
        return []
    index_map, n_repeated, log_freq_map = _token_index(cut)
    maxima = _pass_maxima(runner, cut)
    layer_ids = sorted(maxima)
    neuron_width = maxima[layer_ids[0]]["positive"].shape[0]
    step = block_size(len(layer_ids), neuron_width, n_repeated, layers)
    pos_len = width - 1
    unembed = runner.model.get_output_embeddings().weight.detach().float()
    rows: list[dict] = []
    # Run pass 2 one block of layers at a time and release each block's sums immediately.
    for b_start in range(0, len(layer_ids), step):
        block = layer_ids[b_start : b_start + step]
        sums = {la: LayerSums(neuron_width, n_repeated, pos_len) for la in block}
        for w_start in range(0, len(cut), BATCH_WINDOWS):
            batch = cut[w_start : w_start + BATCH_WINDOWS]
            acts = _capture_layers(runner, runner.encode(torch.tensor(batch)), block)
            tok_idx = torch.tensor([index_map[t] for w in batch for t in w[1:]], dtype=torch.long)
            logf = torch.tensor(
                [log_freq_map[t] for w in batch for t in w[1:]], dtype=torch.float64
            )
            pos_idx = torch.arange(pos_len, dtype=torch.long).repeat(len(batch))
            for la in block:
                a = acts[la][:, 1:].reshape(-1, neuron_width).cpu()
                sums[la].add(a, tok_idx, logf, maxima[la], pos_idx)
        for la in block:
            rows.extend(pole_rows(la, sums[la], maxima[la], weight_stats(runner, la, unembed)))
        del sums
    return rows
