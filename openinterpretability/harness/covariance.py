"""Covariance between neurons: correlated partners and joint ablation.

A single neuron rarely acts alone. Say that neuron A's pole co-varies with neuron B.
Then a probe that "fails" on A may be handled by B. Also, ablating A alone can show no
effect, because B compensates. So we record A's partner neuron *poles* during the scan,
and the reviewer ablates A together with them.

Pole strengths are sparse and heavy-tailed, so global Pearson mostly measures agreement on
zeros. :class:`PartnerSearch` ranks partners by the 95% lower bound of co-activation lift
instead, focusing on the active regime without rewarding chance coincidences. It also
reports Spearman per partner pole and keeps Pearson on signed activations for reference.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from openinterpretability.core.schemas import CorrelatedNeuron, JointAblation, Pole
from openinterpretability.core.stats import spearman_columns
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner, isolate_pole
from openinterpretability.harness.joint_contrast import _KL_BLOCK, Contrast


class CovarianceAccumulator:
    """Streaming Pearson correlation between one target series and every layer neuron.

    Args:
        width: Number of neurons in the tracked MLP layer.
    """

    def __init__(self, width: int) -> None:
        self.n = 0
        self.sx = 0.0
        self.sxx = 0.0
        self.sy = torch.zeros(width, dtype=torch.float64)
        self.syy = torch.zeros(width, dtype=torch.float64)
        self.sxy = torch.zeros(width, dtype=torch.float64)

    def update(self, target: torch.Tensor, layer_acts: torch.Tensor) -> None:
        """``target`` is [n] pole strengths; ``layer_acts`` is [n, width] raw activations.

        Args:
            target: Pole strengths of shape ``[n]`` for the target neuron.
            layer_acts: Raw layer activations of shape ``[n, width]``.

        Examples:
            >>> acc = CovarianceAccumulator(width=2)
            >>> acc.update(torch.tensor([1.0, 2.0]), torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
            >>> acc.n
            2
        """
        x, y = target.double(), layer_acts.double()
        self.n += x.numel()
        self.sx += float(x.sum())
        self.sxx += float((x * x).sum())
        self.sy += y.sum(0)
        self.syy += (y * y).sum(0)
        self.sxy += (x[:, None] * y).sum(0)

    def correlations(self) -> torch.Tensor:
        """Pearson's r between the target and each column; 0 where either has no variance.

        Returns:
            Float64 tensor ``[width]`` of Pearson correlations clamped to ``[-1, 1]``.

        Examples:
            >>> acc = CovarianceAccumulator(width=2)
            >>> t = torch.tensor([0.0, 1.0, 2.0])
            >>> acc.update(t, torch.tensor([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]]))
            >>> acc.correlations().round(decimals=2).tolist()
            [1.0, 0.0]
        """
        n = max(self.n, 1)
        cov = self.sxy / n - (self.sx / n) * (self.sy / n)
        var_x = self.sxx / n - (self.sx / n) ** 2
        var_y = self.syy / n - (self.sy / n) ** 2
        denom = torch.sqrt(torch.clamp(var_y * var_x, min=0.0))
        return torch.where(denom > 1e-12, cov / denom, torch.zeros_like(cov)).clamp(-1, 1)


class PartnerSearch:
    """Stream a scan and find the neuron poles that co-activate with the target pole.

    Keeps, with fixed-seed randomness so results are reproducible: a uniform reservoir sample
    of tokens (for partner base rates, 99th-percentile thresholds and Spearman) and the
    ``top_k`` tokens where the target is strongest (for the target's active regime).

    Args:
        width: Number of neurons in the tracked MLP layer.
        reservoir: Maximum number of tokens kept in the uniform reservoir sample.
        top_k: Number of strongest target-pole tokens kept for co-activation lift.
        seed: Seed for reproducible reservoir sampling.
    """

    def __init__(self, width: int, *, reservoir: int = 8192, top_k: int = 2048, seed: int = 0):
        self.pearson = CovarianceAccumulator(width)
        self.reservoir, self.top_k = reservoir, top_k
        self.generator = torch.Generator().manual_seed(seed)
        self.seen = 0
        self.res_target = torch.empty(0)
        self.res_rows = torch.empty(0, width, dtype=torch.float16)
        self.res_ids = torch.empty(0, dtype=torch.long)  # token ids, for partners' top tokens
        self.top_target = torch.empty(0)
        self.top_rows = torch.empty(0, width, dtype=torch.float16)

    def update(self, target: torch.Tensor, layer_acts: torch.Tensor, ids=None) -> None:
        """Add a batch to the Pearson sums, the reservoir and the top-k tokens.

        ``ids`` are the tokens' ids for each partner's top tokens (#3240).

        Args:
            target: Pole strengths of shape ``[n]`` for the target neuron.
            layer_acts: Raw layer activations of shape ``[n, width]``.
            ids: Optional token IDs aligned with ``target``, for partner top tokens.

        Examples:
            >>> s = PartnerSearch(width=2, reservoir=8, top_k=4, seed=0)
            >>> s.update(torch.tensor([0.0, 1.0]), torch.tensor([[0.0, 0.0], [1.0, 2.0]]))
            >>> s.seen
            2
        """
        target, rows = target.float(), layer_acts.half()
        ids = (
            torch.full((target.numel(),), -1, dtype=torch.long)  # pragma: no mutate, equivalent
            if ids is None
            else ids.long()
        )
        self.pearson.update(target, layer_acts)

        # Reservoir sampling (Algorithm R), vectorised per batch.
        fill = max(0, min(self.reservoir - self.res_target.numel(), target.numel()))
        self.res_target = torch.cat([self.res_target, target[:fill]])
        self.res_rows = torch.cat([self.res_rows, rows[:fill]])
        self.res_ids = torch.cat([self.res_ids, ids[:fill]])
        rest = torch.arange(fill, target.numel())
        if rest.numel():
            index = self.seen + rest + 1
            slots = (torch.rand(rest.numel(), generator=self.generator) * index).long()
            keep_mask = slots < self.reservoir
            for i, slot in zip(rest[keep_mask].tolist(), slots[keep_mask].tolist(), strict=True):
                self.res_target[slot] = target[i]
                self.res_rows[slot] = rows[i]
                self.res_ids[slot] = ids[i]
        self.seen += target.numel()

        merged = torch.cat([self.top_target, target])
        keep = merged.topk(min(self.top_k, merged.numel())).indices
        self.top_target = merged[keep]
        self.top_rows = torch.cat([self.top_rows, rows])[keep]

    @staticmethod
    def _poles(rows: torch.Tensor) -> torch.Tensor:
        """[n, w] signed activations -> [n, 2w] pole strengths (positive, then negative).

        Args:
            rows: Signed layer activations of shape ``[n, width]``.
        """
        rows = rows.float()
        return torch.cat([rows.clamp(min=0), (-rows).clamp(min=0)], dim=1)

    def partners(
        self, exclude: int, active_threshold: float, *, k: int = 10, quantile: float = 0.99,
        decode: Callable[[list[int]], str] | None = None,
    ) -> list[CorrelatedNeuron]:  # fmt: skip
        """The ``k`` poles with the highest lower-bound co-activation lift, besides ``exclude``.

        With ``decode`` (the tokenizer's), each partner gets its top tokens (:func:`_top_tokens`).

        Args:
            exclude: Target neuron index excluded from partner candidates.
            active_threshold: Minimum target strength defining the target's active regime.
            k: Maximum number of partner poles to return.
            quantile: Reservoir quantile used as each partner's active threshold.
            decode: Optional tokenizer decode callable for listing partner top tokens.

        Returns:
            Up to ``k`` partner poles ranked by lift lower bound, or ``[]`` for < 3 tokens.

        Examples:
            >>> s = PartnerSearch(width=2, reservoir=8, top_k=4, seed=0)
            >>> x = torch.tensor([0.0, 0.0, 2.0, 3.0])
            >>> y = torch.tensor([[0.0, 0.0], [0.0, 0.0], [2.0, 3.0], [3.0, 4.0]])
            >>> s.update(x, y)
            >>> [(p.neuron_idx, p.pole) for p in s.partners(0, 1.0, k=1, quantile=0.5)]
            [(1, 'positive')]
        """
        if self.res_target.numel() < 3:
            return []
        width = self.res_rows.shape[1]
        sample = self._poles(self.res_rows)
        thresholds = _column_quantile(sample, quantile)
        base = ((sample > thresholds).sum(0).double() + 1) / (sample.shape[0] + 2)

        active = self._poles(self.top_rows[self.top_target >= active_threshold])
        coactive = (active > thresholds).sum(0)
        n_active = active.shape[0]
        if n_active:
            lift = ((coactive.double() + 1) / (n_active + 2)) / base
            lower = wilson_lower(coactive.double(), n_active) / base
        else:  # the target never fired: no co-activation evidence, rank by Spearman alone
            lift = torch.ones(2 * width, dtype=torch.float64)
            lower = torch.zeros(2 * width, dtype=torch.float64)
        rho = spearman_columns(self.res_target, sample)
        pearson = self.pearson.correlations()

        candidates = [c for c in range(2 * width) if c % width != exclude]  # not itself
        order = sorted(candidates, key=lambda c: (-float(lower[c]), -abs(float(rho[c])), c))[:k]
        return [
            CorrelatedNeuron(
                neuron_idx=c % width,
                pole="positive" if c < width else "negative",
                coactivation_lift=round(float(lift[c]), 4),
                coactivation_lift_lower=round(float(lower[c]), 4),
                coactive_tokens=int(coactive[c]),
                spearman=round(float(rho[c]), 6),
                pearson=round(float(pearson[c % width]), 6),
                top_tokens=_top_tokens(sample[:, c], thresholds[c], self.res_ids, decode),
            )
            for c in order
        ]


TOP_TOKENS = 5  # a partner's top tokens shown to the proposer (#3240)


def _top_tokens(strength, threshold, ids, decode, n: int = TOP_TOKENS) -> list[str]:
    """A partner's ``n`` strongest distinct tokens in the reservoir, above ``threshold``.

    Args:
        strength: Partner pole strengths across reservoir tokens.
        threshold: Minimum strength required for a token to qualify.
        ids: Token IDs aligned with ``strength``.
        decode: Tokenizer decode callable, or ``None`` to return an empty list.
        n: Maximum number of distinct top tokens to return.
    """
    if decode is None or not len(ids) or bool((ids < 0).all()):
        return []
    out: list[str] = []
    seen: set[int] = set()
    for i in torch.argsort(strength, descending=True).tolist():
        token = int(ids[i])
        if float(strength[i]) <= float(threshold):
            break
        if token < 0 or token in seen:
            continue
        seen.add(token)
        out.append(decode([token]))
        if len(out) == n:
            break
    return out


def wilson_lower(successes: torch.Tensor, n: int, z: float = 1.96) -> torch.Tensor:
    """Lower bound of the Wilson score interval for a binomial proportion.

    Args:
        successes: Count of co-active events per partner pole.
        n: Total number of active target tokens.
        z: Normal quantile for the confidence bound (1.96 for 95%).

    Returns:
        Non-negative tensor of lower confidence bounds matching ``successes``.

    Examples:
        >>> round(float(wilson_lower(torch.tensor(8.0), 10)), 4)
        0.4902
    """
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * torch.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - margin) / (1 + z * z / n)).clamp(min=0.0)


def _column_quantile(x: torch.Tensor, q: float, chunk: int = 1024) -> torch.Tensor:
    """Per-column nearest-rank quantile; chunked because torch.quantile caps input size.

    Args:
        x: Two-dimensional tensor whose column quantiles are computed.
        q: Quantile level in ``[0, 1]``.
        chunk: Number of columns processed per ``kthvalue`` slice.
    """
    k = max(1, min(x.shape[0], round(q * (x.shape[0] - 1)) + 1))
    return torch.cat(
        [x[:, i : i + chunk].kthvalue(k, dim=0).values for i in range(0, x.shape[1], chunk)]
    )


def _ablation_hook(
    neuron_idx: int,
    pole: Pole,
    partner_idx: torch.Tensor,
    means: torch.Tensor | None,
    target: bool,
    others: bool,
) -> Callable:
    """Build a layer hook that ablates the target pole, its partners, or both.

    Args:
        neuron_idx: Index of the target neuron in the layer.
        pole: Pole of the target neuron to zero-ablate.
        partner_idx: Tensor of partner neuron indices to mean-ablate.
        means: Mean activations for ``partner_idx``, or ``None`` when there are no partners.
        target: Whether to zero-ablate the target pole.
        others: Whether to mean-ablate ``partner_idx``.
    """

    def fn(act: torch.Tensor) -> torch.Tensor:
        """Return a copy of ``act`` with the requested ablations applied.

        Args:
            act: Layer activation tensor during the forward pass.
        """
        act = act.clone()
        if target:
            act[..., neuron_idx] -= isolate_pole(act[..., neuron_idx], pole)
        if others and means is not None:
            act[..., partner_idx] = means.to(act.dtype)
        return act

    return fn


@torch.no_grad()
def joint_ablation(
    runner: NeuronHookRunner,
    prompts: Inputs,
    layer: int,
    neuron_idx: int,
    pole: Pole,
    partners: Sequence[int],
) -> JointAblation:
    """KL(clean ‖ ablated) for the pole alone, its partners alone, and all together.

    The pole is zero-ablated (its opposite pole is kept). Partners are mean-ablated over
    the prompts, which stays closer to their natural distribution than zeroing.

    Each prompt runs alone. A batch pads every prompt to the longest, and its logits are
    prompts × longest × vocabulary. For 17 prompts, one of them 577 tokens long, that was
    about 5.5 GB per copy at Qwen2.5's 151,936 tokens. Alone, a prompt costs its own length.

    Args:
        runner: Hook runner wrapping the model under test.
        prompts: Single prompt or sequence of prompts to evaluate.
        layer: MLP layer index containing the target and its partners.
        neuron_idx: Index of the target neuron in ``layer``.
        pole: Pole of the target neuron to ablate.
        partners: Indices of partner neurons in ``layer`` to mean-ablate.

    Returns:
        :class:`JointAblation` with single, partner, and joint KL divergences and shares.
    """
    from openinterpretability.harness.layer_major import map_layer_major

    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    encoded = [runner.encode([p]) for p in prompts]
    partner_idx = torch.tensor(list(partners), dtype=torch.long)
    means = None
    if len(partners):
        rows = map_layer_major(
            runner, lambda e: runner.layer_activations(e, [layer])[layer][0][:, partner_idx],
            encoded, tokens=max(e["input_ids"].shape[1] for e in encoded), logits=False,
        )  # fmt: skip
        means = torch.cat(rows).mean(0)

    fns = {
        "single": _ablation_hook(neuron_idx, pole, partner_idx, means, True, False),
        "joint": _ablation_hook(neuron_idx, pole, partner_idx, means, True, True),
    }
    if len(partners):
        fns["partners"] = _ablation_hook(neuron_idx, pole, partner_idx, means, False, True)
    kl, contrast = _kl_means(runner, encoded, fns, layer)
    kl_single, kl_partners, kl_joint = kl["single"], kl.get("partners", 0.0), kl["joint"]
    ratio = (kl_joint - kl_partners) / kl_single if kl_single > 1e-9 else None
    interaction, additive = (None, None) if ratio is None else contrast.shares()
    return JointAblation(
        partners=list(partners),
        kl_single=round(kl_single, 9),
        kl_partners=round(kl_partners, 9),
        kl_joint=round(kl_joint, 9),
        redundancy_ratio=None if ratio is None else round(ratio, 6),
        interaction=None if interaction is None else round(interaction, 6),
        additive_ratio=None if additive is None else round(additive, 6),
    )


@torch.no_grad()
def _kl_means(
    runner: NeuronHookRunner, encoded: Sequence[dict], fns: dict[str, Callable], layer: int
) -> tuple[dict[str, float], Contrast]:
    """Mean KL(clean ‖ ablated) per token over every prompt, for each ablation in ``fns``.

    It also returns the four-point contrast of the same runs. Its sums stay zero when
    ``fns`` doesn't hold all three corners of :class:`Contrast`.

    Each prompt's clean distribution is computed once and reused for every ablation. A
    streamed model runs the clean prompt and its ablations as rows of fewer passes
    (:func:`~openinterpretability.harness.memory.stream_rows`). It also runs its prompts at once
    (:func:`~openinterpretability.harness.layer_major.map_layer_major`). Otherwise each is its own
    pass, one after another.

    Args:
        runner: Hook runner wrapping the model under test.
        encoded: Pre-encoded single-prompt inputs.
        fns: Mapping from ablation name to its layer intervention hook.
        layer: MLP layer index where hooks are applied.
    """
    from openinterpretability.harness.layer_major import map_layer_major
    from openinterpretability.harness.memory import stream_rows

    variants: list[str | None] = [None, *fns]  # None is the clean run, so it comes first

    with_contrast = set(Contrast.CORNERS) <= set(fns)

    def prompt_kls(enc: dict) -> tuple[dict[str, float], int, Contrast]:
        """One prompt's summed KL per ablation, its token count and its contrast.

        Args:
            enc: Single pre-encoded prompt dictionary.
        """
        rows = stream_rows(runner, enc["input_ids"].shape[1], 1, logits=True)
        sums, clean, tokens, contrast = dict.fromkeys(fns, 0.0), None, 0, Contrast()
        for start in range(0, len(variants), rows):
            chunk = variants[start : start + rows]
            log_probs = _variant_log_probs(runner, enc, chunk, fns, layer)
            for name, row in zip(chunk, log_probs, strict=True):
                if name is None:
                    clean, tokens = row, row.shape[0]
                else:
                    sums[name] += _kl_sum(row, clean)
                    if with_contrast:
                        contrast.add(name, row, clean)
        return sums, tokens, contrast

    longest = max(e["input_ids"].shape[1] for e in encoded)
    per_prompt = map_layer_major(runner, prompt_kls, encoded, tokens=longest)
    tokens = sum(n for _, n, _ in per_prompt)
    totals = {name: sum(sums[name] for sums, _, _ in per_prompt) for name in fns}
    contrast = Contrast()
    for _, _, one in per_prompt:
        contrast.merge(one)
    kls = {name: max(0.0, total / max(tokens, 1)) for name, total in totals.items()}
    return kls, contrast


def _variant_log_probs(runner, enc: dict, chunk, fns: dict[str, Callable], layer: int):
    """One pass with a row per entry of ``chunk``: clean (``None``) or ablated by ``fns``.

    Args:
        runner: Hook runner wrapping the model under test.
        enc: Single pre-encoded prompt dictionary.
        chunk: Sequence of variant names (``None`` for clean) run in one batch.
        fns: Mapping from ablation name to its layer intervention hook.
        layer: MLP layer index where hooks are applied.
    """
    batch = {k: v.repeat(len(chunk), *[1] * (v.dim() - 1)) for k, v in enc.items()}

    def per_row(act: torch.Tensor) -> torch.Tensor:
        """Apply each chunk variant's ablation hook to its corresponding batch row.

        Args:
            act: Batched layer activation tensor with one row per entry in ``chunk``.
        """
        rows = [
            act[i : i + 1] if name is None else fns[name](act[i : i + 1])
            for i, name in enumerate(chunk)
        ]
        return torch.cat(rows)

    ablates = any(name is not None for name in chunk)
    logits = runner.run_with_interventions(batch, {layer: per_row} if ablates else None)
    return list(_log_probs(logits))


def _log_probs(logits: torch.Tensor) -> torch.Tensor:
    """``log_softmax(logits.float(), -1)``, computed in place one block at a time.

    Args:
        logits: Raw model output logits whose last dimension is vocabulary size.
    """
    logits = logits.float()
    for row in logits.flatten(0, -2).split(_KL_BLOCK):
        row -= row.logsumexp(1, keepdim=True)
    return logits


def _kl_sum(ablated: torch.Tensor, clean: torch.Tensor) -> float:
    """``KL(clean ‖ ablated)`` summed over positions, one block at a time.

    Args:
        ablated: Log-probabilities from the ablated run.
        clean: Log-probabilities from the unablated run.
    """
    return sum(
        float(F.kl_div(a, c, log_target=True, reduction="sum"))
        for a, c in zip(ablated.split(_KL_BLOCK), clean.split(_KL_BLOCK), strict=True)
    )
