"""The statistics of ``scripts/vocab_effectiveness.py`` (#8927), with no model.

The scores, the comparison with a reference, and the bootstrap summaries. The script
reads the model and the corpus, and gives these functions tensors.
"""

from __future__ import annotations

import random

import torch

PER_MODEL, SEED, TOP, NULL_DRAWS, BOOT = 40, 8927, 10, 20, 1000
RANKINGS = ("raw", "effectiveness", "helpfulness", "frequency", "null")
REFERENCES = ("ablation_prob", "clamp_prob", "ablation_logp", "clamp_logp")
DEPTHS = ((0.0, 1 / 3, "early"), (1 / 3, 2 / 3, "middle"), (2 / 3, 1.01, "late"))


def depth_band(depth: float) -> str:
    """A relative depth's third of the model: early, middle or late.

    Args:
        depth: The layer over the last layer, from 0 to 1.

    Returns:
        The band's name.

    Examples:
        >>> depth_band(0.0), depth_band(0.5), depth_band(1.0)
        ('early', 'middle', 'late')
    """
    return next(name for low, high, name in DEPTHS if low <= depth < high)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman's rho of two equal-length vectors, with ties broken by position.

    Args:
        a: The first scores.
        b: The second scores, in the same order.

    Returns:
        Rho, or 0 when one vector has fewer than two values.

    Examples:
        >>> spearman(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([10.0, 20.0, 30.0]))
        1.0
        >>> spearman(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([3.0, 2.0, 1.0]))
        -1.0
        >>> spearman(torch.tensor([1.0]), torch.tensor([2.0]))
        0.0
    """
    if len(a) < 2:
        return 0.0
    ra = a.double().argsort().argsort().double()
    rb = b.double().argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return round(float((ra * rb).sum() / (ra.norm() * rb.norm())), 6)


def overlap(score: torch.Tensor, reference: torch.Tensor, k: int = TOP) -> float:
    """The share of ``score``'s top ``k`` that is in ``reference``'s top ``k``.

    Args:
        score: One ranking's scores over the candidate tokens.
        reference: The reference's scores over the same tokens.
        k: The list length.

    Returns:
        The shared fraction, from 0 to 1.

    Examples:
        >>> overlap(torch.tensor([3.0, 2.0, 1.0, 0.0]), torch.tensor([0.0, 2.0, 3.0, 1.0]), k=2)
        0.5
    """
    k = min(k, len(score))
    mine = set(score.topk(k).indices.tolist())
    return len(mine & set(reference.topk(k).indices.tolist())) / k


def accumulate(
    stats: dict, strength: torch.Tensor, scale: torch.Tensor, probs: torch.Tensor,
    targets: torch.Tensor, weights: torch.Tensor,
) -> None:  # fmt: skip
    """Add one batch's effectiveness and helpfulness sums to ``stats``.

    ``stats`` holds ``fisher`` (the sum of ``(s/σ)² p_j (1 − p_j)``), ``helpful`` (the sum
    of the loss change) and ``positions``. Positions where the pole is off add nothing to
    either sum, so only active ones are read.

    Args:
        stats: The running sums, changed in place.
        strength: ``[n]`` the pole's strength at each position.
        scale: ``[n]`` the final norm's scale at each position.
        probs: ``[n, vocab]`` the clean output probabilities.
        targets: ``[n]`` the next token at each position.
        weights: ``[vocab]`` the pole's direct weights.

    Examples:
        >>> stats = {}
        >>> accumulate(stats, torch.tensor([0.0, 1.0]), torch.ones(2),
        ...            torch.tensor([[0.5, 0.5], [0.5, 0.5]]), torch.tensor([0, 0]),
        ...            torch.tensor([1.0, 0.0]))
        >>> stats["positions"], [round(v, 4) for v in stats["fisher"].tolist()]
        (2, [0.25, 0.25])
        >>> [round(v, 4) for v in stats["helpful"].tolist()]
        [0.6201, 0.0]
    """
    stats["positions"] = stats.get("positions", 0) + len(strength)
    live = strength > 0
    s = (strength[live] / scale[live]).float()
    p = probs[live].float()
    vocab = weights.shape[0]
    fisher = stats.setdefault("fisher", torch.zeros(vocab, dtype=torch.float64))
    helpful = stats.setdefault("helpful", torch.zeros(vocab, dtype=torch.float64))
    if not len(s):
        return
    fisher.add_(((s**2)[:, None] * p * (1 - p)).sum(0).double().cpu())
    c = s[:, None] * weights.to(p.device)[None, :]
    # log(1 − p (1 − e^{−c})), written with log1p and expm1 so that small c stays exact.
    change = torch.log1p((p * torch.expm1(-c)).clamp(min=-1 + 1e-7))
    rows = torch.arange(len(s), device=p.device)
    change[rows, targets[live].to(p.device)] += c[rows, targets[live].to(p.device)]
    helpful.add_(change.sum(0).double().cpu())


def scores(weights: torch.Tensor, stats: dict) -> dict[str, torch.Tensor]:
    """``{"raw", "effectiveness", "helpfulness"}``: each ranking's score per token.

    Args:
        weights: ``[vocab]`` the pole's direct weights.
        stats: The sums of :func:`accumulate`.

    Examples:
        >>> out = scores(torch.tensor([2.0, -1.0]), {"positions": 2,
        ...     "fisher": torch.tensor([0.5, 1.0]), "helpful": torch.tensor([0.2, 0.4])})
        >>> [[round(v, 4) for v in out[k].tolist()] for k in ("effectiveness", "helpfulness")]
        [[0.5, 0.25], [0.1, 0.2]]
    """
    n = max(stats["positions"], 1)
    w = weights.double().cpu()
    return {
        "raw": w,
        "effectiveness": 0.5 * w**2 * stats["fisher"].double() / n,
        "helpfulness": stats["helpful"].double() / n,
    }


def compare(
    ranking: dict[str, torch.Tensor], references: dict[str, torch.Tensor], seed: int = SEED,
    draws: int = NULL_DRAWS, k: int = TOP,
) -> dict:  # fmt: skip
    """Each ranking's top-``k`` overlap and Spearman with each reference, on promoted tokens.

    The candidates are the tokens with a positive raw weight. The null ranks them by
    effectiveness with its per-token Fisher statistic shuffled across the whole vocabulary,
    averaged over ``draws`` shuffles.

    Args:
        ranking: The scores of :func:`scores`, with ``fisher_mean``, the per-token statistic,
            and ``frequency``, each token's mean output probability.
        references: ``{name: [vocab]}`` the mean log-probability change of each reference.
        seed: The shuffles' seed.
        draws: The number of shuffles.
        k: The list length.

    Returns:
        ``{reference: {ranking: {"overlap", "spearman"}}}``.

    Examples:
        >>> r = {"raw": torch.tensor([3.0, 2.0, 1.0, -1.0]),
        ...      "effectiveness": torch.tensor([1.0, 2.0, 3.0, 9.0]),
        ...      "helpfulness": torch.tensor([1.0, 2.0, 3.0, 9.0]),
        ...      "fisher_mean": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        ...      "frequency": torch.tensor([0.1, 0.2, 0.3, 0.4])}
        >>> out = compare(r, {"ablation": torch.tensor([1.0, 2.0, 3.0, 4.0])}, k=1, draws=2)
        >>> out["ablation"]["raw"], out["ablation"]["effectiveness"]
        ({'overlap': 0.0, 'spearman': -1.0}, {'overlap': 1.0, 'spearman': 1.0})
    """
    promoted = ranking["raw"] > 0
    gen = torch.Generator().manual_seed(seed)
    nulls = []
    for _ in range(draws):
        shuffled = ranking["fisher_mean"][torch.randperm(len(promoted), generator=gen)]
        nulls.append((0.5 * ranking["raw"] ** 2 * shuffled)[promoted])
    out = {}
    for name, ref in references.items():
        ref_p = ref.double().cpu()[promoted]
        row = {r: {"overlap": round(overlap(ranking[r][promoted], ref_p, k), 4),
                   "spearman": spearman(ranking[r][promoted], ref_p)}
               for r in ("raw", "effectiveness", "helpfulness", "frequency")}  # fmt: skip
        row["null"] = {
            "overlap": round(sum(overlap(n, ref_p, k) for n in nulls) / draws, 4),
            "spearman": round(sum(spearman(n, ref_p) for n in nulls) / draws, 6),
        }
        out[name] = row
    return out


def bootstrap(values: list[float], boot: int = BOOT, seed: int = SEED) -> dict:
    """The mean of ``values`` with a 95% percentile bootstrap interval.

    Args:
        values: One value per pole.
        boot: The number of resamples.
        seed: Their seed.

    Examples:
        >>> bootstrap([1.0, 1.0, 1.0])
        {'mean': 1.0, 'ci95': [1.0, 1.0], 'n': 3}
    """
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(boot))
    return {"mean": round(sum(values) / len(values), 4),
            "ci95": [round(means[int(0.025 * boot)], 4), round(means[int(0.975 * boot) - 1], 4)],
            "n": len(values)}  # fmt: skip


def changes(clean: torch.Tensor, other: torch.Tensor) -> dict[str, torch.Tensor]:
    """``{"logp", "prob"}``: the summed change per token from ``other`` to ``clean``.

    ``logp`` is the change in log-probability. ``prob`` is the change in probability,
    which weights a token by how much of the output it is. At a pole in the last layer,
    the ``logp`` change is the raw direct weight minus a constant at each position. So it
    ranks the tokens as the logit lens does, by construction.

    Args:
        clean: ``[n, vocab]`` log-probabilities with the pole as it is.
        other: ``[n, vocab]`` log-probabilities with the pole ablated (or at baseline).

    Examples:
        >>> out = changes(torch.tensor([[0.0, -1.0]]).log_softmax(-1),
        ...               torch.tensor([[0.0, 0.0]]).log_softmax(-1))
        >>> [round(v, 4) for v in out["logp"].tolist()], [round(v, 4) for v in out["prob"].tolist()]
        ([0.3799, -0.6201], [0.2311, -0.2311])
    """
    return {"logp": (clean - other).sum(0).double().cpu(),
            "prob": (clean.exp() - other.exp()).sum(0).double().cpu()}  # fmt: skip


def summary_rows(poles: list[dict], **keys) -> list[dict]:
    """One row per reference, ranking and metric: the pole mean, and its paired gains.

    ``gain_over_raw`` is the gain over the logit lens. ``gain_over_frequency`` is the gain over
    the frequency baseline, which a ranking must beat to show that it reads the pole.

    Args:
        poles: The pole rows, each with its ``compare`` result.
        **keys: What the rows describe, such as ``model`` and ``depth``.

    Examples:
        >>> pole = {"compare": {"ablation_prob": {r: {"overlap": 0.5, "spearman": 0.1}
        ...                                  for r in RANKINGS}}}
        >>> rows = summary_rows([pole], model="all")
        >>> rows[0]["ranking"], rows[0]["mean"], rows[0]["gain_over_raw"]["mean"]
        ('raw', 0.5, 0.0)
        >>> rows[0]["gain_over_frequency"]["mean"]
        0.0
    """
    rows = []
    for ref in REFERENCES:
        # A pole that never fired on the corpus sample has no ablation references.
        mine = [p["compare"][ref] for p in poles if ref in p["compare"]]
        if not mine:
            continue
        for metric in ("overlap", "spearman"):
            for r in RANKINGS:
                vals = [c[r][metric] for c in mine]
                gains = {f"gain_over_{b}": bootstrap([v - c[b][metric] for v, c in
                                                      zip(vals, mine, strict=True)])
                         for b in ("raw", "frequency")}  # fmt: skip
                rows.append({"table": "summary", **keys, "reference": ref, "metric": metric,
                             "ranking": r, **bootstrap(vals), **gains})  # fmt: skip
    return rows
