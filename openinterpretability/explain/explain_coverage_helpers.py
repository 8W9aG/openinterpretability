"""Private helper functions for :mod:`openinterpretability.explain.explain_coverage`."""

from __future__ import annotations

from collections import Counter

import torch

from openinterpretability.explain.explain_groups import HEAD


def _neuron_keep_hook(mean: torch.Tensor, layer_poles: list[tuple[int, str]]):
    """Mean-ablate a layer's neurons past token 0 except the kept ``layer_poles``.

    Args:
        mean: Layer mean activation tensor.
        layer_poles: ``(index, pole)`` pairs to keep active.

    Returns:
        Forward hook callable.
    """
    pos_idx = [n for n, pole in layer_poles if pole == "positive"]
    neg_idx = [n for n, pole in layer_poles if pole != "positive"]

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Keep the active side of each listed pole, replacing everything else with the mean.

        Args:
            act: Layer neuron activation tensor.

        Returns:
            Intervened activation tensor.
        """
        out = mean.to(act).expand_as(act).clone()
        if pos_idx:
            a = act[..., pos_idx]
            out[..., pos_idx] = torch.where(a > 0, a, out[..., pos_idx])
        if neg_idx:
            a = act[..., neg_idx]
            out[..., neg_idx] = torch.where(a < 0, a, out[..., neg_idx])
        out[..., 0, :] = act[..., 0, :]  # the first token stays, as in the attribution
        return out

    return intervene


def _heads_keep_hook(layer: int, kept_heads: set[int], layer_mean: torch.Tensor, runner):
    """Build a head ablation hook for ``layer`` keeping only ``kept_heads`` active.

    Args:
        layer: Layer index.
        kept_heads: Head indices to keep unablated.
        layer_mean: Corpus mean head output tensor for ``layer``.
        runner: Model hook runner providing head widths and counts.
    """

    def intervene(z: torch.Tensor) -> torch.Tensor:
        """Replace unkept heads in ``z`` with their corpus means past token 0.

        Args:
            z: Layer attention output tensor.
        """
        z, d = z.clone(), runner.head_dim(layer)
        mean = layer_mean.to(z)
        for h in range(runner.n_heads):
            if h not in kept_heads:
                cols = slice(h * d, (h + 1) * d)
                z[..., 1:, cols] = mean[cols]
        return z

    return intervene


def _raw(clean: float, ablated: float, kept: float) -> float | None:
    """(kept − ablated) / (clean − ablated), or None when ablating changes nothing.

    Args:
        clean: Answer log-probability from the unablated model.
        ablated: Answer log-probability with all units mean-ablated.
        kept: Answer log-probability with only kept units active.
    """
    span = clean - ablated
    return (kept - ablated) / span if abs(span) > 1e-9 else None


def _share(clean: float, ablated: float, kept: float) -> float | None:
    """The credited coverage: :func:`_raw`, at most 1 (module docstring).

    Args:
        clean: Answer log-probability from the unablated model.
        ablated: Answer log-probability with all units mean-ablated.
        kept: Answer log-probability with only kept units active.
    """
    raw = _raw(clean, ablated, kept)
    return None if raw is None else min(raw, 1.0)


def _kind(unit) -> tuple[int, bool]:
    """A unit's layer, and whether it is a head: what a matched draw keeps the same.

    Args:
        unit: Unit key ``(layer, index, pole)``.
    """
    return unit[0], unit[2] == HEAD


def _spread(values: list[float]) -> float | None:
    """The population standard deviation of ``values``, or None with fewer than two.

    Args:
        values: Sample values to measure spread across.
    """
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def _coverage_dict(
    keep, runner, means, clean, ablated, kept, full, raw, baseline,
    *, heads_only=None, poles_only=None, minimal=(), minimal_coverage=None,
) -> dict:  # fmt: skip
    """Build the shared coverage summary dictionary for full and fast paths.

    Args:
        keep: Explained units kept active.
        runner: The model's runner.
        means: Each unit's corpus mean.
        clean: Clean answer log-probability.
        ablated: Mean-ablated answer log-probability.
        kept: Kept-set answer log-probability.
        full: Credited coverage, capped at 1, or None.
        raw: Uncapped coverage ratio, or None.
        baseline: Credited coverages of matched random draws.
        heads_only: Coverage keeping only heads, or None.
        poles_only: Coverage keeping only neuron poles, or None.
        minimal: Pruned minimal unit set.
        minimal_coverage: Coverage of ``minimal``, or None.

    Returns:
        Prompt coverage summary dictionary.
    """
    heads = [u for u in keep if u[2] == HEAD]
    return {
        "units": len(keep), "clean": clean, "ablated": ablated, "kept": kept,
        "coverage": full, "raw": raw,
        "overshoot": raw is not None and raw > 1.0,  # the kept units push past the clean run
        "random": sum(baseline) / len(baseline) if baseline else None,
        "random_draws": baseline,  # each draw's coverage, for the page's figure (#4479)
        "random_spread": _spread(baseline),
        "random_matched": True,
        "heads_only": heads_only, "poles_only": poles_only,
        "heads_kept": dict(sorted(Counter(u[0] for u in heads).items())),
        "n_heads": getattr(runner, "n_heads", None) if getattr(means, "heads", None) else None,
        "minimal_units": list(minimal),
        "minimal_coverage": minimal_coverage,
    }  # fmt: skip
