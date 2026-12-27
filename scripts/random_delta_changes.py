"""The weight changes that scripts/random_delta_keep.py tests (#5154, #6814, #15479).

Δ is a tuned model's weights minus its base model's. Each condition of
:data:`CONDITIONS` adds a change made from Δ to the base model's weights.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch

from openinterpretability.interference.floors import _noise_like

# The names of the MLP matrices of a Qwen2 block end with these.
MLP_MATRICES = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
CONDITIONS = (
    "instruct",
    "instruct_mlp",
    "random_mlp",
    "random_all",
    "random_mlp_rank",
    "random_mlp_spectrum",
)
RANDOM = ("random_mlp", "random_all", "random_mlp_rank", "random_mlp_spectrum")


def is_mlp(name: str) -> bool:
    """True when the parameter ``name`` is one of a block's MLP matrices.

    Args:
        name: A parameter's name, as ``named_parameters`` gives it.
    """
    return name.endswith(MLP_MATRICES)


def deltas(base_model, other_model) -> dict[str, torch.Tensor]:
    """Each weight of ``other_model`` minus the same weight of ``base_model``, on the CPU.

    Args:
        base_model: The base model.
        other_model: The model with the same parameter names, such as the instruct model.
    """
    theirs = dict(other_model.named_parameters())
    return {
        name: theirs[name].detach().float().cpu() - weight.detach().float().cpu()
        for name, weight in base_model.named_parameters()
    }


def low_rank_like(tensor: torch.Tensor, rank: int, generator: torch.Generator) -> torch.Tensor:
    """A random matrix U Vᵀ of rank ``rank``, with the shape and Frobenius norm of ``tensor``.

    U is ``[rows, rank]`` and V is ``[columns, rank]``, both standard Gaussian. U is drawn
    first, then V.

    Args:
        tensor: The 2-D tensor whose shape and Frobenius norm the change matches.
        rank: The rank of U Vᵀ. It is at most the smaller side of ``tensor``.
        generator: The random number generator, so that the draw repeats.

    Raises:
        ValueError: ``tensor`` is not 2-D, or ``rank`` is not from 1 to its smaller side.
    """
    if tensor.dim() != 2 or not 1 <= rank <= min(tensor.shape):
        raise ValueError(f"rank {rank} does not fit a tensor of shape {tuple(tensor.shape)}")
    rows, columns = tensor.shape
    u = torch.randn(rows, rank, generator=generator, dtype=torch.float32)
    v = torch.randn(columns, rank, generator=generator, dtype=torch.float32)
    change = u @ v.T
    return change * (float(tensor.float().norm()) / float(change.norm()))


def haar_orthonormal(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """A Haar-random matrix of shape ``(rows, cols)`` with orthonormal columns.

    Draws a standard Gaussian matrix and takes its reduced QR factor. Each column is
    multiplied by the sign of its diagonal entry in R so the draw is Haar-invariant.

    Args:
        rows: Number of rows. Must be at least ``cols``.
        cols: Number of orthonormal columns.
        generator: Random number generator, so that the draw repeats.
    """
    raw = torch.randn(rows, cols, generator=generator, dtype=torch.float32)
    q, r = torch.linalg.qr(raw, mode="reduced")
    diag = torch.diagonal(r)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * signs


def spectrum_like(tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """A random matrix with the singular values of ``tensor`` and Haar-random singular vectors.

    Draws Haar-random orthonormal ``U`` then ``V`` of width ``min(rows, columns)``.
    Returns ``U diag(s) Vᵀ``, which preserves the singular spectrum and Frobenius norm.

    Args:
        tensor: The 2-D tensor whose shape and singular values the change matches.
        generator: Random number generator, so that the draw repeats.

    Raises:
        ValueError: ``tensor`` is not 2-D.
    """
    if tensor.dim() != 2:
        raise ValueError(f"spectrum_like needs a 2-D tensor, got shape {tuple(tensor.shape)}")
    rows, columns = tensor.shape
    k = min(rows, columns)
    singular_values = torch.linalg.svdvals(tensor.float())
    u = haar_orthonormal(rows, k, generator)
    v = haar_orthonormal(columns, k, generator)
    return (u * singular_values) @ v.T


def change_for(
    condition: str,
    delta: dict[str, torch.Tensor],
    seed: int = 0,
    rank: int | None = None,
    scale: float = 1.0,
) -> dict:
    """The change that ``condition`` adds to the base weights, keyed by parameter name.

    Args:
        condition: One of :data:`CONDITIONS`.
        delta: Δ for each weight, from :func:`deltas`.
        seed: The seed of the noise. Only the random conditions use it.
        rank: The rank of each matrix's change. Only ``random_mlp_rank`` uses it.
        scale: Multiplies a random change, so that its norm is ``scale`` times its Δ's (#6842).
            An instruct condition ignores it.

    Returns:
        ``{name: tensor}`` for each weight that the condition changes.

    Raises:
        ValueError: ``condition`` is not one of :data:`CONDITIONS`, or
            ``random_mlp_rank`` has no rank.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition}")
    every_weight = condition in ("instruct", "random_all")
    names = sorted(n for n in delta if every_weight or is_mlp(n))
    if condition in ("instruct", "instruct_mlp"):
        return {n: delta[n] for n in names}
    generator = torch.Generator().manual_seed(seed)
    if condition == "random_mlp_rank":
        if rank is None:
            raise ValueError("random_mlp_rank needs a rank")
        made = {n: low_rank_like(delta[n], rank, generator) for n in names}
    elif condition == "random_mlp_spectrum":
        made = {n: spectrum_like(delta[n], generator) for n in names}
    else:
        made = {n: _noise_like(delta[n], generator) for n in names}
    return {n: t * scale for n, t in made.items()} if scale != 1.0 else made


def scale_label(scale: float) -> str:
    """The condition's name in the rows for ``random_all`` at ``scale`` times its Δ's norm.

    Args:
        scale: The factor of the change's norm, for example 4.5.
    """
    return f"random_all_x{scale:g}"


def bisect_scale(measure, target: float, low: float, high: float, steps: int = 8) -> float:
    """The factor in ``[low, high]`` at which ``measure`` gives ``target``, by bisection on its log.

    ``measure`` must fall as the factor rises, as a correlation does. A factor outside the
    range that ``measure`` brackets gives the nearer end.

    Args:
        measure: A function of the factor.
        target: The value to match.
        low: The smallest factor.
        high: The largest factor.
        steps: The halvings of the log range.
    """
    for _ in range(steps):
        mid = (low * high) ** 0.5
        if measure(mid) > target:
            low = mid
        else:
            high = mid
    return (low * high) ** 0.5


def runs(names, seeds: dict[str, range], ranks) -> list[tuple[str, str, int | None, int | None]]:
    """``(condition, label, seed, rank)`` for each run, in the order the runs go.

    The label is the condition's name in the rows. It is the condition, except that
    ``random_mlp_rank`` gets its rank added, for example ``random_mlp_rank8``.

    Args:
        names: The conditions to run, from :data:`CONDITIONS`.
        seeds: The seeds of each random condition. A condition with no entry runs once.
        ranks: The ranks of ``random_mlp_rank``.
    """
    out = []
    for name in names:
        for rank in ranks if name == "random_mlp_rank" else [None]:
            label = f"{name}{rank}" if rank is not None else name
            out += [(name, label, seed, rank) for seed in seeds.get(name, [None])]
    return out


def only_slugs(records, path: Path | None, model: str) -> list:
    """The records whose pole has a ``base`` row of ``model`` in the results at ``path``.

    A run with the poles of an earlier run can be paired with it pole by pole. The
    registry grows, so a plain run selects more poles than the earlier one did.

    Args:
        records: The VERIFIED records.
        path: An earlier run's JSONL results. With none, every record is kept.
        model: The base model's name.
    """
    if path is None:
        return list(records)
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    keep = {r["slug"] for r in rows if r["table"] == "base" and r["model"] == model}
    return [r for r in records if r.submission.identifier.slug in keep]


@contextmanager
def changed(model, change: dict[str, torch.Tensor]):
    """``model`` with ``change`` added to its weights. The weights are copied back afterwards.

    Args:
        model: The model to change in place.
        change: The tensor to add to each named parameter, from :func:`change_for`.
    """
    params = dict(model.named_parameters())
    saved = {n: params[n].detach().cpu().clone() for n in change}
    with torch.no_grad():
        for name, tensor in change.items():
            params[name].add_(tensor.to(params[name].device, params[name].dtype))
    try:
        yield model
    finally:
        with torch.no_grad():
            for name, weight in saved.items():
                params[name].copy_(weight.to(params[name].device))
