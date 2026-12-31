"""The sparse fits of scripts/compressed_sensing_units.py (#5602).

Each fit takes a 0/1 design matrix of keep-masks and the coverage of each mask. ``l1_fit``
and ``omp`` fit a first-order model. ``pairs_order`` adds a term for each pair of screened
units. ``marginal`` ranks the columns by their correlation with the coverage.
"""

from __future__ import annotations

import math

import torch


def standardise(x: torch.Tensor, y: torch.Tensor):
    """``x`` and ``y`` centred, and ``x``'s columns scaled to unit norm, with the scale.

    Args:
        x: The design matrix.
        y: The responses.

    Returns:
        ``(x, y, x mean, y mean, column norms)``.

    Examples:
        >>> xs, ys, *_ = standardise(torch.tensor([[1.0], [3.0]]), torch.tensor([1.0, 2.0]))
        >>> xs.flatten().tolist(), ys.tolist()
        ([-0.7071067690849304, 0.7071067690849304], [-0.5, 0.5])
    """
    xm, ym = x.mean(0), y.mean()
    xc = x - xm
    norm = xc.norm(dim=0).clamp_min(1e-12)
    return xc / norm, y - ym, xm, ym, norm


def spectral(x: torch.Tensor, steps: int = 50) -> float:
    """The largest singular value of ``x``, by power iteration, raised by 1% for safety.

    Args:
        x: The matrix.
        steps: The iterations.

    Examples:
        >>> round(spectral(torch.diag(torch.tensor([3.0, 1.0]))), 2)
        3.03
    """
    v = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
    for _ in range(steps):
        v = x.T @ (x @ v)
        v = v / v.norm().clamp_min(1e-12)
    return 1.01 * float((x @ v).norm())


def fista(x: torch.Tensor, y: torch.Tensor, lam: float, steps: int = 500) -> torch.Tensor:
    """The L1-penalised least-squares weights, ``½‖y − xw‖² + lam‖w‖₁``, by FISTA.

    Args:
        x: The design matrix, centred.
        y: The responses, centred.
        lam: The L1 penalty.
        steps: The iterations.

    Returns:
        The weights.

    Examples:
        >>> x = torch.eye(3)
        >>> fista(x, torch.tensor([2.0, 0.5, 3.0]), 1.0).tolist()
        [1.0, 0.0, 2.0]
    """
    step = 1.0 / spectral(x) ** 2
    w = z = torch.zeros(x.shape[1], device=x.device, dtype=x.dtype)
    t = 1.0
    for _ in range(steps):
        grad = x.T @ (x @ z - y)
        moved = z - step * grad
        nxt = torch.sign(moved) * (moved.abs() - step * lam).clamp_min(0)
        t2 = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z, w, t = nxt + ((t - 1) / t2) * (nxt - w), nxt, t2
    return w


def omp(x: torch.Tensor, y: torch.Tensor, k: int) -> list[int]:
    """The columns that orthogonal matching pursuit picks, in pick order, at most ``k``.

    Args:
        x: The design matrix, centred, with columns of unit norm.
        y: The responses, centred.
        k: The most columns to pick.

    Examples:
        >>> x = torch.eye(3)
        >>> omp(x, torch.tensor([0.1, 2.0, -1.0]), 2)
        [1, 2]
    """
    picked: list[int] = []
    residual = y.clone()
    for _ in range(min(k, x.shape[1], x.shape[0])):
        score = (x.T @ residual).abs()
        score[picked] = -1
        picked.append(int(score.argmax()))
        sub = x[:, picked]
        coef = torch.linalg.lstsq(sub, y[:, None]).solution[:, 0]
        residual = y - sub @ coef
    return picked


def r2(y: torch.Tensor, pred: torch.Tensor) -> float:
    """The share of ``y``'s variance that ``pred`` explains.

    Args:
        y: The responses.
        pred: The predictions.

    Examples:
        >>> r2(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0]))
        1.0
    """
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum().clamp_min(1e-12))


def l1_fit(x: torch.Tensor, y: torch.Tensor, train: int) -> dict:
    """The L1 fit whose penalty predicts the held-out rows best, from a path of 8 penalties.

    Args:
        x: The design matrix, as floats, one row per mask.
        y: The responses.
        train: The first ``train`` rows fit the weights, and the rest score them.

    Returns:
        ``weights`` in the original scale, ``r2`` on the held-out rows, ``lam`` and
        ``nonzero``.
    """
    xs, ys, xm, ym, norm = standardise(x[:train], y[:train])
    top = float((xs.T @ ys).abs().max())
    best = None
    for lam in (top * 0.5**i for i in range(1, 9)):
        w = fista(xs, ys, lam)
        weights = w / norm
        pred = (x[train:] - xm) @ weights + ym
        score = r2(y[train:], pred) if len(y) > train else 0.0
        if best is None or score > best["r2"]:
            best = {"weights": weights, "r2": score, "lam": lam, "nonzero": int((w != 0).sum())}
    return best


def ranked(weights: torch.Tensor) -> list[int]:
    """The columns with a positive weight, largest first: the units that help when kept.

    Args:
        weights: The fitted weights.

    Examples:
        >>> ranked(torch.tensor([0.1, -0.3, 0.5, 0.0]))
        [2, 0]
    """
    order = torch.argsort(weights, descending=True).tolist()
    return [i for i in order if weights[i] > 0]


def pairs_order(x: torch.Tensor, y: torch.Tensor, screen: list[int], train: int) -> dict:
    """Fit first-order and pairwise terms on the ``screen`` columns, then order them greedily.

    The order adds, at each step, the unit that raises the fitted model's prediction most,
    with every other unit dropped. When no unit alone raises it, the order starts from the
    pair that raises it most, larger single weight first. It costs no forward pass. The
    ``screen`` must come from the training rows only, or the held-out ``r2`` is too high.

    Args:
        x: The design matrix, one row per mask.
        y: The responses.
        screen: The columns to keep.
        train: The rows that fit the weights.

    Returns:
        ``order`` (columns of ``x``), the held-out ``r2`` of the fit with pair terms,
        ``first_r2`` of a first-order fit on the same columns, and the ``nonzero_pairs``.
    """
    sub = x[:, screen]
    i, j = torch.triu_indices(len(screen), len(screen), 1)
    feats = torch.cat([sub, sub[:, i] * sub[:, j]], dim=1)
    fit = l1_fit(feats, y, train)
    w = fit["weights"]
    single, pair = w[: len(screen)], torch.zeros(len(screen), len(screen), device=w.device)
    pair[i, j] = w[len(screen) :]
    pair = pair + pair.T
    kept = torch.zeros(len(screen), device=w.device)
    order = []
    both = single[:, None] + single[None, :] + pair  # the rise from each pair, kept together
    both.fill_diagonal_(-float("inf"))
    if len(screen) > 1 and float(single.max()) <= 0 < float(both.max()):
        a, b = divmod(int(both.argmax()), len(screen))
        for unit in sorted((a, b), key=lambda u: -float(single[u])):
            order.append(screen[unit])
            kept[unit] = 1
    for _ in range(len(screen) - len(order)):
        gain = single + pair @ kept  # the prediction's rise if each unit were added
        gain[kept.bool()] = -float("inf")
        best = int(gain.argmax())
        if gain[best] <= 0:
            break
        order.append(screen[best])
        kept[best] = 1
    return {"order": order, "r2": fit["r2"], "first_r2": l1_fit(sub, y, train)["r2"],
            "nonzero_pairs": int((w[len(screen) :] != 0).sum())}  # fmt: skip


def first_at(path: list[float], target: float) -> int | None:
    """The set size (1-based) at which ``path`` first reaches ``target``, or None.

    Args:
        path: The coverage of the sets of size 1, 2, 3 …
        target: The coverage to reach.

    Examples:
        >>> first_at([0.1, 0.5, 0.95], 0.9), first_at([0.1], 0.9)
        (3, None)
    """
    from openinterpretability.explain.explain_joint import TOLERANCE

    return next((i + 1 for i, v in enumerate(path) if v >= target - TOLERANCE), None)


def overlap(found: list, reference: list) -> dict:
    """The Jaccard index of two unit sets, and the share of ``reference`` that ``found`` holds.

    Args:
        found: One set of units.
        reference: The other.

    Examples:
        >>> overlap([1, 2, 3], [2, 3, 4, 5])
        {'jaccard': 0.4, 'recall': 0.5}
    """
    a, b = set(found), set(reference)
    union = a | b
    return {"jaccard": round(len(a & b) / len(union), 4) if union else 0.0,
            "recall": round(len(a & b) / len(b), 4) if b else 0.0}  # fmt: skip


def marginal(x: torch.Tensor, y: torch.Tensor) -> list[int]:
    """The columns in order of their correlation with ``y``, highest first.

    Args:
        x: The design matrix.
        y: The responses.

    Examples:
        >>> x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        >>> marginal(x, torch.tensor([0.0, 1.0, 1.0]))
        [1, 0]
    """
    xs, ys, *_ = standardise(x, y)
    return torch.argsort(xs.T @ ys, descending=True).tolist()
