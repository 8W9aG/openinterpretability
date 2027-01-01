"""The sums, the ridge fits and the baselines of ``scripts/fitted_directions.py`` (#7349).

One pass over the corpus gives each layer's sums for train, validation and test. The fits and
every correlation come from these sums, so no activation is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from openinterpretability.harness.readouts.sister_reference import estimate, max_abs_normal
from openinterpretability.harness.readouts.sisters import pole_columns

FOLDS = ("train", "val", "test")
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # added to the diagonal of a correlation matrix


class Moments:
    """The sums of one layer and one fold that the fits and the correlations need."""

    def __init__(self) -> None:
        """Start empty sums."""
        self.n = 0
        self.sums: dict[str, torch.Tensor] = {}

    def add(self, a: torch.Tensor, x: torch.Tensor) -> None:
        """Count one batch.

        Args:
            a: The layer's raw activations, ``[n, w]``.
            x: The source poles' strengths at the same positions, ``[n, P]``.
        """
        poles = pole_columns(a)
        new = {
            "a": a.sum(0), "x": x.sum(0), "xx": (x * x).sum(0), "aa": a.T @ a, "ax": a.T @ x,
            "p": poles.sum(0), "pp": (poles * poles).sum(0), "px": poles.T @ x,
        }  # fmt: skip
        self.n += a.shape[0]
        for key, value in new.items():
            if key in self.sums:
                self.sums[key] += value
            else:
                self.sums[key] = value

    def to(self, device: str | torch.device, gram: bool = True) -> Moments:
        """Copy the sums to ``device`` in float64.

        Args:
            device: Where the copy goes.
            gram: Also copy the Gram matrix, which is by far the largest block.

        Returns:
            New sums. The old ones don't change.
        """
        out = Moments()
        out.n = self.n
        out.sums = {
            k: v.to(device, torch.float64) for k, v in self.sums.items() if gram or k != "aa"
        }
        return out

    def offload(self) -> None:
        """Move the sums to the CPU, so that the device has space for the fits."""
        self.sums = {k: v.cpu() for k, v in self.sums.items()}

    def cov(self, left: str, right: str) -> torch.Tensor:
        """Give the covariance matrix of two blocks of columns.

        Args:
            left: ``a`` for the activations, or ``p`` for the poles.
            right: ``a`` for the activations, or ``x`` for the source poles.

        Returns:
            The matrix ``[columns of left, columns of right]``.
        """
        out = self.sums[left + right] / self.n
        return out.addr_(self.sums[left] / self.n, self.sums[right] / self.n, alpha=-1)

    def var(self, block: str) -> torch.Tensor:
        """Give the variance of each column of ``p`` or ``x``.

        Args:
            block: ``p`` for the poles, or ``x`` for the source poles.

        Returns:
            One variance per column, at least 0.
        """
        mean = self.sums[block] / self.n
        return (self.sums[block + block] / self.n - mean**2).clamp(min=0)


def merge(one: Moments, two: Moments) -> Moments:
    """Add the sums of two folds.

    Args:
        one: The first fold's sums.
        two: The second fold's sums.

    Returns:
        New sums over both folds, without the Gram matrix.
    """
    out = Moments()
    out.n = one.n + two.n
    out.sums = {k: one.sums[k] + two.sums[k] for k in one.sums if k != "aa"}
    return out


def _ratio(cov: torch.Tensor, var_a: torch.Tensor, var_b: torch.Tensor) -> torch.Tensor:
    """Give the correlation, or 0 where a variance is 0.

    Args:
        cov: The covariances.
        var_a: The first variances, of a shape that broadcasts with ``cov``.
        var_b: The second variances, likewise.

    Returns:
        The correlations.
    """
    scale = (var_a.clamp(min=0) * var_b.clamp(min=0)).sqrt()
    return torch.where(scale > 0, cov / scale.clamp(min=1e-300), torch.zeros_like(cov))


def ridge_fits(folds: dict[str, Moments], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Fit every pole from one layer at every penalty, and score the fits.

    Each activation is scaled to unit variance on train. A column that is constant on train
    gets no weight.

    Args:
        folds: The layer's sums for each fold.
        device: Where the fits run. One fold at a time is there, because a Gram matrix of the
            widest model takes 640 MB in float64.

    Returns:
        The validation r and the test r, each ``[penalties, poles]``.
    """
    train = folds["train"].to(device)
    gram = train.cov("a", "a")
    del train.sums["aa"]
    sd = gram.diagonal().clamp(min=0).sqrt()
    inv = torch.where(sd > 0, 1 / sd.clamp(min=1e-300), torch.zeros_like(sd))
    gram.mul_(inv[:, None]).mul_(inv[None, :])
    target = inv[:, None] * train.cov("a", "x")
    weights, added = [], 0.0
    for penalty in PENALTIES:
        gram.diagonal().add_(penalty - added)
        added = penalty
        weights.append(inv[:, None] * torch.cholesky_solve(target, torch.linalg.cholesky(gram)))
    del gram
    scores = []
    for fold in ("val", "test"):
        part = folds[fold].to(device)
        cov_aa, cov_ax, var_x = part.cov("a", "a"), part.cov("a", "x"), part.var("x")
        del part
        scores.append(torch.stack([
            _ratio((w * cov_ax).sum(0), (w * (cov_aa @ w)).sum(0), var_x) for w in weights
        ]))  # fmt: skip
        del cov_aa
    return scores[0].cpu(), scores[1].cpu()


def neuron_scores(folds: dict[str, Moments]) -> tuple[torch.Tensor, ...]:
    """Find each source pole's best single pole in one layer.

    Args:
        folds: The layer's sums for each fold. The work is small and runs on the CPU.

    Returns:
        For each source pole: the r that picks the neuron, from train and validation, then
        its column, its test r, and the rotation reference on test.
    """
    train, val, test = (folds[fold].to("cpu", gram=False) for fold in FOLDS)
    seen = merge(train, val)
    pick = _ratio(seen.cov("p", "x"), seen.var("p")[:, None], seen.var("x")[None, :])
    best, column = pick.max(dim=0)
    held = _ratio(test.cov("p", "x"), test.var("p")[:, None], test.var("x")[None, :])
    held = held.gather(0, column[None, :])[0]
    cov = test.cov("a", "x")
    squares = folds["test"].sums["aa"].diagonal().cpu().double() / test.n
    trace = float((squares - (test.sums["a"] / test.n) ** 2).clamp(min=0).sum())
    m_w = max_abs_normal(cov.shape[0])
    var_x = test.var("x").tolist()
    norms = cov.norm(dim=0).tolist()
    reference = [estimate(c, v, trace, m_w) for c, v in zip(norms, var_x, strict=True)]
    return best, column, held, torch.tensor(reference)


@dataclass
class Best:
    """What the layers so far give for each source pole."""

    fit: dict[int, tuple] = field(default_factory=dict)  # (val r, test r, layer, penalty)
    neuron: dict[int, tuple] = field(default_factory=dict)  # (pick r, test r, layer, col, ref)

    def update(self, layer: int, folds: dict[str, Moments], neurons: bool, device="cpu") -> None:
        """Compare one layer's fits and neurons with the best so far.

        Args:
            layer: The other model's layer.
            folds: The layer's sums for each fold.
            neurons: Also look for the best single pole.
            device: Where the ridge fits run.
        """
        val, test = ridge_fits(folds, device)
        top, at = val.max(dim=0)
        for i, (value, row) in enumerate(zip(top.tolist(), at.tolist(), strict=True)):
            if i not in self.fit or value > self.fit[i][0]:
                self.fit[i] = (value, float(test[row, i]), layer, PENALTIES[row])
        if not neurons:
            return
        columns = zip(*(t.tolist() for t in neuron_scores(folds)), strict=True)
        for i, (value, column, held, reference) in enumerate(columns):
            if i not in self.neuron or value > self.neuron[i][0]:
                self.neuron[i] = (value, held, layer, column, reference)


def token_r(ids: dict[str, torch.Tensor], x: dict[str, torch.Tensor]) -> list[float]:
    """Predict each strength from the source token alone, and score it on test.

    The prediction is the token's mean strength on train. A token that train doesn't have
    gets the mean over train.

    Args:
        ids: The source token at each position, for ``train`` and ``test``.
        x: The strengths ``[n, P]`` at those positions, for the same folds.

    Returns:
        The test r of each pole, or 0 where the prediction or the pole is constant.

    >>> train, test = torch.tensor([1, 1, 2]), torch.tensor([1, 2, 9])
    >>> x = {"train": torch.tensor([[2.0], [4.0], [0.0]]),
    ...      "test": torch.tensor([[3.0], [0.0], [2.0]])}
    >>> [round(r, 4) for r in token_r({"train": train, "test": test}, x)]
    [1.0]
    """
    size = int(max(i.max() for i in ids.values())) + 1
    values = x["train"].double()
    total = torch.zeros(size, values.shape[1], dtype=torch.float64)
    total.index_add_(0, ids["train"], values)
    count = torch.bincount(ids["train"], minlength=size).double()[:, None]
    means = torch.where(count > 0, total / count.clamp(min=1), values.mean(0)[None, :])
    guess, real = means[ids["test"]], x["test"].double()
    guess, real = guess - guess.mean(0), real - real.mean(0)
    return _ratio((guess * real).sum(0), (guess**2).sum(0), (real**2).sum(0)).tolist()
