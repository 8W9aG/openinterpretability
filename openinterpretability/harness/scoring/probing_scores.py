"""Scoring and linear-probe fitting helpers for :mod:`probing`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from openinterpretability.core.analysis.probing import ProbeScore, SiteProbes, SparsePoint
from openinterpretability.core.stats import rank_columns
from openinterpretability.harness.scoring.probe_scores import Draws, recall_at_fpr, with_intervals

SPARSE_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
NEEDED_MARGIN = 0.02  # a sparse probe "matches" the dense one within this balanced accuracy
DEFAULT_L2 = 1e-3


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann–Whitney AUROC with ties counted half (pole strengths are mostly zeros).

    Args:
        scores: Scalar predictions ``[n]`` for each token.
        labels: Boolean ground-truth labels ``[n]``.

    Returns:
        Area under the ROC curve in ``[0, 1]``.

    Examples:
        >>> auroc(torch.tensor([0.1, 0.9]), torch.tensor([False, True]))
        1.0
    """
    ranks = rank_columns(scores[:, None].float())[:, 0]
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels].sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(predicted: torch.Tensor, labels: torch.Tensor) -> float:
    """The mean of the true positive and true negative rates.

    Args:
        predicted: Boolean predicted class ``[n]`` for each token.
        labels: Boolean ground-truth labels ``[n]``.

    Returns:
        Balanced accuracy in ``[0, 1]``.

    Examples:
        >>> balanced_accuracy(torch.tensor([False, True]), torch.tensor([False, True]))
        1.0
    """
    tpr = (predicted & labels).sum() / labels.sum()
    tnr = (~predicted & ~labels).sum() / (~labels).sum()
    return float((tpr + tnr) / 2)


def fit_threshold(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """The cut ``score >= t`` with the best balanced accuracy on these tokens.

    Args:
        scores: Scalar training scores ``[n]``.
        labels: Boolean training labels ``[n]``.

    Returns:
        Threshold value maximizing balanced accuracy on ``scores``.

    Examples:
        >>> fit_threshold(torch.tensor([0.0, 2.0]), torch.tensor([False, True]))
        2.0
    """
    values = scores.unique()
    pos, neg = scores[labels].sort().values, scores[~labels].sort().values
    tpr = (len(pos) - torch.searchsorted(pos, values)) / len(pos)
    fpr = (len(neg) - torch.searchsorted(neg, values)) / len(neg)
    return float(values[(tpr + 1 - fpr).argmax()])


def held_out_score(
    train: torch.Tensor,
    train_y: torch.Tensor,
    test: torch.Tensor,
    test_y: torch.Tensor,
    draws: Draws = (),
) -> ProbeScore:
    """Fit a threshold on the training scores, and score the test scores with it.

    Args:
        train: Training scalar scores ``[n_train]``.
        train_y: Training boolean labels ``[n_train]``.
        test: Held-out scalar scores ``[n_test]``.
        test_y: Held-out boolean labels ``[n_test]``.
        draws: Bootstrap resamples of the held-out tokens. The threshold stays the same
            in every resample. Empty for no intervals.

    Returns:
        :class:`ProbeScore` with held-out balanced accuracy, AUROC and recall at
        ``LOW_FPR``, with intervals.

    Examples:
        >>> y = torch.tensor([False, True])
        >>> s = torch.tensor([0.0, 2.0])
        >>> held_out_score(s, y, s, y).auroc
        1.0
    """
    t = fit_threshold(train, train_y)

    def measure(s: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
        """The three scores of ``s`` against labels ``y``.

        Args:
            s: The scores.
            y: The labels.
        """
        return balanced_accuracy(s >= t, y), auroc(s, y), recall_at_fpr(s, y)

    names = ("balanced_accuracy", "auroc", "recall_at_low_fpr")
    return ProbeScore(**with_intervals(measure, names, test, test_y, draws))


def standardiser(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and standard deviation of each column, the deviation at least 1e-6.

    Args:
        x: Feature matrix ``[n, d]``.

    Returns:
        Tuple ``(mean, std)``, each of shape ``[d]``.

    Examples:
        >>> mean, std = standardiser(torch.tensor([[1.0, 2.0], [3.0, 2.0]]))
        >>> mean.tolist()
        [2.0, 2.0]
    """
    return x.mean(0), x.std(0).clamp(min=1e-6)


def fit_logistic(
    x: torch.Tensor, y: torch.Tensor, l2: float = DEFAULT_L2, steps: int = 200
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit class-balanced logistic regression on standardised ``x``.

    Returns the weights in raw activation space and the bias, so ``x @ w + b`` is the logit.

    Args:
        x: Training activation matrix ``[n, d]``.
        y: Boolean training labels ``[n]``.
        l2: L2 penalty weight on standardised coefficients.
        steps: Maximum L-BFGS optimisation iterations.

    Returns:
        Tuple ``(weights, bias)`` expressed in raw activation space.

    Examples:
        >>> x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
        >>> y = torch.tensor([False, False, True, True])
        >>> w, _ = fit_logistic(x, y)
        >>> bool(w[0] > 0)
        True
    """
    mean, std = standardiser(x)
    z = (x - mean) / std
    weight = torch.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    target = y.float()

    def closure():
        """Compute L2-regularised class-balanced BCE loss and its gradients."""
        opt.zero_grad()
        logits = z @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target, weight=weight, reduction="sum"
        )
        loss = loss + l2 * (w * w).sum()
        loss.backward()
        return loss

    # Re-enable autograd so probe fitting works inside ``@torch.no_grad`` callers.
    with torch.enable_grad():
        opt.step(closure)
    w_raw = w.detach() / std
    return w_raw, b.detach() - (mean * w_raw).sum()


def mass_mean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The mass-mean direction: the positive mean minus the negative mean.

    Args:
        x: Activation matrix ``[n, d]``.
        y: Boolean class labels ``[n]``.

    Returns:
        Difference vector ``[d]`` from negative mean to positive mean.

    Examples:
        >>> mass_mean(torch.tensor([[0.0], [2.0]]), torch.tensor([False, True])).tolist()
        [2.0]
    """
    return x[y].mean(0) - x[~y].mean(0)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """The cosine of ``a`` and ``b``.

    Args:
        a: First direction vector ``[d]``.
        b: Second direction vector ``[d]``.

    Returns:
        Cosine similarity clamped to ``[-1, 1]``.

    Examples:
        >>> round(cosine(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])), 4)
        1.0
    """
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).clamp(-1, 1))


def fit_probes(
    x: torch.Tensor, y: torch.Tensor, l2: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit the logistic and mass-mean probes of one site.

    Args:
        x: The training tokens' activations at the site.
        y: Their labels.
        l2: The logistic penalty on standardised features.

    Returns:
        The logistic probe's weights and bias, and the mass-mean direction.

    Examples:
        >>> x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
        >>> y = torch.tensor([False, False, True, True])
        >>> w, b, d = fit_probes(x, y, 1e-3)
        >>> bool(d[0] > 0 and w[0] > 0)
        True
    """
    w, b = fit_logistic(x, y, l2)
    return w, b, mass_mean(x, y)


def site_probes(
    site: str,
    train: torch.Tensor,
    train_y: torch.Tensor,
    test: torch.Tensor,
    test_y: torch.Tensor,
    pole_direction: torch.Tensor,
    fitted: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    draws: Draws = (),
) -> SiteProbes:
    """Score one site's fitted probes, and compare them with the pole.

    ``fitted`` is ``(w, b, d)`` from :func:`fit_probes` on the training tokens.

    Args:
        site: Name of the probed activation site (for example, ``"residual"``).
        train: Training activations ``[n_train, d]``.
        train_y: Training boolean labels ``[n_train]``.
        test: Held-out activations ``[n_test, d]``.
        test_y: Held-out boolean labels ``[n_test]``.
        pole_direction: Reference vector ``[d]`` representing the audited pole.
        fitted: Fitted ``(weights, bias, mass_mean_dir)`` tuple from :func:`fit_probes`.
        draws: Bootstrap resamples of the held-out tokens; empty for no intervals.

    Returns:
        :class:`SiteProbes` summarizing held-out scores and pole alignment cosines.

    Examples:
        >>> x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
        >>> y = torch.tensor([False, False, True, True])
        >>> res = site_probes("residual", x, y, x, y, torch.tensor([1.0]), fit_probes(x, y, 1e-3))
        >>> res.logistic.auroc
        1.0
    """
    w, b, d = fitted
    return SiteProbes(
        site=site,
        width=train.shape[1],
        logistic=held_out_score(train @ w + b, train_y, test @ w + b, test_y, draws),
        mass_mean=held_out_score(train @ d, train_y, test @ d, test_y, draws),
        logistic_cosine=cosine(w, pole_direction),
        mass_mean_cosine=cosine(d, pole_direction),
    )


def separation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each column's |class-mean difference| in units of its standard deviation.

    Args:
        x: Activation matrix ``[n, d]``.
        y: Boolean class labels ``[n]``.

    Returns:
        Standardised absolute class-mean separation ``[d]`` for each column.

    Examples:
        >>> x = torch.tensor([[0.0, 1.0], [0.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
        >>> y = torch.tensor([False, False, True, True])
        >>> sep = separation(x, y)
        >>> bool(sep[0] > sep[1])
        True
    """
    _, std = standardiser(x)
    return mass_mean(x, y).abs() / std


def sparse_curve(
    train: torch.Tensor,
    train_y: torch.Tensor,
    test: torch.Tensor,
    test_y: torch.Tensor,
    neuron: int,
    l2: float,
    ks: Iterable[int] = SPARSE_KS,
    draws: Draws = (),
) -> tuple[list[SparsePoint], int]:
    """k-sparse probes, and the audited neuron's rank by separation (1 = best).

    Args:
        train: Training hidden activations ``[n_train, d_mlp]``.
        train_y: Training boolean labels ``[n_train]``.
        test: Held-out hidden activations ``[n_test, d_mlp]``.
        test_y: Held-out boolean labels ``[n_test]``.
        neuron: Index of the audited neuron in ``train``.
        l2: L2 penalty weight for each k-sparse logistic probe.
        ks: Increasing neuron counts ``k`` evaluated along the sparsity curve.
        draws: Bootstrap resamples of the held-out tokens; empty for no intervals.

    Returns:
        Tuple ``(points, rank)`` with one :class:`SparsePoint` per valid ``k`` and the
        1-based separation rank of ``neuron``.

    Examples:
        >>> x = torch.tensor([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        >>> y = torch.tensor([False, False, True, True])
        >>> pts, rank = sparse_curve(x, y, x, y, neuron=0, l2=1e-3, ks=(1, 2))
        >>> rank, len(pts)
        (1, 2)
    """
    order = separation(train, train_y).argsort(descending=True)
    rank = int((order == neuron).nonzero()[0, 0]) + 1
    points = []
    for k in ks:
        if k > train.shape[1]:
            break
        cols = order[:k]
        w, b = fit_logistic(train[:, cols], train_y, l2)
        points.append(
            SparsePoint(
                k=k,
                score=held_out_score(
                    train[:, cols] @ w + b, train_y, test[:, cols] @ w + b, test_y, draws
                ),
                includes_neuron=rank <= k,
            )
        )
    return points, rank


def neurons_needed(points: Sequence[SparsePoint], dense: SiteProbes) -> int | None:
    """Return the smallest k within the margin of the better dense probe on the hidden layer.

    The better of the two, because a logistic probe's threshold can transfer worse across
    sources than a mass-mean's.

    Args:
        points: Ordered k-sparse probe results from :func:`sparse_curve`.
        dense: Dense hidden-layer probe results to match within :data:`NEEDED_MARGIN`.

    Returns:
        Smallest ``k`` matching the dense probe within :data:`NEEDED_MARGIN`, or ``None``.

    Examples:
        >>> s = ProbeScore(balanced_accuracy=0.9, auroc=0.95)
        >>> dense = SiteProbes(
        ...     site="mlp_hidden", width=4, logistic=s, mass_mean=s,
        ...     logistic_cosine=0.5, mass_mean_cosine=0.5,
        ... )
        >>> neurons_needed([SparsePoint(k=2, score=s, includes_neuron=True)], dense)
        2
    """
    best = max(dense.logistic.balanced_accuracy, dense.mass_mean.balanced_accuracy)
    for p in points:
        if p.score.balanced_accuracy >= best - NEEDED_MARGIN:
            return p.k
    return None
