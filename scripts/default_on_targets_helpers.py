"""Scoring, bootstrap, and next-token decoding helpers for ``scripts/default_on_targets.py``."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_decode import explained, random_negative_side, ridge
from default_on_poles import batched, read_mlp_inputs, read_pre_activations

NEXT_TOKEN_CLASSES = 200
NULL_DRAWS = 3
NULL_SEED_STEP = 1000  # the first draw's seed is the layer, as in default_on_decode.py
BOOTSTRAPS = 100
BOOTSTRAP_SEED = 0


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Return the area under the ROC curve, with tied scores at their mean rank.

    Args:
        scores: Predicted scores for each row.
        labels: Binary target labels for each row.

    Returns:
        ROC AUC in ``[0, 1]``, or ``nan`` when one class is empty.
    """
    positive = labels.bool()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    _, inverse, counts = scores.unique(return_inverse=True, return_counts=True)
    ranks = (counts.cumsum(0).double() - (counts.double() - 1) / 2)[inverse]
    return ((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def token_lookup(tokens: torch.Tensor, y: torch.Tensor, tokens_test: torch.Tensor) -> torch.Tensor:
    """Return each test token's mean target in the fit rows, shrunk by one row to the mean.

    A token that the fit rows don't have gets the mean of all fit rows.

    Args:
        tokens: Fit-row token IDs.
        y: Fit-row target matrix, ``[rows, targets]``.
        tokens_test: Test-row token IDs to look up.

    Returns:
        Shrunk per-token lookup predictions for ``tokens_test``.
    """
    vocab = int(max(tokens.max(), tokens_test.max())) + 1
    totals = torch.zeros(vocab, y.shape[1]).index_add_(0, tokens, y)
    counts = tokens.bincount(minlength=vocab).unsqueeze(1)
    return ((totals + y.mean(0)) / (counts + 1))[tokens_test]


def read_sides(runner, fit, test, layer: int, keep_fit=None, keep_test=None) -> dict:
    """Return each side's activations on fit and test rows, with the rows that ``keep`` marks.

    Args:
        runner: Loaded model runner.
        fit: Fit-split token ID windows.
        test: Test-split token ID windows.
        layer: Transformer layer index to read.
        keep_fit: Optional boolean mask selecting fit-split token rows.
        keep_test: Optional boolean mask selecting test-split token rows.

    Returns:
        Mapping from side or null name to ``(fit_features, test_features)``.
    """
    gelu = torch.nn.functional.gelu
    h = read_pre_activations(runner, fit, [layer])[layer]
    h_test = read_pre_activations(runner, test, [layer])[layer]
    x = read_mlp_inputs(runner, fit, layer).float()
    x_test = read_mlp_inputs(runner, test, layer).float()
    if keep_fit is not None:
        h, x, h_test, x_test = h[keep_fit], x[keep_fit], h_test[keep_test], x_test[keep_test]
    a, b = gelu(h), gelu(h_test)
    sides = {
        "negative": (a.clamp(max=0), b.clamp(max=0)),
        "positive": (a.clamp(min=0), b.clamp(min=0)),
        "both": (a, b),
    }
    for draw in range(NULL_DRAWS):
        seed = layer + draw * NULL_SEED_STEP
        sides[f"null_{draw}"] = random_negative_side(h, x, x_test, seed)
    return sides


def mirrored_negative_side(h: torch.Tensor, h_test: torch.Tensor):
    """Return the negative side of each neuron's own direction, turned round (#3195).

    The feature is ``gelu(2 * median - h).clamp(max=0)``, with the fit rows' median. It is
    the random null's form with ``-h`` as its input. So each feature keeps its neuron's
    median and SD, and its low tail is where ``h`` is high.

    Args:
        h: The pre-activations on the fit rows, ``[rows, neurons]``.
        h_test: The pre-activations on the test rows.

    Returns:
        Pair of mirrored negative-side features on fit and test rows.
    """
    gelu, median = torch.nn.functional.gelu, h.median(0).values
    return gelu(2 * median - h).clamp(max=0), gelu(2 * median - h_test).clamp(max=0)


def mirror_row(runner, split, targets: NextTokenTargets, layer: int) -> dict:
    """Return how well the negative side, its mirror and the null predict the distribution.

    Args:
        runner: GPT-2 small.
        split: The corpus sample's fit and test windows.
        targets: The model's next-token distribution on them.
        layer: The layer whose sides are read.

    Returns:
        Result dictionary with distribution scores and bootstrap intervals.
    """
    sides = read_sides(runner, split.fit, split.test, layer)
    h = read_pre_activations(runner, split.fit, [layer])[layer]
    h_test = read_pre_activations(runner, split.test, [layer])[layer]
    sides["mirror"] = mirrored_negative_side(h, h_test)
    floor = token_lookup(targets.tokens_fit, targets.y_fit, targets.tokens_test)
    row = {"part": "targets_next_token_mirror", "layer": layer}
    keep = ("negative", "positive", "mirror", *(f"null_{d}" for d in range(NULL_DRAWS)))
    predictions = {name: ridge(sides[name][0], targets.y_fit, sides[name][1]) for name in keep}
    for name, prediction in predictions.items():
        row[name] = _distribution_scores(prediction, targets.y_test, floor)

    def lead(side: str, over: str):
        """The bootstrap metric: ``side``'s R^2 minus ``over``'s.

        Args:
            side: The arm that leads.
            over: The arm that it is measured against.
        """

        def metric(rows: torch.Tensor) -> float:
            """The lead on the test rows ``rows``.

            Args:
                rows: One bootstrap draw of the test rows.
            """
            target = targets.y_test[rows, :-1]
            base = explained(predictions[over][rows, :-1], target)
            return explained(predictions[side][rows, :-1], target) - base

        return metric

    for side, over in (("negative", "mirror"), ("mirror", "null_0"), ("negative", "null_0")):
        row[f"{side}_minus_{over}_interval"] = bootstrap_interval(lead(side, over),
                                                                 targets.groups_test)  # fmt: skip
    return row


def resample_groups(groups: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Return row indices for one bootstrap draw of whole groups, with replacement.

    Args:
        groups: Group ID for each test row.
        generator: Random generator for bootstrap sampling.

    Returns:
        Integer tensor of sampled test-row indices.
    """
    names, inverse = groups.unique(return_inverse=True)
    order = inverse.argsort()
    starts = torch.cat([torch.tensor([0]), inverse.bincount().cumsum(0)])
    picks = torch.randint(len(names), (len(names),), generator=generator).tolist()
    return torch.cat([order[starts[g] : starts[g + 1]] for g in picks])


def bootstrap_interval(metric, groups: torch.Tensor) -> list[float]:
    """Return the 95% interval of ``metric(rows)`` over bootstrap draws of ``groups``.

    Args:
        metric: Callable mapping sampled row indices to a scalar score.
        groups: Group ID for each test row.

    Returns:
        Two-element ``[low, high]`` 95% bootstrap interval.
    """
    generator = torch.Generator().manual_seed(BOOTSTRAP_SEED)
    values = [metric(resample_groups(groups, generator)) for _ in range(BOOTSTRAPS)]
    low, high = torch.tensor(values).quantile(torch.tensor([0.025, 0.975])).tolist()
    return [low, high]


@dataclass
class NextTokenTargets:
    """The model's next-token distribution on fit and test rows, and the rows' tokens."""

    y_fit: torch.Tensor  # [rows, classes + 1]: log-probabilities, then entropy
    y_test: torch.Tensor
    tokens_fit: torch.Tensor
    tokens_test: torch.Tensor
    groups_test: torch.Tensor


@torch.no_grad()
def distribution_rows(runner, ids: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """Return log-probabilities of ``classes`` and the entropy, first tokens left out.

    Args:
        runner: Loaded model runner.
        ids: Windowed token IDs, ``[windows, seq]``.
        classes: Token IDs of the top target classes.

    Returns:
        Tensor of top-class log-probabilities and distribution entropy.
    """
    rows = []
    for batch in batched(ids):
        logits = runner.forward({"input_ids": batch.to(runner.device)})[:, 1:].float().cpu()
        log_probs = logits.log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1, keepdim=True)
        rows.append(torch.cat([log_probs[..., classes], entropy], -1).reshape(-1, len(classes) + 1))
    return torch.cat(rows)


def next_token_targets(runner, split) -> NextTokenTargets:
    """Return the distribution targets of ``split``.

    Args:
        runner: Loaded model runner.
        split: Corpus sample with fit and test windows.

    Returns:
        Populated :class:`NextTokenTargets` for ``split``.
    """
    classes = split.fit.reshape(-1).bincount().topk(NEXT_TOKEN_CLASSES).indices
    seq = split.test.shape[1] - 1
    return NextTokenTargets(
        distribution_rows(runner, split.fit, classes),
        distribution_rows(runner, split.test, classes),
        split.fit[:, 1:].reshape(-1),
        split.test[:, 1:].reshape(-1),
        split.test_docs.repeat_interleave(seq),
    )


def _distribution_scores(prediction: torch.Tensor, target: torch.Tensor, floor) -> dict:
    """Return a prediction's scores. ``floor`` is the lookup baseline's prediction.

    Args:
        prediction: Predicted log-probabilities and entropy on test rows.
        target: Ground-truth log-probabilities and entropy on test rows.
        floor: Token-lookup baseline predictions on test rows.
    """
    error = (target[:, :-1] - prediction[:, :-1]).square().sum()
    floor_error = (target[:, :-1] - floor[:, :-1]).square().sum()
    top = prediction[:, :-1].argmax(1) == target[:, :-1].argmax(1)
    return {
        "log_prob_r2": explained(prediction[:, :-1], target[:, :-1]),
        "entropy_r2": explained(prediction[:, -1:], target[:, -1:]),
        "top_agreement": top.float().mean().item(),
        "error_left_after_lookup": (error / floor_error).item(),
    }


def next_token_row(runner, split, targets: NextTokenTargets, layer: int) -> dict:
    """Return how well each side predicts the model's next-token distribution.

    Args:
        runner: Loaded model runner.
        split: Corpus sample with fit and test windows.
        targets: Precomputed next-token distribution targets.
        layer: Transformer layer index to decode from.

    Returns:
        Result dictionary with per-side scores and bootstrap intervals.
    """
    sides = read_sides(runner, split.fit, split.test, layer)
    floor = token_lookup(targets.tokens_fit, targets.y_fit, targets.tokens_test)
    row = {"part": "targets_next_token", "layer": layer}
    row["token_lookup"] = _distribution_scores(floor, targets.y_test, floor)
    predictions = {name: ridge(a, targets.y_fit, b) for name, (a, b) in sides.items()}
    for name, prediction in predictions.items():
        row[name] = _distribution_scores(prediction, targets.y_test, floor)

    def margin(side: str):
        """Return a bootstrap metric for ``side`` minus ``null_0``.

        Args:
            side: Side name whose prediction leads.
        """

        def metric(rows: torch.Tensor) -> float:
            """Return the R^2 difference on ``rows``.

            Args:
                rows: One bootstrap draw of test-row indices.
            """
            target = targets.y_test[rows, :-1]
            null = explained(predictions["null_0"][rows, :-1], target)
            return explained(predictions[side][rows, :-1], target) - null

        return metric

    # Compare each side against the first random null draw.
    for side in ("negative", "positive"):
        row[f"{side}_minus_null_interval"] = bootstrap_interval(margin(side), targets.groups_test)
    return row
