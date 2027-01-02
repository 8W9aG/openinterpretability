"""Keep fitted openings while closing nearby openings in the last MLP."""

import torch


def constrain(patch, target, near):
    """Project one correction per leaking neuron onto its active constraints.

    Args:
        patch: Fresh writable detector bank.
        target: All training prefixes at the last MLP.
        near: Protected development prefixes, without labels.
    """
    weight = patch["k"]
    scores = near @ weight.T + patch["b"]
    # Most neurons never fire on a protected prefix. Leave those rows alone.
    indices = (scores > 0).any(0).nonzero().flatten()
    fitted = target @ weight[indices].T + patch["b"][indices]
    for i, j in enumerate(indices):
        opening = scores[:, j] > 0
        fixed = target[fitted[:, i] > 0]
        design = torch.cat((fixed, near[opening])).double()
        error = torch.cat((target.new_zeros(len(fixed)), -0.05 - scores[opening, j]))
        # The minimum-norm solution keeps all fitted positive preactivations.
        correction = torch.linalg.lstsq(design, error.double(), driver="gelsd").solution
        weight[j] += correction.float()
    return patch
