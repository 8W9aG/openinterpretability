"""AlphaEdit's update at one layer, for the edit sequences of ``rome_sequence`` (#6987).

AlphaEdit (Fang et al., 2025) projects each update onto the null space of the keys to keep.
So the update leaves their outputs alone. This module holds the single-layer form.
:func:`null_projector` gives the projector P. :func:`alphaedit_update` gives the update of
one fact as a rank-one ``(Λ, u)``, like ROME's.
"""

from __future__ import annotations

import torch

# AlphaEdit's null space: the eigendirections of C below this eigenvalue, the authors' default.
NULL_THRESHOLD = 1e-2
# AlphaEdit's ridge λ on the update (the authors' L2 hyperparameter). With λ = 1 a lone edit
# at layer 2 wrote only about 75% of its residual at k* (k*ᵀPk* ≈ 3), and the first edits failed.
ALPHA_L2 = 0.1


def null_projector(cov: torch.Tensor, threshold: float = NULL_THRESHOLD) -> torch.Tensor:
    """AlphaEdit's P: the projector onto the eigendirections of C below ``threshold``.

    Fang et al. (2025) project each update onto the null space of the preserved keys K₀,
    so that ΔK₀ ≈ 0. Here C stands for K₀K₀ᵀ / n, as in the authors' code.

    Args:
        cov: The second moment C of the hidden activations, ``[hidden, hidden]``.
        threshold: The largest eigenvalue that counts as null.

    Returns:
        P, ``[hidden, hidden]``, on the device of ``cov``.

    Examples:
        >>> p = null_projector(torch.diag(torch.tensor([1.0, 0.001, 0.0])))
        >>> p.diagonal().tolist()
        [0.0, 1.0, 1.0]
    """
    values, vectors = torch.linalg.eigh(cov.cpu().double())
    kept = vectors[:, values < threshold]
    return (kept @ kept.T).float().to(cov.device)


def alphaedit_update(weight, bias, proj, gram, key, value,
                     l2: float = ALPHA_L2) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """AlphaEdit's update for one fact, as a rank-one ``(Λ, u)``.

    The authors' code solves ``(P(K_pK_pᵀ + k₁k₁ᵀ) + λI) X = P k₁ rᵀ`` and adds ``Xᵀ``.
    Here r = v* − Wk₁ − b, and K_p holds the keys of the earlier edits. With one key, X is
    ``(A⁻¹Pk₁) rᵀ``, so the update is ``r uᵀ`` with ``u = A⁻¹Pk₁``.

    Args:
        weight: The output matrix W, ``[d_model, hidden]``, as the earlier edits left it.
        bias: Its bias b, ``[d_model]``.
        proj: P, from :func:`null_projector`.
        gram: K_pK_pᵀ of the earlier edits' keys, ``[hidden, hidden]``.
        key: k₁, ``[hidden]``.
        value: v*, ``[d_model]``.
        l2: λ.

    Returns:
        Λ = r, ``[d_model]``, and u, ``[hidden]``.

    Examples:
        >>> w, b = torch.zeros(2, 3), torch.zeros(2)
        >>> k, v = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([2.0, 0.0])
        >>> lam, u = alphaedit_update(w, b, torch.eye(3), torch.zeros(3, 3), k, v, l2=1.0)
        >>> (torch.outer(lam, u) @ k).tolist()  # half of r, because λ = k₁ᵀk₁
        [1.0, 0.0]
    """
    resid = value - weight @ key - bias
    system = proj @ (gram + torch.outer(key, key))
    system = system + l2 * torch.eye(len(key), dtype=key.dtype, device=key.device)
    return resid, torch.linalg.solve(system, proj @ key)
