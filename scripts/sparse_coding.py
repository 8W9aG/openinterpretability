"""Frozen-decoder non-negative LASSO sparse coding (FISTA) for transcoders (#15542).

Solves ``min_{z >= 0} 0.5 ||z W_dec - r||_2^2 + lam ||z||_1`` on a frozen decoder.
Standard transcoders fit ``r = y - b_dec``. Skip transcoders fit
``r = y - x W_skip - b_dec``. Layers with ``||W_dec||_2^2 <= 20`` use fixed-step FISTA.
Other layers use backtracking FISTA with linear residual extrapolation.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any

import torch

from openinterpretability.core.schemas import DictionaryProfile, FeatureIdentifier
from openinterpretability.harness.dictionaries import Dictionary
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner, _StopForward
from openinterpretability.harness.sites import dictionary_io

CALIBRATION_STEPS = 12
FISTA_STEPS = 80
FISTA_BATCH = 512
BACKTRACK_THRESHOLD = 20.0  # layers above this global Lipschitz use backtracking


def sparse_target(dictionary: Dictionary, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Return the residual target ``y - b_dec`` (less ``x @ W_skip`` for skip transcoders).

    Args:
        dictionary: Loaded transcoder dictionary for one layer.
        x: Input activations ``[..., d_in]`` at the dictionary's input site.
        out: MLP output activations ``[..., d_out]`` at the dictionary's output site.

    Returns:
        Float32 target tensor on the decoder's device.

    Examples:
        >>> d = Dictionary(
        ...     torch.eye(2), torch.zeros(2), torch.eye(2), torch.tensor([1.0, 0.0]),
        ...     None, "relu", False, w_skip=torch.eye(2),
        ... )
        >>> sparse_target(d, torch.tensor([[2.0, 1.0]]), torch.tensor([[5.0, 3.0]])).tolist()
        [[2.0, 2.0]]
    """
    device = dictionary.w_dec.device
    target = out.float().to(device) - dictionary.b_dec
    if dictionary.w_skip is not None:
        target = target - x.float().to(device) @ dictionary.w_skip
    return target


def spectral_lipschitz(w_dec: torch.Tensor) -> float:
    """Return ``||W_dec||_2^2`` from the largest eigenvalue of ``W_dec.T @ W_dec``.

    Args:
        w_dec: Decoder weight matrix ``[n_features, d_out]``.

    Returns:
        Positive global Lipschitz constant of ``0.5 ||z W_dec - r||_2^2``.

    Examples:
        >>> round(spectral_lipschitz(2.0 * torch.eye(2)), 4)
        4.0
    """
    gram = (w_dec.T @ w_dec).detach().cpu().float()
    return max(float(torch.linalg.eigvalsh(gram)[-1]), 1e-8)


def _fixed_fista(
    target: torch.Tensor,
    w_dec: torch.Tensor,
    wt: torch.Tensor,
    step: float,
    lam: float,
    steps: int,
) -> torch.Tensor:
    """Run fixed-step cold-start non-negative FISTA.

    Args:
        target: Target matrix ``[tokens, d_out]``.
        w_dec: Decoder weights ``[n_features, d_out]``.
        wt: Transposed contiguous decoder weights ``[d_out, n_features]``.
        step: Gradient step size ``1 / L``.
        lam: Non-negative L1 penalty weight.
        steps: Number of FISTA iterations.
    """
    z = torch.zeros(target.shape[0], w_dec.shape[0], device=target.device, dtype=torch.float32)
    y = torch.zeros_like(z)
    t = 1.0
    for _ in range(steps):
        resid = y @ w_dec
        resid.sub_(target)
        z_next = resid @ wt
        z_next.add_(lam).mul_(-step).add_(y).relu_()
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_next
        y.copy_(z_next).add_(z_next, alpha=beta).sub_(z, alpha=beta)
        z, t = z_next, t_next
    return z


def _backtrack_step(
    y: torch.Tensor,
    grad: torch.Tensor,
    fy: float,
    target: torch.Tensor,
    w_dec: torch.Tensor,
    lam: float,
    lip: float,
    max_lip: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Find an acceptable local Lipschitz constant and return ``(z_next, r_next, lip)``.

    Args:
        y: Extrapolated iterate ``[tokens, n_features]``.
        grad: Smooth gradient at ``y`` with shape ``[tokens, n_features]``.
        fy: Smooth objective value ``0.5 ||r_y||_F^2`` at ``y``.
        target: Target matrix ``[tokens, d_out]``.
        w_dec: Decoder weights ``[n_features, d_out]``.
        lam: Non-negative L1 penalty weight.
        lip: Current local Lipschitz estimate.
        max_lip: Exact global Lipschitz constant guaranteeing termination.
    """
    tol = 1e-4 * max(1.0, fy)
    while True:
        z_next = torch.relu(y - (1.0 / lip) * (grad + lam))
        r_next = z_next @ w_dec - target
        if lip >= max_lip:
            return z_next, r_next, max_lip
        diff = z_next - y
        fz = 0.5 * float((r_next * r_next).sum())
        quad = fy + float((grad * diff).sum()) + 0.5 * lip * float((diff * diff).sum())
        if fz <= quad + tol:
            return z_next, r_next, lip
        lip = min(max_lip, lip * 2.0)


def _backtracking_fista(
    target: torch.Tensor,
    w_dec: torch.Tensor,
    wt: torch.Tensor,
    max_lip: float,
    lam: float,
    steps: int,
) -> torch.Tensor:
    """Run backtracking cold-start non-negative FISTA with linear residual extrapolation.

    Args:
        target: Target matrix ``[tokens, d_out]``.
        w_dec: Decoder weights ``[n_features, d_out]``.
        wt: Transposed contiguous decoder weights ``[d_out, n_features]``.
        max_lip: Exact global Lipschitz constant capping backtracking growth.
        lam: Non-negative L1 penalty weight.
        steps: Number of FISTA iterations.
    """
    z = torch.zeros(target.shape[0], w_dec.shape[0], device=target.device, dtype=torch.float32)
    r_z = -target
    y = z.clone()
    r_y = r_z.clone()
    t = 1.0
    min_lip = min(max_lip, 10.0)
    lip = min(max_lip, 40.0)
    for _ in range(steps):
        fy = 0.5 * float((r_y * r_y).sum())
        grad = r_y @ wt
        z_next, r_next, lip = _backtrack_step(y, grad, fy, target, w_dec, lam, lip, max_lip)
        # Allow the local Lipschitz estimate to shrink once the active support is sparse.
        lip = max(min_lip, lip * 0.85)
        # Adaptive restart (O'Donoghue & Candes): drop momentum when it opposes descent.
        if float(((y - z_next) * (z_next - z)).sum()) > 0.0:
            t_next, y, r_y = 1.0, z_next.clone(), r_next.clone()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            y = z_next + beta * (z_next - z)
            r_y = r_next + beta * (r_next - r_z)
        z, r_z, t = z_next, r_next, t_next
    return z


@dataclass(frozen=True)
class SparseCodeSolver:
    """Frozen-decoder FISTA solver for one layer's dictionary."""

    dictionary: Dictionary
    wt: torch.Tensor
    lipschitz: float
    lam: float
    steps: int
    use_backtracking: bool

    @classmethod
    def for_dictionary(
        cls, dictionary: Dictionary, lam: float, steps: int = FISTA_STEPS
    ) -> SparseCodeSolver:
        """Build a solver for ``dictionary`` with penalty ``lam``.

        Args:
            dictionary: Loaded layer dictionary.
            lam: L1 penalty weight.
            steps: Number of FISTA iterations.

        Returns:
            Configured :class:`SparseCodeSolver`.
        """
        lip = spectral_lipschitz(dictionary.w_dec)
        return cls(
            dictionary=dictionary,
            wt=dictionary.w_dec.T.contiguous(),
            lipschitz=lip,
            lam=lam,
            steps=steps,
            use_backtracking=lip > BACKTRACK_THRESHOLD,
        )

    @torch.no_grad()
    def encode(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Return sparse codes ``[..., n_features]`` for ``(x, out)``.

        Args:
            x: Input activations ``[..., d_in]`` at the dictionary input site.
            out: Output activations ``[..., d_out]`` at the dictionary output site.

        Returns:
            Non-negative sparse codes matching ``x.shape[:-1] + (n_features,)``.
        """
        target = sparse_target(self.dictionary, x, out)
        lead = target.shape[:-1]
        flat = target.reshape(-1, target.shape[-1])
        chunks = [
            self._solve_chunk(flat[start : start + FISTA_BATCH])
            for start in range(0, flat.shape[0], FISTA_BATCH)
        ]
        n = self.dictionary.n_features
        codes = torch.cat(chunks, dim=0) if chunks else flat.new_zeros((0, n))
        return codes.reshape(*lead, n)

    def _solve_chunk(self, target: torch.Tensor) -> torch.Tensor:
        """Solve non-negative LASSO for one flat token batch.

        Args:
            target: Target matrix ``[tokens, d_out]``.
        """
        if self.use_backtracking:
            return _backtracking_fista(
                target, self.dictionary.w_dec, self.wt, self.lipschitz, self.lam, self.steps
            )
        return _fixed_fista(
            target, self.dictionary.w_dec, self.wt, 1.0 / self.lipschitz, self.lam, self.steps
        )


def explained_variance(
    dictionary: Dictionary, x: torch.Tensor, out: torch.Tensor, acts: torch.Tensor
) -> float:
    """Return the fraction of variance of ``out`` explained by ``acts`` (plus skip path).

    Args:
        dictionary: Layer dictionary.
        x: Input activations ``[tokens, d_in]``.
        out: Target MLP output activations ``[tokens, d_out]``.
        acts: Latent codes ``[tokens, n_features]``.

    Returns:
        Explained variance ratio ``1 - MSE / Var(out)``.

    Examples:
        >>> d = Dictionary(
        ...     torch.eye(2), torch.zeros(2), torch.eye(2), torch.zeros(2), None, "relu", False
        ... )
        >>> y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        >>> round(explained_variance(d, y, y, y), 4)
        1.0
    """
    target = out.float().to(dictionary.w_dec.device)
    recon = dictionary.reconstruct(x, acts)
    var = float(((target - target.mean(0, keepdim=True)) ** 2).sum())
    if var <= 0.0:
        return 0.0
    return 1.0 - float(((recon - target) ** 2).sum()) / var


@torch.no_grad()
def calibrate_lambda(
    dictionary: Dictionary,
    x_cal: torch.Tensor,
    out_cal: torch.Tensor,
    steps: int = FISTA_STEPS,
    iterations: int = CALIBRATION_STEPS,
) -> tuple[SparseCodeSolver, dict[str, Any]]:
    """Binary-search ``lam`` so FISTA matches the encoder's mean L0 on ``(x_cal, out_cal)``.

    Args:
        dictionary: Loaded layer dictionary.
        x_cal: Calibration input activations ``[tokens, d_in]``.
        out_cal: Calibration output activations ``[tokens, d_out]``.
        steps: Number of FISTA iterations per solve.
        iterations: Number of binary-search steps.

    Returns:
        Tuple ``(solver, stats)`` with the calibrated solver and calibration metrics.
    """
    enc_acts = dictionary.encode(x_cal)
    target_l0 = float((enc_acts > 0).float().sum(-1).mean())
    enc_ev = explained_variance(dictionary, x_cal, out_cal, enc_acts)
    target = sparse_target(dictionary, x_cal, out_cal)
    wt = dictionary.w_dec.T.contiguous()
    lo, hi = 0.0, max(float((target @ wt).max()), 1e-6)
    # Mean L0 decreases monotonically with lam, so binary search matches the encoder's L0.
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        probe = SparseCodeSolver.for_dictionary(dictionary, mid, steps)
        l0 = float((probe.encode(x_cal, out_cal) > 0).float().sum(-1).mean())
        if l0 > target_l0:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    solver = SparseCodeSolver.for_dictionary(dictionary, lam, steps)
    codes = solver.encode(x_cal, out_cal)
    stats = {
        "lam": round(lam, 6),
        "lipschitz": round(solver.lipschitz, 4),
        "backtracking": solver.use_backtracking,
        "fista_steps": steps,
        "calibration_tokens": int(x_cal.shape[0]),
        "encoder_l0": round(target_l0, 4),
        "sparse_l0": round(float((codes > 0).float().sum(-1).mean()), 4),
        "encoder_ev": round(enc_ev, 6),
        "sparse_ev": round(explained_variance(dictionary, x_cal, out_cal, codes), 6),
    }
    return solver, stats


@dataclass(frozen=True)
class SparseCodeUnit:
    """A dictionary latent whose strength and ablation come from a :class:`SparseCodeSolver`."""

    ident: FeatureIdentifier
    profile: DictionaryProfile
    solver: SparseCodeSolver
    skip_first: bool = False

    def strengths(self, runner: NeuronHookRunner, inputs: Inputs) -> torch.Tensor:
        """Per-token sparse-code activation ``[batch, seq]``.

        Args:
            runner: Model runner evaluating ``inputs``.
            inputs: Prompt text, sequence of texts, or tokenized batch.

        Returns:
            Non-negative sparse code activations for ``self.ident.feature_idx``.
        """
        x, out = dictionary_io(runner, inputs, self.ident.layer, self.profile.input_site)
        return self.solver.encode(x, out)[..., self.ident.feature_idx]

    def ablation(self, runner: NeuronHookRunner) -> dict[str, Mapping[int, Any]]:  # noqa: ARG002
        """``run_with_interventions`` keyword arguments that remove the sparse latent's write.

        Args:
            runner: Unused model runner, accepted for the shared unit interface.

        Returns:
            Keyword-argument mapping with ``"dictionary_interventions"`` keyed by the layer.
        """
        f = self.ident.feature_idx
        direction = self.solver.dictionary.w_dec[f]

        def ablate(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            """Subtract this sparse latent's decoder write from the site output.

            Args:
                x: Dictionary input activations.
                out: Site output activations to adjust.
            """
            code = self.solver.encode(x, out)[..., f]
            write = code.unsqueeze(-1) * direction
            return out - write.to(out.dtype)

        return {"dictionary_interventions": {self.ident.layer: (self.profile.input_site, ablate)}}


def multi_layer_io(
    runner: NeuronHookRunner, inputs, layer_sites: Mapping[int, str]
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Capture ``(x, out)`` for every layer in ``layer_sites`` in one partial forward pass.

    Args:
        runner: Loaded model runner.
        inputs: Tokenized batch dictionary.
        layer_sites: Mapping from layer index to dictionary input site.
    """
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    last = max(layer_sites)
    interventions = {}
    for layer, site in layer_sites.items():

        def _capture(x: torch.Tensor, out: torch.Tensor, *, _layer: int = layer) -> None:
            """Store detached ``(x, out)`` and stop after the last requested layer.

            Args:
                x: Dictionary input tensor.
                out: MLP output tensor.
                _layer: Layer index bound to this hook.
            """
            captured[_layer] = (x.detach().clone(), out.detach().clone())
            # Stop the forward pass once the deepest requested layer has been captured.
            if _layer == last:
                raise _StopForward

        interventions[layer] = (site, _capture)
    with suppress(_StopForward):
        runner.run_with_interventions(inputs, dictionary_interventions=interventions)
    return captured


@contextmanager
def patch_submission_unit(solver: SparseCodeSolver) -> Iterator[None]:
    """Temporarily route ``submission_unit`` in ``review_measurements`` to ``SparseCodeUnit``.

    Args:
        solver: Calibrated sparse-code solver for the current layer.
    """
    import openinterpretability.agents.review_measurements as rm

    original = rm.submission_unit

    def _sparse_unit(submission):
        """Build a :class:`SparseCodeUnit` for ``submission``.

        Args:
            submission: Audit submission being evaluated.
        """
        floor = bool(getattr(submission, "first_token_floor", None))
        return SparseCodeUnit(submission.identifier, submission.dictionary_profile, solver, floor)

    rm.submission_unit = _sparse_unit
    try:
        yield
    finally:
        rm.submission_unit = original


@contextmanager
def skip_causal_readouts() -> Iterator[None]:
    """Skip ungated causal readouts during probe re-evaluation for speed."""
    import openinterpretability.agents.reviewer as reviewer

    original = reviewer.causal_readouts
    reviewer.causal_readouts = lambda *_a, **_kw: (None, None)
    try:
        yield
    finally:
        reviewer.causal_readouts = original
