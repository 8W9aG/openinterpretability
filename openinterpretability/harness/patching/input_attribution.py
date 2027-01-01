"""Input attribution: which context tokens drive a neuron pole at its peak.

Take each top example and the pole's *signed* activation at the peak token. It is
positive for the positive pole and negated for the negative pole. So larger is more
active, and the gradient is non-zero below the clamp. Integrated gradients (Sundararajan
et al., 2017) over the input token embeddings attribute it to every token up to the peak:

    attr_i = (x_i − b) · (1/m) Σ_k ∂f/∂x_i |_{b + α_k (x − b)},   α_k = (k + ½)/m

Here b is the embedding of one reference token (the pad token) at every position but the
first. The first token stays as it is. Most of the model's attention rests on it (the
attention sink), so replacing it moves the whole path off-distribution. On Qwen2.5-0.5B,
the integral then fails to converge. It credits the first few tokens of a window with
much of the activation, but replacing any one of them doesn't remove it. A peak on the
first token is attributed to it alone. For a pole with a first-token floor
(``skip_first``, protocol 0.8), the peak is over the other tokens. Position embeddings,
where a model has them, are left alone. By completeness the attributions sum to
f(x) − f(b), and each is reported as a share of that gap.

The path integral is linear in each token's contribution. So a second check replaces
one token at a time with the reference token, and measures again. It checks the peak
itself, the few tokens before it, and the most attributed tokens. Tokens after the peak
cannot affect it (attention is causal). So each example is cut at its peak, and every
forward pass stops at the audited layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext, suppress

import torch

from openinterpretability.core.analysis.attribution import (
    AttributedToken,
    ContextExample,
    InputAttribution,
)
from openinterpretability.core.schemas import ActivatingExample, Pole
from openinterpretability.harness.attention_kernels import exact_attention_grads
from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward
from openinterpretability.harness.patching.input_attribution_helpers import (  # noqa: F401 - re-exported
    DISTANCE_BANDS,
    _agreement,
    _band_shares,
    _distance_shares,
    _Settings,
    _settings,
    baseline_token_id,
    reference,
)
from openinterpretability.harness.runtime.memory import is_streamed, recompute_below, stream_rows

EmbedEdit = Callable[[torch.Tensor], torch.Tensor | None]

# Padded tokens per backward pass of integrated gradients. Rows are independent, so batching
# does not change the attribution. MAX_ATTRIBUTION_TOKENS caps unwindowed sequence length (#8214).
ATTRIBUTION_BATCH_TOKENS = 4096
MAX_ATTRIBUTION_TOKENS = 512


def _autocast(runner: NeuronHookRunner):
    """Return fp16 autocast on non-streamed GPU/MPS float32 models, else a no-op context.

    Args:
        runner: Active model hook runner.

    Returns:
        Context manager enabling float16 autocast on GPU/MPS float32 models.
    """
    if (
        runner.device.type in ("mps", "cuda")
        and not is_streamed(runner.model)
        and runner.model.dtype == torch.float32
    ):
        return torch.autocast(device_type=runner.device.type, dtype=torch.float16)
    return nullcontext()


def _pole_values(
    runner: NeuronHookRunner,
    ids: torch.Tensor,
    layer: int,
    neuron_idx: int,
    pole: Pole,
    edit: EmbedEdit,
) -> torch.Tensor:
    """Signed pole activation ``[batch, seq]`` with the token embeddings edited by ``edit``.

    The forward pass stops at ``layer``'s MLP: later layers can't change it.

    Args:
        runner: Active model hook runner.
        ids: Input token ids ``[batch, seq]``.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) to orient the activation toward.
        edit: Hook callback applied to the input token embedding tensor.
    """
    captured: list[torch.Tensor] = []

    def capture(act: torch.Tensor) -> None:
        """Record the target neuron slice and abort the forward pass at ``layer``.

        Args:
            act: MLP intermediate activations ``[batch, seq, d_mlp]``.
        """
        captured.append(act[..., neuron_idx])
        raise _StopForward

    embed = runner.model.get_input_embeddings()
    handle = embed.register_forward_hook(lambda _module, _args, out: edit(out))
    try:
        with suppress(_StopForward), runner.hooks({layer: capture}):
            runner.forward({"input_ids": ids})
    finally:
        # Remove the embedding hook even when _StopForward aborts the forward pass early.
        handle.remove()
    value = captured[-1].float()
    return value if pole == "positive" else -value


def integrated_gradients(
    runner: NeuronHookRunner,
    ids: torch.Tensor,
    layer: int,
    neuron_idx: int,
    pole: Pole,
    baseline: torch.Tensor,
    *,
    steps: int = 16,
    batch_size: int = 8,
    keep_first: bool = True,
    alphas: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attribution ``[seq]`` of the last token's signed pole activation, one row ``ids``.

    With ``keep_first`` the first token is not interpolated and gets no attribution. When
    ``alphas`` is given, evaluates the mean gradient over those exact interpolation weights.

    Args:
        runner: Active model hook runner.
        ids: Single-row input token ids ``[1, seq]`` ending at the peak token.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) being attributed.
        baseline: Reference token embedding vector ``[d]``.
        steps: Number of midpoint interpolation steps when ``alphas`` is ``None``.
        batch_size: Maximum interpolation points evaluated per backward pass.
        keep_first: Whether to keep position 0 fixed instead of interpolating it.
        alphas: Optional 1-D tensor of explicit interpolation weights in ``[0, 1]``.

    Returns:
        Float32 tensor ``[seq]`` attributing the last token's signed pole activation to each
        input position.
    """
    grid = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps if alphas is None else alphas
    grad_sum: torch.Tensor | None = None
    diff: torch.Tensor | None = None  # pragma: no mutate, equivalent: set in loop
    for chunk in grid.split(batch_size):
        points: list[torch.Tensor] = []

        def interpolate(out: torch.Tensor, chunk=chunk, points=points) -> torch.Tensor:
            """Build interpolated embedding points along ``chunk`` that track gradients.

            Args:
                out: Clean input token embeddings ``[len(chunk), seq, d]``.
                chunk: Interpolation weights for this backward batch.
                points: List collecting the leaf interpolated tensor for ``autograd.grad``.
            """
            nonlocal diff
            x = out.detach()
            base = reference(x, baseline, keep_first)
            alpha = chunk.to(x.device, x.dtype)[:, None, None]
            point = (base + alpha * (x - base)).requires_grad_(True)
            diff = (x[0] - base[0]).float()
            points.append(point)
            return point

        # A streamed model recomputes layers in ``autograd.grad``, so the kernel's block
        # holds the backward pass too (#8777).
        with (
            torch.enable_grad(),
            exact_attention_grads(runner.device),
            recompute_below(runner, layer),
            _autocast(runner),
        ):
            rows = ids.expand(len(chunk), -1)
            values = _pole_values(runner, rows, layer, neuron_idx, pole, interpolate)[:, -1]
            (grad,) = torch.autograd.grad(values.sum(), points[-1])
        part = grad.float().sum(0)
        grad_sum = part if grad_sum is None else grad_sum + part
    assert grad_sum is not None and diff is not None  # noqa: S101  (for the type checker)
    return (grad_sum / len(grid) * diff).sum(-1)  # pragma: no mutate, equivalent: diff is 2D


@torch.no_grad()
def ablate_positions(
    runner: NeuronHookRunner,
    ids: torch.Tensor,
    layer: int,
    neuron_idx: int,
    pole: Pole,
    baseline: torch.Tensor,
    positions: Sequence[int],
    *,
    batch_size: int = 8,
) -> torch.Tensor:
    """The last token's signed pole activation with each of ``positions`` replaced alone.

    Args:
        runner: Active model hook runner.
        ids: Single-row input token ids ``[1, seq]`` ending at the peak token.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) being measured.
        baseline: Reference token embedding vector ``[d]`` substituted at each position.
        positions: Token indices to replace one at a time.
        batch_size: Maximum single-position ablations evaluated per forward batch.

    Returns:
        Float32 tensor ``[len(positions)]`` of peak signed pole activations after each ablation.
    """
    out: list[torch.Tensor] = []
    for start in range(0, len(positions), batch_size):
        chunk = torch.tensor(positions[start : start + batch_size])

        def replace(emb: torch.Tensor, chunk=chunk) -> torch.Tensor:
            """Replace one token position per batch row in ``emb`` with ``baseline``.

            Args:
                emb: Clean input token embeddings ``[len(chunk), seq, d]``.
                chunk: Token position indices to overwrite in each row.
            """
            emb = emb.clone()
            emb[torch.arange(len(chunk)), chunk.to(emb.device)] = baseline.to(emb.dtype)
            return emb

        rows = ids.expand(len(chunk), -1)
        out.append(_pole_values(runner, rows, layer, neuron_idx, pole, replace)[:, -1])
    return torch.cat(out)


def _eval_grid(
    runner, ids, args, baseline, alphas: torch.Tensor, rows: int, keep_first: bool
) -> torch.Tensor:
    """Evaluate mean integrated gradients on ``alphas`` and return a CPU tensor.

    Args:
        runner: Active model hook runner.
        ids: Input token IDs ``[1, seq]``.
        args: Tuple ``(layer, neuron_idx, pole)``.
        baseline: Baseline embedding vector.
        alphas: 1-D tensor of interpolation weights in ``[0, 1]``.
        rows: Interpolation rows per backward pass.
        keep_first: Whether to leave position 0 uninterpolated.

    Returns:
        CPU attribution vector ``[seq]`` averaged over ``alphas``.
    """
    return integrated_gradients(
        runner,
        ids,
        *args,
        baseline,
        steps=len(alphas),
        batch_size=rows,
        keep_first=keep_first,
        alphas=alphas,
    ).cpu()


def _converged_attribution(
    runner, ids, args, baseline, gap: float, settings: _Settings
) -> tuple[torch.Tensor, int]:
    """Return the attribution as shares of ``gap``, and the steps that it took.

    Uses nested trapezoidal refinement so doubling ``steps`` up to ``settings.max_steps``
    reuses every already-computed gradient instead of re-evaluating the whole grid (#8214).

    Args:
        runner: Active model hook runner.
        ids: Single-row input token ids ``[1, seq]`` cut at the peak token.
        args: Tuple ``(layer, neuron_idx, pole)`` identifying the target pole.
        baseline: Reference token embedding vector ``[d]``.
        gap: Difference between peak activation and reference activation.
        settings: Step, tolerance, and batch-size options for refinement.
    """
    steps, max_steps, tolerance = settings.steps, settings.max_steps, settings.tolerance
    keep_first = ids.shape[1] > 1
    rows = max(1, min(settings.batch_size, ATTRIBUTION_BATCH_TOKENS // ids.shape[1]))
    rows = stream_rows(runner, ids.shape[1], rows, logits=False)  # more when streamed
    if steps * 2 > max_steps:
        attr = integrated_gradients(
            runner, ids, *args, baseline, steps=steps, batch_size=rows, keep_first=keep_first
        ).cpu()
        return attr / gap, steps
    # Reuse endpoint and interior gradients across doublings: 2n adds only n new odd midpoints.
    end = _eval_grid(runner, ids, args, baseline, torch.tensor([0.0, 1.0]), rows, keep_first)
    interior = (
        _eval_grid(
            runner,
            ids,
            args,
            baseline,
            torch.arange(
                1, steps, dtype=torch.float32
            )  # pragma: no mutate, equivalent: division promotes int arange to float32
            / steps,
            rows,
            keep_first,
        )
        * (steps - 1)
        if steps > 1
        else torch.zeros_like(end)
    )
    while True:
        attr = (end + interior) / (steps * gap)
        if abs(float(attr.sum()) - 1.0) <= tolerance or steps * 2 > max_steps:
            return attr, steps
        steps *= 2
        odd = torch.arange(1, steps, 2, dtype=torch.float32) / steps
        interior = interior + _eval_grid(runner, ids, args, baseline, odd, rows, keep_first) * len(
            odd
        )


def input_attribution(
    runner: NeuronHookRunner,
    examples: Sequence[ActivatingExample],
    layer: int,
    neuron_idx: int,
    pole: Pole,
    *,
    n_examples: int = 5,
    steps: int = 8,
    max_steps: int = 32,
    tolerance: float = 0.1,
    top_k: int = 5,
    near: int = 4,
    batch_size: int = 8,
    skip_first: bool = False,
) -> InputAttribution:
    """Integrated gradients at the peak of the first ``n_examples`` top examples.

    Each example starts at ``steps`` integration steps and doubles them, up to
    ``max_steps``, until the attribution sums to within ``tolerance`` of the gap. Only
    examples that get there count towards the distance shares and the agreement. Each
    example keeps its ``top_k`` most attributed tokens; the ablation check covers those,
    the peak and the ``near`` tokens before it.

    Args:
        runner: Active model hook runner with a tokenizer.
        examples: Top activating examples to attribute.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) being attributed.
        n_examples: Maximum leading examples from ``examples`` to attribute.
        steps: Initial integrated-gradients step count per example.
        max_steps: Upper limit when doubling integration steps for completeness.
        tolerance: Maximum allowed completeness error for an example to converge.
        top_k: Number of most-attributed tokens stored per example.
        near: Number of tokens immediately before the peak checked by ablation.
        batch_size: Maximum interpolation or ablation rows evaluated per batch.
        skip_first: Whether to ignore position 0 when selecting the peak token.

    Returns:
        :class:`InputAttribution` holding per-example token attributions, distance shares, and
        ablation agreement.

    Raises:
        ValueError: When ``runner`` has no tokenizer.
    """
    from labinacan.progress import Progress

    if runner.tokenizer is None:
        raise ValueError("input_attribution requires a tokenizer")
    base_id = baseline_token_id(runner.tokenizer)
    baseline = runner.model.get_input_embeddings().weight[base_id].detach()
    args = (layer, neuron_idx, pole)
    settings = _settings(steps, max_steps, tolerance, top_k, near, batch_size, skip_first)
    results: list[ContextExample] = []
    band_shares: list[list[float]] = []
    distances: list[float] = []
    checked_attr: list[float] = []
    checked_effect: list[float] = []
    chosen = examples[:n_examples]
    progress = Progress("examples attributed", len(chosen))
    for n, example in enumerate(chosen):
        found = _attribute_example(runner, n, example, args, baseline, settings)
        progress.step()  # a line once a minute at most: a slow run looks alive
        if found is None:
            continue
        result, converged = found
        results.append(result)
        if converged is not None:
            attrs, effects, shares, mean_distance = converged
            checked_attr += attrs
            checked_effect += effects
            band_shares.append(shares)
            distances.append(mean_distance)
    agreement = _agreement(checked_attr, checked_effect)
    return InputAttribution(
        baseline_token=runner.tokenizer.decode([base_id]),
        tolerance=tolerance,
        examples=results,
        distances=_band_shares(band_shares),
        mean_distance=round(sum(distances) / len(distances), 2) if distances else None,
        ablation_agreement=round(agreement, 4) if agreement is not None else None,
    )


def _attribute_example(runner, n: int, example, args, baseline, settings: _Settings):
    """Attribute one example, and return its ContextExample and the numbers for the shares.

    If it converged, the numbers are its checked attributions, ablation effects,
    distance-band shares and mean distance. ``None`` if there is no gap.

    Args:
        runner: Active model hook runner with a tokenizer.
        n: Zero-based index of ``example`` within the attributed slice.
        example: Activating example to attribute at its peak token.
        args: Tuple ``(layer, neuron_idx, pole)`` identifying the target pole.
        baseline: Reference token embedding vector ``[d]``.
        settings: Step, tolerance, top-k, near-window, and batch-size options.
    """
    ids, values, peak, gap = _peak_gap(runner, example, args, baseline, settings.skip_first)
    if gap <= 1e-6:
        return None  # the reference input activates the pole as much: nothing to attribute
    tolerance = settings.tolerance
    attr, used = _converged_attribution(runner, ids, args, baseline, gap, settings)
    error = abs(float(attr.sum()) - 1.0)
    top = attr.abs().topk(min(settings.top_k, len(attr))).indices.tolist()
    checked = sorted(set(top) | set(range(max(0, peak - settings.near), peak + 1)))
    ablated = ablate_positions(
        runner, ids, *args, baseline, checked, batch_size=settings.batch_size
    )
    effect = dict(zip(checked, ((float(values[peak]) - ablated.cpu()) / gap).tolist(), strict=True))
    converged = None
    if error <= tolerance:
        shares, mean_distance = _distance_shares(attr)
        attrs = [float(attr[i]) for i in checked]
        converged = (attrs, [effect[i] for i in checked], shares, mean_distance)
    tokenizer, token_ids = runner.tokenizer, ids[0].tolist()
    result = ContextExample(
        example=n,
        peak_token=tokenizer.decode([token_ids[peak]]),
        tokens=peak + 1,
        steps=used,
        converged=error <= tolerance,
        completeness_error=round(error, 4),
        top=[
            AttributedToken(
                offset=i - peak,
                token=tokenizer.decode([token_ids[i]]),
                attribution=round(float(attr[i]), 4),
                ablation_effect=round(effect[i], 4),
            )
            for i in top
        ],
    )
    return result, converged


def _peak_gap(runner, example, args, baseline, skip_first: bool):
    """Return the example cut at its peak, its pole values, the peak, and the gap.

    The gap is between the peak and the reference input's activation there.

    Args:
        runner: Active model hook runner.
        example: Activating example whose text is encoded and sliced at its peak.
        args: Tuple ``(layer, neuron_idx, pole)`` identifying the target pole.
        baseline: Reference token embedding vector ``[d]``.
        skip_first: Whether to ignore position 0 when finding the peak token.
    """
    ids = runner.encode(example.text)["input_ids"][:1]
    with torch.no_grad():
        values = _pole_values(runner, ids, *args, lambda _out: None)[0]
        start = int(skip_first and len(values) > 1)
        peak = start + int(values[start:].argmax())
        ids = ids[:, : peak + 1]
        if ids.shape[1] > MAX_ATTRIBUTION_TOKENS:
            # Keep the attention sink (token 0) and the trailing window ending at the peak.
            ids = torch.cat([ids[:, :1], ids[:, -(MAX_ATTRIBUTION_TOKENS - 1) :]], dim=1)
            values = _pole_values(runner, ids, *args, lambda _out: None)[0]
            peak = ids.shape[1] - 1
        empty = _pole_values(
            runner, ids, *args, lambda out, keep=peak > 0: reference(out, baseline, keep)
        )
    return ids, values, peak, float(values[peak] - empty[0, -1])
