"""Jacobian lens readings of a neuron pole's output direction.

The Jacobian lens is from Gurnee et al., 2026, "Verbalizable Representations Form a
Global Workspace in Language Models" (arXiv:2607.15495). It decodes a layer-ℓ residual
vector h as follows:

    lens(h) = softmax(W_U · norm(J_ℓ h)),   J_ℓ = E[∂h_final,t' / ∂h_ℓ,t]

The average is over source positions t, every later position t' ≥ t, and a corpus of
prompts. The logit lens is the special case J_ℓ = I. The two agree in late layers and
diverge earlier, where the logit lens is unreliable.

For one neuron we only need J_ℓ w for its output direction w, not the full matrix.
Add ε·w to the residual at *every* position. To first order, this changes the final
residual at t' by Σ_{t ≤ t'} J_{t,t'} w. (The causal mask stops later positions acting on
earlier ones.) Sum that over t', and divide by the number of (t, t') pairs. This gives
the paper's average from one perturbed pass per sign (central differences).

The average includes pairs where t' > t contributes nothing. So its overall scale
shrinks with context length: at the last layer it is I · 2/(seq+1). Every reading
we take (top-k ranking, cosine, kurtosis) is scale-invariant.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress

import torch
from torch import nn

from openinterpretability.core.schemas import Pole, VocabularyLens
from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward
from openinterpretability.harness.runtime.memory import is_streamed, stream_rows

_CACHE_KWARGS = ("past_key_values", "past_key_value", "layer_past")


def _final_residual_module(runner: NeuronHookRunner) -> nn.Module:
    """The module whose input is the final residual stream (pre final norm).

    Args:
        runner: Active model hook runner.
    """
    return runner.final_norm() or runner.model.get_output_embeddings()


def _final_residual(
    runner: NeuronHookRunner, module: nn.Module, encoded: dict, layer: int, shift: torch.Tensor
) -> torch.Tensor:
    """Final residual stream [b, seq, d] with ``shift`` added after ``layer``'s MLP.

    The pass stops at the final norm, so it skips the logits, which nothing here reads.

    Args:
        runner: Active model hook runner.
        module: Final norm or unembedding module whose input holds the final residual stream.
        encoded: Tokenized input batch mapping passed to the model.
        layer: Zero-based transformer layer whose MLP output receives ``shift``.
        shift: Perturbation vector added to every token position after ``layer``'s MLP.
    """
    captured: list[torch.Tensor] = []

    def capture(_module, args) -> None:
        """Clone the incoming final residual stream and abort before logits.

        Args:
            _module: Hooked final norm or output embedding module.
            args: Positional inputs whose first element is the final residual stream.
        """
        captured.append(args[0].detach().float())
        raise _StopForward

    handle = module.register_forward_pre_hook(capture)
    try:
        with suppress(_StopForward):
            runner.run_with_interventions(
                encoded, output_interventions={layer: lambda out: out + shift.to(out.dtype)}
            )
    finally:
        # Remove the pre-hook even when _StopForward aborts before the logits layer.
        handle.remove()
    return captured[-1]


def _can_share_prefix(runner: NeuronHookRunner, layer: int) -> bool:
    """Whether ``layer``'s MLP writes straight to the next block's residual without post-MLP norm.

    Args:
        runner: Active model hook runner.
        layer: Zero-based MLP layer index.

    Returns:
        True when layers ``0..layer`` can be computed once and reused for both perturbations.
    """
    return not is_streamed(runner.model) and not hasattr(
        runner.layers[layer], "post_feedforward_layernorm"
    )


def _clear_cache(value):
    """Replace Hugging Face KV-cache objects with ``None`` so replays never share mutable state.

    Args:
        value: Positional or keyword argument captured from a decoder block call.

    Returns:
        ``None`` when ``value`` is a KV-cache object, otherwise ``value`` unchanged.
    """
    return None if hasattr(value, "get_seq_length") else value


def _clean_block_inputs(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Strip mutable KV caches and disable caching in captured decoder-block inputs.

    Args:
        args: Positional arguments entering the first suffix decoder block.
        kwargs: Keyword arguments entering the first suffix decoder block.

    Returns:
        Tuple ``(tail_args, clean_kwargs)`` safe to pass to both plus and minus suffix replays.
    """
    tail_args = tuple(_clear_cache(a) for a in args[1:])
    clean_kwargs = {
        k: (False if k == "use_cache" else None if k in _CACHE_KWARGS else _clear_cache(v))
        for k, v in kwargs.items()
    }
    return tail_args, clean_kwargs


def _replay_suffix(
    rest: Sequence[nn.Module],
    h_in: torch.Tensor,
    shift: torch.Tensor,
    tail_args: tuple,
    kwargs: dict,
) -> torch.Tensor:
    """Run ``rest`` decoder blocks starting from ``h_in + shift``.

    Args:
        rest: Decoder blocks strictly after the perturbed layer.
        h_in: Clean residual stream entering ``rest[0]``.
        shift: Perturbation vector added to every position of ``h_in``.
        tail_args: Extra positional arguments after ``hidden_states``.
        kwargs: Cleaned keyword arguments for each decoder block.

    Returns:
        Final residual stream ``[b, seq, d]`` in float32.
    """
    h_cur = h_in + shift.to(h_in.dtype)
    has_pos = "hidden_states" not in kwargs
    for blk in rest:
        out = (
            blk(h_cur, *tail_args, **kwargs)
            if has_pos
            else blk(**{**kwargs, "hidden_states": h_cur})
        )
        h_cur = out[0] if isinstance(out, tuple) else out
    return h_cur.detach().float()


def _suffix_delta(
    runner: NeuronHookRunner, encoded: dict, layer: int, direction: torch.Tensor, step: float
) -> torch.Tensor:
    """Run layers ``0..layer`` once, then replay ``layer+1..N-1`` for ``±step * direction``.

    Args:
        runner: Active model hook runner.
        encoded: Tokenized batch dictionary.
        layer: Perturbed MLP layer index.
        direction: Unit or scaled output direction vector on ``runner.device``.
        step: Central-difference step size.

    Returns:
        Central-difference final residual derivative ``[b, seq, d]`` in float32.
    """
    rest = runner.layers[layer + 1 :]
    cap: list[tuple[tuple, dict]] = []

    def grab(_module, args, kwargs) -> None:
        """Capture decoder-block inputs and abort the prefix pass.

        Args:
            _module: First suffix decoder block.
            args: Positional inputs to the block.
            kwargs: Keyword inputs to the block.
        """
        cap.append((args, kwargs))
        raise _StopForward

    handle = rest[0].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        with suppress(_StopForward):
            runner.forward(encoded)
    finally:
        handle.remove()
    raw_args, raw_kwargs = cap[-1]
    tail_args, clean_kwargs = _clean_block_inputs(raw_args, raw_kwargs)
    h_in = raw_args[0] if raw_args else raw_kwargs["hidden_states"]
    # Replay only the suffix blocks for both signs so layers 0..layer run once per batch.
    plus = _replay_suffix(rest, h_in, step * direction, tail_args, clean_kwargs)
    minus = _replay_suffix(rest, h_in, -step * direction, tail_args, clean_kwargs)
    return (plus - minus) / (2 * step)


@torch.no_grad()
def transported_direction(
    runner: NeuronHookRunner,
    prompts: Sequence[str] | torch.Tensor,
    layer: int,
    direction: torch.Tensor,
    *,
    eps: float = 1e-2,
    batch_size: int = 8,
) -> torch.Tensor:
    """Estimate J_ℓ · direction, where ℓ is the residual stream just after ``layer``'s MLP.

    Args:
        runner: Active model hook runner.
        prompts: Text prompts or token-id tensor used to average the Jacobian transport.
        layer: Zero-based transformer layer after whose MLP ``direction`` is injected.
        direction: Residual-stream vector written at ``layer`` to transport forward.
        eps: Perturbation norm used for central-difference estimation.
        batch_size: Maximum prompts evaluated per batch when ``prompts`` are strings.

    Returns:
        Float32 residual-stream vector estimating ``J_ℓ · direction`` on ``runner.device``.
    """
    module = _final_residual_module(runner)
    direction = direction.to(runner.device, torch.float32)
    step = eps / max(float(direction.norm()), 1e-12)
    total = torch.zeros(direction.shape, dtype=torch.float64)  # on the CPU: MPS has no float64
    pairs = 0
    if not isinstance(prompts, torch.Tensor):
        if is_streamed(runner.model):
            longest = runner.encode(list(prompts))["input_ids"].shape[1]
            batch_size = stream_rows(runner, longest, batch_size, logits=False)
        # Sort by character length so batches minimize padding without changing the average.
        ordered = sorted(prompts, key=len)
        batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    else:
        batches = [prompts]
    share_prefix = _can_share_prefix(runner, layer)
    last_layer = layer == len(runner.layers) - 1
    for batch in batches:
        encoded = runner.encode(batch)
        mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool()
        if share_prefix and last_layer:
            # At the last layer with no post-MLP norm, J_L = I so every token shifts by direction.
            total += direction.cpu().double() * int(mask.sum())
        elif share_prefix:
            delta = _suffix_delta(runner, encoded, layer, direction, step)
            total += delta[mask].cpu().double().sum(0)
        else:
            plus = _final_residual(runner, module, encoded, layer, step * direction)
            minus = _final_residual(runner, module, encoded, layer, -step * direction)
            delta = (plus - minus) / (2 * step)  # [b, seq, d]
            total += delta[mask].cpu().double().sum(0)
        lengths = mask.sum(1)
        pairs += int((lengths * (lengths + 1) // 2).sum())
    return (total / max(pairs, 1)).float().to(runner.device)


def _through_final_norm(runner: NeuronHookRunner, vector: torch.Tensor) -> torch.Tensor:
    """Apply the part of the final norm that affects a direction.

    That is centring for LayerNorm, and the gain. The bias is a constant offset,
    unrelated to the direction, so it is dropped.

    Args:
        runner: Active model hook runner providing the final normalisation layer.
        vector: Residual-stream direction vector to project through the final norm.
    """
    norm = runner.final_norm()
    v = vector.float()
    if isinstance(norm, nn.LayerNorm):
        v = v - v.mean()
    weight = getattr(norm, "weight", None)
    return v * weight.detach().float() if weight is not None else v


def _decode(runner: NeuronHookRunner, vector: torch.Tensor, k: int):
    """Project ``vector`` into vocabulary logits and return top/bottom ``k`` stats.

    Args:
        runner: Active model hook runner providing the unembedding weights.
        vector: Residual-stream direction vector to decode.
        k: Number of promoted and suppressed token ids to return.
    """
    unembed = runner.model.get_output_embeddings().weight.detach().float()
    scores = unembed @ _through_final_norm(runner, vector).to(unembed.device)
    z = (scores - scores.mean()) / scores.std().clamp(min=1e-12)
    top = scores.topk(k).indices.tolist()
    bottom = (-scores).topk(k).indices.tolist()
    return top, bottom, float((z**4).mean()), _rounded(z[top]), _rounded(z[bottom])


def _rounded(values: torch.Tensor) -> list[float]:
    """Round each scalar value in ``values`` to 4 decimal places.

    Args:
        values: 1-D tensor of z-scores to serialize.
    """
    return [round(float(v), 4) for v in values]


def vocabulary_lens(
    runner: NeuronHookRunner,
    prompts: Sequence[str],
    layer: int,
    neuron_idx: int,
    pole: Pole,
    *,
    k: int = 10,
) -> VocabularyLens:
    """Read the pole's output direction through both the logit lens and the Jacobian lens.

    Args:
        runner: Active model hook runner.
        prompts: Corpus prompts used to average the Jacobian transport.
        layer: Zero-based transformer layer containing the neuron.
        neuron_idx: Coordinate of the MLP neuron within ``layer``.
        pole: Sign side (``"positive"`` or ``"negative"``) setting the direction sign.
        k: Number of top promoted and suppressed vocabulary tokens per lens.

    Returns:
        :class:`VocabularyLens` comparing the pole's logit-lens and Jacobian-lens tokens.
    """
    direction = runner.neuron_output_direction(layer, neuron_idx).float()
    if pole == "negative":
        direction = -direction
    written = runner.neuron_write_direction(layer, neuron_idx).float()
    if pole == "negative":
        written = -written
    return direction_lens(runner, prompts, layer, direction, k=k, written=written)


def direction_lens(
    runner: NeuronHookRunner,
    prompts: Sequence[str],
    layer: int,
    direction: torch.Tensor,
    *,
    k: int = 10,
    written: torch.Tensor | None = None,
) -> VocabularyLens:
    """Read any vector written after ``layer``'s MLP through both lenses.

    The vector is a pole's output direction, or a dictionary latent's decoder row.

    Args:
        runner: Active model hook runner.
        prompts: Corpus prompts used to average the Jacobian transport.
        layer: Zero-based transformer layer after whose MLP ``direction`` is written.
        direction: Residual-stream direction vector to decode with both lenses.
        k: Number of top promoted and suppressed vocabulary tokens per lens.
        written: What ``direction`` becomes in the residual stream, for the logit lens. A
            post-MLP norm's gain makes the two differ. ``None`` when they are the same.

    Returns:
        :class:`VocabularyLens` comparing logit-lens and Jacobian-lens promoted tokens,
        suppressed tokens, overlap, cosine, and kurtosis.
    """
    direction = direction.float()
    transported = transported_direction(runner, prompts, layer, direction)
    written = direction if written is None else written.float()

    def words(ids: list[int]) -> list[str]:
        """Decode vocabulary token ids into strings, falling back to stringified ids.

        Args:
            ids: Vocabulary token indices to format.
        """
        tok = runner.tokenizer
        return [tok.decode([i]) if tok is not None else str(i) for i in ids]

    # Decode both raw and transported vectors identically so overlap and kurtosis compare directly.
    logit_top, logit_bottom, logit_kurt, logit_top_z, logit_bottom_z = _decode(runner, written, k)
    jac_top, jac_bottom, jac_kurt, jac_top_z, jac_bottom_z = _decode(runner, transported, k)
    cosine = torch.nn.functional.cosine_similarity(
        written.to(transported.device), transported, dim=0
    )
    return VocabularyLens(
        logit_promoted=words(logit_top),
        logit_suppressed=words(logit_bottom),
        jacobian_promoted=words(jac_top),
        jacobian_suppressed=words(jac_bottom),
        logit_promoted_z=logit_top_z,
        logit_suppressed_z=logit_bottom_z,
        jacobian_promoted_z=jac_top_z,
        jacobian_suppressed_z=jac_bottom_z,
        overlap=round(len(set(logit_top) & set(jac_top)) / k, 4),
        direction_cosine=round(max(-1.0, min(1.0, float(cosine))), 6),
        logit_kurtosis=round(logit_kurt, 4),
        jacobian_kurtosis=round(jac_kurt, 4),
        prompts=len(prompts),
    )
