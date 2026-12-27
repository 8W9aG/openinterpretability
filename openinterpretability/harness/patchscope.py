"""Verbalise a unit's output direction with a Patchscope (Ghandeharioun et al., 2024).

Take the residual stream after layer ℓ's block, at a placeholder token of an inspection
prompt. It is replaced by the unit's output direction, scaled to a multiple of the norm
that it replaces. The model then continues greedily, and so describes the direction without
seeing a single example. A random direction injected the same way is the control: any
text the two share comes from the prompt, not the unit.

There are two inspection prompts: a few-shot "word: category" list and a definition
frame. Each is used at the unit's own layer ℓ (source layer = target layer). Each is also
used at an early layer, as SelfIE (Chen et al., 2024) does. On Qwen2.5-0.5B, the few-shot
list injected at layer 2 names the concept of several VERIFIED poles. It gives "crop",
"newspaper", "official" and "culture", where the control gives "animal", "emotion" or
"period".
Injected at their own layer, poles from layer 17 up mostly read back the control's
text. The decoding is greedy, so a reading is deterministic given the weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from openinterpretability.core.analysis.patchscope import PatchscopeReading, PatchscopeReadout
from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.units import FeatureUnit, NeuronUnit, Unit

PROMPTS = {
    "category": "banana: fruit\nhammer: tool\nviolin: music\nsenator: politics\n{x}:",
    "meaning": 'The meaning of the word "{x}" is',
}
PLACEHOLDER = "?"
SCALES = (1.0, 2.0, 4.0)
EARLY_LAYER = 2
MAX_NEW_TOKENS = 12
CONTROL_SEED = 0


def write_direction(runner: NeuronHookRunner, unit: Unit) -> torch.Tensor | None:
    """Return the vector that one unit of the unit's strength adds to the residual stream.

    That is a pole's signed ``w_out``, or a dictionary latent's decoder row. A head writes
    a subspace, not one direction, so it has none. Nor does a direction over the MLP's
    input, because the MLP between is not linear (#7022).

    Args:
        runner: Hook runner holding the model weights.
        unit: Audited unit whose residual output direction is read.

    Returns:
        Residual output vector ``[d_model]`` as float32, or ``None`` for a unit with none.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import NeuronIdentifier
        >>> vec = torch.tensor([1.0, -2.0])
        >>> runner = SimpleNamespace(neuron_output_direction=lambda layer, idx: vec)
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="negative")
        >>> write_direction(runner, NeuronUnit(ident)).tolist()
        [-1.0, 2.0]
    """
    if isinstance(unit, NeuronUnit):
        ident = unit.ident
        direction = runner.neuron_output_direction(ident.layer, ident.neuron_idx).float()
        return -direction if ident.pole == "negative" else direction
    if isinstance(unit, FeatureUnit):
        dictionary = unit.dictionary(runner)
        return None if dictionary.through else dictionary.w_dec[unit.ident.feature_idx].float()
    return None


def _prompt_ids(runner: NeuronHookRunner, template: str, placeholder: str) -> tuple[list[int], int]:
    """Token ids of ``template`` with the placeholder as exactly one token, and its index.

    Args:
        runner: Hook runner holding the tokenizer.
        template: Inspection prompt containing one ``{x}`` slot.
        placeholder: Single-token marker inserted at ``{x}``.
    """
    tok = runner.tokenizer
    before, after = template.split("{x}")
    marker = tok.encode(placeholder, add_special_tokens=False)
    if len(marker) != 1:
        raise ValueError(f"the placeholder {placeholder!r} must be one token, not {len(marker)}")
    prefix = tok.encode(before, add_special_tokens=True) if before else []
    return prefix + marker + tok.encode(after, add_special_tokens=False), len(prefix)


def _block_output(output) -> torch.Tensor:
    """Extract the hidden-state tensor from a decoder block's forward output.

    Args:
        output: Block forward output, either a tensor or a tuple whose first item is one.
    """
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def _residual_norm(runner: NeuronHookRunner, ids: list[int], layer: int, pos: int) -> float:
    """Measure the residual-stream norm after ``layer``'s block at ``pos``.

    Args:
        runner: Hook runner holding the model.
        ids: Prompt token ids for one inspection prompt.
        layer: Decoder layer index whose block output is measured.
        pos: Token position of the placeholder in ``ids``.
    """
    captured: list[float] = []

    def capture(_module, _args, output):
        """Record the residual vector norm at ``pos`` during the forward pass.

        Args:
            _module: Hooked decoder block module.
            _args: Positional arguments passed to the block.
            output: Block forward output containing the residual tensor.
        """
        captured.append(float(_block_output(output)[0, pos].float().norm()))

    # Always remove the forward hook so failed runs never leak into later passes.
    handle = runner.layers[layer].register_forward_hook(capture)
    try:
        runner.forward({"input_ids": torch.tensor([ids], device=runner.device)})
    finally:
        handle.remove()
    if not captured:
        raise ArchitectureNotSupportedError(f"layer {layer}'s block never ran as a module")
    return captured[-1]


@torch.no_grad()
def _continue(
    runner: NeuronHookRunner,
    ids: list[int],
    pos: int,
    layer: int,
    vectors: torch.Tensor,
    max_new_tokens: int,
) -> list[str]:
    """Return greedy continuations of ``ids``, one per row of ``vectors``.

    In each, the residual after ``layer``'s block at ``pos`` is replaced by that row. Each
    stops at a line break or the end-of-text token.

    Args:
        runner: Hook runner holding the model and tokenizer.
        ids: Inspection prompt token ids shared across all rows.
        pos: Placeholder token index in ``ids`` where each vector is injected.
        layer: Decoder layer index whose block output is patched.
        vectors: Replacement residual vectors ``[rows, d_model]``.
        max_new_tokens: Maximum greedy decoding steps to run.
    """
    tok = runner.tokenizer
    eos = getattr(tok, "eos_token_id", None)

    def patch(_module, _args, output):
        """Replace the residual vector at ``pos`` with ``vectors``.

        Args:
            _module: Hooked decoder block module.
            _args: Positional arguments passed to the block.
            output: Block forward output containing the residual tensor.
        """
        hidden = _block_output(output).clone()
        hidden[:, pos] = vectors.to(hidden.device, hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    seq = torch.tensor([ids] * len(vectors), device=runner.device)
    done = [False] * len(vectors)
    handle = runner.layers[layer].register_forward_hook(patch)
    try:
        for _ in range(max_new_tokens):
            nxt = runner.forward({"input_ids": seq})[:, -1].argmax(-1)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            for row, token in enumerate(nxt.tolist()):
                done[row] |= token == eos or "\n" in tok.decode([token])
            if all(done):
                break
    finally:
        handle.remove()
    texts = []
    # Trim each row at its first EOS or line break because earlier rows kept stepping.
    for row in seq[:, len(ids) :].tolist():
        if eos in row:
            row = row[: row.index(eos)]
        texts.append(tok.decode(row).split("\n")[0].strip())
    return texts


def patchscope(
    runner: NeuronHookRunner,
    layer: int,
    direction: torch.Tensor,
    *,
    prompts: Mapping[str, str] = PROMPTS,
    placeholder: str = PLACEHOLDER,
    scales: Sequence[float] = SCALES,
    early_layer: int = EARLY_LAYER,
    max_new_tokens: int = MAX_NEW_TOKENS,
    control_seed: int = CONTROL_SEED,
) -> PatchscopeReadout:
    """Read ``direction``, written after ``layer``'s MLP, through every inspection prompt.

    It is read at ``layer``, and at ``early_layer`` when that is earlier, at each scale.

    Args:
        runner: Hook runner holding the model and tokenizer.
        layer: Source layer index where ``direction`` is written.
        direction: Residual output vector ``[d_model]`` to verbalise.
        prompts: Mapping from prompt names to templates containing ``{x}``.
        placeholder: Single-token marker inserted at ``{x}``.
        scales: Norm multipliers applied to the unit and control vectors.
        early_layer: Earlier target layer also probed when below ``layer``.
        max_new_tokens: Maximum greedy tokens generated per reading.
        control_seed: Seed for the random control direction.

    Returns:
        A :class:`PatchscopeReadout` holding the unit and control continuations for each prompt,
        layer, and scale.

    Raises:
        ValueError: When ``runner.tokenizer`` is ``None``.
    """
    if runner.tokenizer is None:
        raise ValueError("a Patchscope needs a tokenizer")
    direction = direction.float().cpu()
    generator = torch.Generator().manual_seed(control_seed)
    control = torch.randn(direction.shape, generator=generator)
    units = torch.stack([direction / direction.norm(), control / control.norm()])
    readings = []
    for name, template in prompts.items():
        ids, pos = _prompt_ids(runner, template, placeholder)
        for target in sorted({min(early_layer, layer), layer}):
            norm = _residual_norm(runner, ids, target, pos)
            # Rows: the unit at each scale, then the control at each scale.
            vectors = torch.stack([units[i] * norm * s for i in (0, 1) for s in scales])
            texts = _continue(runner, ids, pos, target, vectors, max_new_tokens)
            for i, scale in enumerate(scales):
                readings.append(
                    PatchscopeReading(
                        prompt=name,
                        layer=target,
                        scale=float(scale),
                        text=texts[i],
                        control_text=texts[len(scales) + i],
                    )
                )
    return PatchscopeReadout(
        prompts=dict(prompts),
        placeholder=placeholder,
        max_new_tokens=max_new_tokens,
        control_seed=control_seed,
        readings=readings,
    )
