"""Attribution patching: a first-order approximation of activation patching.

Take every neuron in the requested layers. The effect of patching its clean activation
into the corrupted run is approximated as follows:

    (a_clean - a_corrupted) * d metric / d a  |_corrupted

This needs one clean forward pass and one corrupted forward + backward pass, not one
forward pass per neuron. Use it to triage candidates, then confirm
with exact patching in :mod:`openinterpretability.harness.patching.patcher`.

With ``method="relp"``, the backward pass is RelP's
(:mod:`openinterpretability.harness.patching.relp`):
the nonlinearities act as fixed linear maps in the gradient.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Literal

import torch

from openinterpretability.core.exceptions import ShapeMismatchError
from openinterpretability.core.schemas import Pole
from openinterpretability.harness.hooks import Inputs, NeuronHookRunner, isolate_pole
from openinterpretability.harness.patching.patcher import Metric, Positions, token_logit_metric
from openinterpretability.harness.patching.relp import relp_backward

Method = Literal["gradient", "relp"]


def attribution_patching(
    runner: NeuronHookRunner,
    clean: Inputs,
    corrupted: Inputs,
    layers: Sequence[int],
    *,
    metric: Metric | None = None,
    pole: Pole | None = None,
    positions: Positions = "all",  # pragma: no mutate, equivalent: any other is "all"
    method: Method = "gradient",  # pragma: no mutate, equivalent: any other is "gradient"
) -> dict[int, torch.Tensor]:
    """Estimated metric change per neuron, ``{layer: tensor[d_mlp]}``.

    With ``pole`` set, only that pole's activation difference is attributed. The
    default metric is the logit of the clean run's top-1 final-position token.

    Args:
        runner: Hook runner wrapping the model under test.
        clean: Clean input prompts or pre-encoded batch.
        corrupted: Corrupted input prompts or pre-encoded batch.
        layers: Layer indices whose MLP neurons are attributed.
        metric: Scalar metric on output logits, or ``None`` for the clean top-1 final logit.
        pole: Pole to isolate before differencing, or ``None`` for signed activations.
        positions: Token positions to attribute (``"all"`` or ``"last"``).
        method: ``"gradient"`` for the plain gradient, or ``"relp"`` for RelP's gradient.
            RelP needs the Llama layout (Llama, Qwen, Mistral). On another model,
            :func:`~openinterpretability.harness.patching.relp.relp_backward` raises
            ``ArchitectureNotSupportedError``.

    Returns:
        Mapping from layer index to a 1D CPU attribution tensor of shape ``[d_mlp]``.

    Raises:
        ShapeMismatchError: When ``positions`` is ``"all"`` and clean and corrupted shapes differ.
    """
    clean_logits, clean_cache = runner.run_with_cache(clean, layers)
    if metric is None:
        metric = token_logit_metric(int(clean_logits[0, -1].argmax()))

    ordered, grads = _corrupted_grads(runner, corrupted, layers, metric, method)
    scores: dict[int, torch.Tensor] = {}
    for layer, corrupt_act, grad in zip(
        layers,
        ordered,
        grads,
        strict=True,  # pragma: no mutate, equivalent: same lengths
    ):
        clean_act, corrupt_act = clean_cache[layer], corrupt_act.detach()
        if positions == "last":
            clean_act, corrupt_act, grad = clean_act[:, -1:], corrupt_act[:, -1:], grad[:, -1:]
        elif clean_act.shape != corrupt_act.shape:
            raise ShapeMismatchError(
                f"clean {tuple(clean_act.shape)} vs corrupted {tuple(corrupt_act.shape)}; "
                "use positions='last' or align the prompts."
            )
        if pole is not None:
            clean_act, corrupt_act = isolate_pole(clean_act, pole), isolate_pole(corrupt_act, pole)
        scores[layer] = ((clean_act - corrupt_act) * grad).sum(dim=(0, 1)).detach().cpu()
    return scores


def _ensure_grad(_module, _args, output: torch.Tensor) -> torch.Tensor:
    """Ensure the embedding output requires grad so MLP gradients flow.

    Args:
        _module: Embedding module that produced ``output`` (unused).
        _args: Positional inputs passed to ``_module`` (unused).
        output: Embedding tensor returned by the forward pass.
    """
    # Frozen weights mean nothing upstream requires grad; make the embedding
    # output a fresh leaf so the graph through the MLPs is recorded.
    return output if output.requires_grad else output.detach().requires_grad_(True)


def _corrupted_grads(
    runner: NeuronHookRunner,
    corrupted: Inputs,
    layers,
    metric: Metric,
    method: Method = "gradient",  # pragma: no mutate, equivalent: any other is "gradient"
):
    """Each layer's MLP activations on ``corrupted`` and the metric's gradient there.

    Args:
        runner: Hook runner wrapping the model under test.
        corrupted: Corrupted input prompts or pre-encoded batch.
        layers: Layer indices whose activations and gradients are captured.
        metric: Scalar metric differentiated with respect to layer activations.
        method: ``"gradient"`` for the plain gradient, or ``"relp"`` for RelP's gradient.
    """
    captured: dict[int, torch.Tensor] = {}

    def capture(layer: int):
        """Build a forward hook that stores activations for ``layer``.

        Args:
            layer: Layer index to record into ``captured``.
        """

        def hook(act: torch.Tensor) -> None:
            """Store ``act`` under the bound layer index.

            Args:
                act: Layer MLP activation tensor from the corrupted pass.
            """
            captured[layer] = act

        return hook

    encoded = runner.encode(corrupted)
    # Remove the embedding hook in finally so a failed forward pass never leaves it attached.
    relp = relp_backward(runner) if method == "relp" else nullcontext()
    embed_handle = runner.model.get_input_embeddings().register_forward_hook(_ensure_grad)
    try:
        with relp, torch.enable_grad(), runner.hooks({layer: capture(layer) for layer in layers}):
            value = metric(runner.forward(encoded))
            ordered = [captured[layer] for layer in layers]
            grads = torch.autograd.grad(value, ordered)
    finally:
        embed_handle.remove()
    return ordered, grads


def top_attributed_neurons(
    scores: dict[int, torch.Tensor], k: int = 10
) -> list[tuple[int, int, float]]:
    """Flatten attribution scores to ``(layer, neuron_idx, score)`` sorted by |score|.

    Args:
        scores: Per-layer attribution tensors from :func:`attribution_patching`.
        k: Maximum number of neurons to return.

    Returns:
        Up to ``k`` ``(layer, neuron_idx, score)`` tuples sorted by descending ``|score|``.

    Examples:
        >>> top_attributed_neurons({0: torch.tensor([0.25, -0.75]), 1: torch.tensor([0.5])}, k=2)
        [(0, 1, -0.75), (1, 0, 0.5)]
    """
    flat: list[tuple[int, int, float]] = []
    for layer, vec in scores.items():
        for idx in vec.abs().topk(min(k, vec.numel())).indices.tolist():
            flat.append((layer, idx, float(vec[idx])))
    return sorted(flat, key=lambda t: abs(t[2]), reverse=True)[:k]
