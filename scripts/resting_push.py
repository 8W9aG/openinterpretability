"""The recorder of the push on each neuron's rest, for scripts/train_resting.py."""

from __future__ import annotations

import torch
from torch import nn


class PushRecorder:
    """Record, at each step, the push on each neuron's rest and how far the rest moves.

    The push is −dL/dh summed over the batch's tokens: the direction in which gradient
    descent moves the neuron's whole h. It is negative when descent moves the rest down.
    The weights' push is −(dL/dw)·x̄, the gradient on the neuron's input weights along the
    batch's mean input. It is |x̄|² times the push, plus a term from tokens whose input
    lines up with x̄ more or less than the mean does.
    The output's push is −dL/da for the activation's output a. On each token, the rest's
    push is the output's push times the slope of the activation. So the push is the sum of
    two terms. The slope term is the output's push times the mean slope over tokens. The
    spread term is the rest: the output's push on each token times that token's slope minus
    the mean slope. The offset is the MLP's mean output over the batch, ā·W_out + b_out. The
    recorder keeps its cosine with the gradient on b_out, which is Σδ over tokens, and the
    correlation over neurons between ā and the output's push. The movement
    is x̄·ΔW + Δb for one optimizer step, with x̄ the mean of the batch's MLP input.

    Args:
        model: A GPT-2 model whose transformer blocks provide the MLPs.
        mlps: Explicit MLP modules to track when ``model`` is not GPT-2.
        bins: Bin edges of ``h`` for splitting the spread term, or None.
    """

    def __init__(self, model, mlps: list[nn.Module] | None = None, bins=None) -> None:
        # ``mlps`` is for a model that is not a GPT-2. Each must have GPT-2's ``c_fc``,
        # ``act`` and ``c_proj``.
        self.mlps = mlps if mlps is not None else [block.mlp for block in model.transformer.h]
        self.inputs: list[torch.Tensor | None] = [None] * len(self.mlps)
        self.before: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.bins = bins
        for i, mlp in enumerate(self.mlps):
            mlp.act.record = True
            mlp.act.bins = bins
            mlp.register_forward_pre_hook(self._input_hook(i))
        self.steps = 0
        self.run_steps = 0
        self.run_down = [torch.zeros_like(m.c_fc.bias) for m in self.mlps]
        self.run_down_weights = [torch.zeros_like(m.c_fc.bias) for m in self.mlps]
        self._reset()

    def _input_hook(self, i: int):
        """Return a pre-hook that saves the batch mean MLP input for layer ``i``.

        Args:
            i: The MLP layer index.
        """

        def hook(_module, args):
            """Store the mean input across batch and sequence tokens.

            Args:
                _module: The hooked MLP module.
                args: The positional forward inputs to the MLP.
            """
            x = args[0].detach()
            self.inputs[i] = x.reshape(-1, x.shape[-1]).mean(0)

        return hook

    def _reset(self) -> None:
        """Clear the current window accumulators and step count."""
        zeros = [torch.zeros_like(m.c_fc.bias, dtype=torch.float32) for m in self.mlps]
        self.window = {
            key: [z.clone() for z in zeros]
            for key in (
                "push",
                "push_sq",
                "down",
                "output_push",
                "push_weights",
                "push_weights_sq",
                "push_slope",
                "output_correlation",
                "down_weights",
                "moved_weights",
                "moved_bias",
            )
        }
        self.spread_bins = [None] * len(self.mlps)
        self.output_bins = [None] * len(self.mlps)
        self.count_bins = [None] * len(self.mlps)
        self.steps = 0
        self.offset = [{"cosine": 0.0, "correlation": 0.0} for _ in self.mlps]
        self.energy = [{"correlation": 0.0} for _ in self.mlps]

    # The activation's values that add up over the parts of a batch, and those that are
    # means over its tokens. A part's gradients already carry its share of the batch.
    SUMS = ("rest_grad", "output_grad", "energy_push")
    MEANS = ("mean_slope", "mean_output", "output_correlation")

    def start_parts(self) -> None:
        """Start a step whose batch goes through the model in parts (#6806)."""
        self.parts: list[dict] | None = [{} for _ in self.mlps]

    def add_part(self, share: float) -> None:
        """Add the values of the part that just went forward and back, as ``share`` of the batch.

        Args:
            share: The part's windows as a share of the batch's.
        """
        for i, mlp in enumerate(self.mlps):
            kept = self.parts[i]
            for key in self.SUMS:
                value = getattr(mlp.act, key).float()
                kept[key] = kept.get(key, 0) + value
            # A correlation over the batch's tokens is not a sum. So a step in parts keeps
            # the parts' correlations, weighted by their shares. That is an approximation.
            for key in self.MEANS:
                value = getattr(mlp.act, key).float()
                kept[key] = kept.get(key, 0) + share * value
            kept["input"] = kept.get("input", 0) + share * self.inputs[i]

    def end_parts(self) -> None:
        """Put the whole batch's values where :meth:`before_step` reads them."""
        for i, mlp in enumerate(self.mlps):
            kept = self.parts[i]
            for key in (*self.SUMS, *self.MEANS):
                setattr(mlp.act, key, kept[key])
            self.inputs[i] = kept["input"]
        self.parts = None

    def before_step(self) -> None:
        """Keep the input weights and biases, and add this step's gradients to the window."""
        self.before = [
            (m.c_fc.weight.detach().clone(), m.c_fc.bias.detach().clone()) for m in self.mlps
        ]
        for i, mlp in enumerate(self.mlps):
            push = -mlp.act.rest_grad.float()
            self.window["push"][i] += push
            self.window["push_sq"][i] += push**2
            self.window["down"][i] += (push < 0).float()
            self.run_down[i] += (push < 0).float()
            output_push = -mlp.act.output_grad.float()
            self.window["output_push"][i] += output_push
            self.window["push_slope"][i] += output_push * mlp.act.mean_slope.float()
            push_weights = -(self.inputs[i] @ mlp.c_fc.weight.grad).float()
            self.window["push_weights"][i] += push_weights
            self.window["push_weights_sq"][i] += push_weights**2
            mean_output = mlp.act.mean_output.float()
            weight = mlp.c_proj.weight.detach().float()  # Conv1D: [width, d_model]
            offset = mean_output @ weight + mlp.c_proj.bias.detach().float()
            bias_grad = mlp.c_proj.bias.grad.float()
            cosine = nn.functional.cosine_similarity(offset, bias_grad, dim=0)
            self.offset[i]["cosine"] += cosine.item()
            pair = torch.stack([mean_output, output_push])
            correlation = torch.corrcoef(pair)[0, 1].nan_to_num()  # NaN if ā is constant
            self.offset[i]["correlation"] += correlation.item()
            self.window["output_correlation"][i] += mlp.act.output_correlation.float()
            pair = torch.stack([push, mlp.act.energy_push.float()])
            self.energy[i]["correlation"] += torch.corrcoef(pair)[0, 1].nan_to_num().item()
            self.window["down_weights"][i] += (push_weights < 0).float()
            if self.bins is not None:
                for key in ("spread_bins", "output_bins", "count_bins"):
                    split, kept = getattr(mlp.act, key).float(), getattr(self, key)
                    kept[i] = split if kept[i] is None else kept[i] + split
            self.run_down_weights[i] += (push_weights < 0).float()

    def after_step(self) -> None:
        """Add how far this step moved each neuron's rest, at the batch's mean input."""
        for i, (mlp, (weight, bias)) in enumerate(zip(self.mlps, self.before, strict=True)):
            delta = mlp.c_fc.weight.detach() - weight  # Conv1D: [d_model, width]
            self.window["moved_weights"][i] += (self.inputs[i] @ delta).float()
            self.window["moved_bias"][i] += (mlp.c_fc.bias.detach() - bias).float()
        self.steps += 1
        self.run_steps += 1

    def row(self) -> list[dict]:
        """Return each layer's summary of the steps since the last row, and start a new window."""
        layers = []
        for i in range(len(self.mlps)):
            w = {key: values[i].cpu() for key, values in self.window.items()}
            layers.append({**self._push_row(i, w), **self._source_row(i, w)})
        self._reset()
        return layers

    def _push_row(self, i: int, w: dict) -> dict:
        """Return one layer's push, its steadiness and how far it moved the rest.

        Args:
            i: The MLP layer index.
            w: The CPU tensor accumulators for layer ``i``.
        """
        n = self.steps
        mean = w["push"] / n
        rms = (w["push_sq"] / n).sqrt()
        moved = w["moved_weights"] + w["moved_bias"]
        run_down = self.run_down[i].cpu() / self.run_steps
        run_down_weights = self.run_down_weights[i].cpu() / self.run_steps
        weights_rms = (w["push_weights_sq"] / n).sqrt().clamp_min(1e-30)
        return {
            "median_push": mean.median().item(),
            # Adam moves a parameter by about lr × mean / rms of its gradient.
            "median_push_ratio": (mean / rms.clamp_min(1e-30)).median().item(),
            "share_neurons_pushed_down": (mean < 0).float().mean().item(),
            "median_share_steps_down": (w["down"] / n).median().item(),
            "median_run_share_steps_down": run_down.median().item(),
            "median_push_weights": (w["push_weights"] / n).median().item(),
            "median_push_weights_ratio": (w["push_weights"] / n / weights_rms).median().item(),
            "median_share_steps_down_weights": (w["down_weights"] / n).median().item(),
            "median_run_share_steps_down_weights": run_down_weights.median().item(),
            "median_moved": moved.median().item(),
            "median_moved_weights": w["moved_weights"].median().item(),
            "median_moved_bias": w["moved_bias"].median().item(),
            "share_neurons_moved_down": (moved < 0).float().mean().item(),
        }

    def _source_row(self, i: int, w: dict) -> dict:
        """Return one layer's terms of the push: the output's push, slope, spread and offset.

        Args:
            i: The MLP layer index.
            w: The CPU tensor accumulators for layer ``i``.
        """
        n = self.steps
        return {
            "median_output_push": (w["output_push"] / n).median().item(),
            # The slope term of the push; the spread term is the push minus this.
            "median_push_slope": (w["push_slope"] / n).median().item(),
            "median_push_spread": ((w["push"] - w["push_slope"]) / n).median().item(),
            "mean_offset_cosine": self.offset[i]["cosine"] / n,
            "mean_offset_correlation": self.offset[i]["correlation"] / n,
            # Over neurons: the push against −Σ a·a'(h), the push of an L2 pull on a.
            "mean_energy_correlation": self.energy[i]["correlation"] / n,
            # Over tokens: dL/da against a, as a median over neurons.
            "median_output_correlation": (w["output_correlation"] / n).median().item(),
            **self._bins_row(i),
        }

    def _bins_row(self, i: int) -> dict:
        """The spread term by bin of h: medians over neurons, and shares of neurons below 0.

        Args:
            i: The MLP layer index.
        """
        if self.bins is None or self.spread_bins[i] is None:
            return {}
        split = self.spread_bins[i].cpu() / self.steps
        # The output's push per token in each bin (#3193): NaN for a neuron with no tokens there.
        counts = self.count_bins[i].cpu()
        per_token = self.output_bins[i].cpu() / counts.where(counts > 0, torch.nan)
        return {
            "spread_bin_edges": [float(e) for e in self.bins],
            "median_spread_bins": split.median(1).values.tolist(),
            "share_spread_bins_down": (split < 0).float().mean(1).tolist(),
            "median_spread_binned": split.sum(0).median().item(),
            # None for a bin that no token reached, since JSON has no NaN.
            "median_output_bins": [_or_none(v) for v in per_token.nanmedian(1).values.tolist()],
            "share_output_bins_up": [
                _or_none((row[~row.isnan()] > 0).float().mean().item()) for row in per_token
            ],
            "token_share_bins": (counts.sum(1) / counts.sum()).tolist(),
        }


def _or_none(value: float) -> float | None:
    """``value``, or None when it is NaN.

    Args:
        value: The number.

    Returns:
        ``value``, or None.

    >>> _or_none(1.5), _or_none(float("nan"))
    (1.5, None)
    """
    return None if value != value else value
