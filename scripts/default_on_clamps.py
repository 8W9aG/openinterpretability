"""What the model loses when one side of its MLP activations stops varying.

The numbers behind papers/default-on-poles/README.md. Constants come from the fit windows.
Each condition runs on test windows from other documents, at the input of the down
projection. A *side* of a neuron is its tokens with activation below zero (negative) or
above zero (positive). Conditions:

* ``clamp``: each neuron holds its side's mean on that side's tokens.
* ``zero``: each neuron reads zero on that side's tokens.
* ``mean``: each neuron holds its mean on every token.
* ``null``: each neuron gets the clamp's change, shuffled over the batch's tokens. The
  size of the change per neuron stays, and its link to the token goes.
* ``frozen``: the clamp at one layer, with later MLP writes kept at their clean values.
* ``direct``: the clamp's change to one layer's write, added at the final norm only.

The gap between ``clamp`` and ``direct`` shows how much the later layers compensate. Each
condition leaves a window's first token as it is. That token has massive activations and
is the attention sink (Sun et al., 2024, arXiv:2402.17762). The ``_with_first`` conditions
change it too, to measure what this costs.

    uv run python scripts/default_on_clamps.py --model openai-community/gpt2 --device auto \\
        --out papers/default-on-poles/results.jsonl
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_clamps_helpers import (
    added_at_final_norm,
    clamp,
    hold_mean,
    keep_first,
    on_side,
    shuffled_clamp,
    zero,
)
from default_on_clamps_helpers import (
    shuffle_within_neurons as shuffle_within_neurons,
)
from default_on_poles import STUDIED_LAYER, batched, load_split, write_row

from openinterpretability.cli import _load, resolve_device
from openinterpretability.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS
from openinterpretability.harness.hooks import ablate_pole
from openinterpretability.harness.readouts.wiring import _project

SIDES = ("negative", "positive")
BOOTSTRAPS = 1000


@torch.no_grad()
def fit_constants(runner, ids: torch.Tensor) -> dict:  # long-function: two documented closures
    """Return each layer's neuron means: per side, and over all tokens, first tokens left out.

    Args:
        runner: Loaded model runner.
        ids: Windowed token IDs, ``[windows, seq]``.
    """
    totals: dict = defaultdict(lambda: 0.0)

    def recorder(layer: int):
        """Return a hook that accumulates sums and counts on ``layer``.

        Args:
            layer: Layer index to record.
        """

        def record(acts: torch.Tensor) -> None:
            """Accumulate side and overall statistics for one batch of ``acts``.

            Args:
                acts: Down-projection input activations on one batch.
            """
            rest = acts[:, 1:].reshape(-1, acts.shape[-1]).float()
            for side in SIDES:
                mask = on_side(rest, side)
                totals[layer, side, "sum"] += (rest * mask).sum(0).cpu()
                totals[layer, side, "count"] += mask.sum(0).cpu()
            totals[layer, "mean", "sum"] += rest.sum(0).cpu()
            totals[layer, "mean", "count"] += rest.shape[0]
            totals[layer, "negative", "tokens"] += on_side(rest, "negative").float().mean().item()
            totals[layer, "negative", "batches"] += 1

        return record

    recorders = {layer: recorder(layer) for layer in range(runner.n_layers)}
    for batch in batched(ids):
        with runner.hooks(recorders):
            runner.forward({"input_ids": batch.to(runner.device)})
    shares = {
        (layer, "negative_share"): totals[layer, "negative", "tokens"]
        / totals[layer, "negative", "batches"]
        for layer in range(runner.n_layers)
    }
    return shares | {
        (layer, part): totals[layer, part, "sum"]
        / torch.as_tensor(totals[layer, part, "count"]).clamp(min=1)
        for layer in range(runner.n_layers)
        for part in (*SIDES, "mean")
    }


@torch.no_grad()
def read_writes(runner, batch: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Return the clean logits and each layer's MLP write.

    Args:
        runner: Loaded model runner.
        batch: Input token ID batch ``[batch, seq]``.
    """
    writes = {}

    def recorder(layer: int):
        """Return an output hook that saves ``layer``'s MLP write.

        Args:
            layer: Layer index to record.
        """

        def record(out: torch.Tensor) -> None:
            """Store a detached copy of ``out`` for ``layer``.

            Args:
                out: MLP output tensor for one batch.
            """
            # Clone each write so later layers cannot alter the saved tensor.
            writes[layer] = out.detach().clone()

        return record

    recorders = {layer: recorder(layer) for layer in range(runner.n_layers)}
    with runner.hooks(output_interventions=recorders):
        logits = runner.forward({"input_ids": batch})
    return logits, writes


def score(clean: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor) -> dict:
    """Return per window: mean KL(clean‖changed), cross-entropy and top-prediction agreement.

    Args:
        clean: Baseline logits from the unperturbed pass.
        logits: Intervention logits to evaluate.
        targets: Next-token target IDs ``[batch, seq]``.
    """
    log_clean = clean.log_softmax(-1)
    log_new = logits.log_softmax(-1)
    return {
        "kl": (log_clean.exp() * (log_clean - log_new)).sum(-1).mean(1).cpu(),
        "ce": -log_new.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean(1).cpu(),
        "same_top": (clean.argmax(-1) == logits.argmax(-1)).float().mean(1).cpu(),
    }


def all_layer_conditions(constants: dict, n_layers: int, generator) -> dict:
    """Name -> ``{layer: intervention}``, for conditions on every layer at once.

    Args:
        constants: Fit-split constants keyed by ``(layer, part)``.
        n_layers: Total transformer layers in the model.
        generator: Random generator for null-condition shuffling.
    """
    layers = range(n_layers)
    changes = {"mean": lambda la: hold_mean(constants[la, "mean"])}
    for side in SIDES:
        changes[f"clamp_{side}"] = lambda la, side=side: clamp(constants[la, side], side)
        changes[f"zero_{side}"] = lambda la, side=side: zero(side)  # noqa: ARG005  (as clamp_)
    conditions = {}
    for name, change in changes.items():
        conditions[name] = {la: keep_first(change(la)) for la in layers}
        conditions[f"{name}_with_first"] = {la: change(la) for la in layers}
    for side in SIDES:
        conditions[f"null_{side}"] = {
            la: shuffled_clamp(constants[la, side], side, generator) for la in layers
        }
    return conditions


def single_neuron_conditions(neurons: list[int]) -> dict:
    """Name -> intervention that zeroes one neuron's negative side at the studied layer.

    Args:
        neurons: Neuron indices to zero at ``STUDIED_LAYER``.
    """
    return {f"N{n}": keep_first(ablate_pole(n, "negative")) for n in neurons}


class Tally:
    """Per-window scores, and the sizes of the changes, for every condition."""

    def __init__(self) -> None:
        self.rows: dict = defaultdict(lambda: defaultdict(list))
        self.size: dict = defaultdict(lambda: 0.0)
        self.tokens: dict = defaultdict(int)

    def add(self, key: tuple, scores: dict) -> None:
        """Keep one batch's per-window scores under ``key``.

        Args:
            key: Condition identifier tuple.
            scores: Per-window metric tensors keyed by metric name.
        """
        for name, values in scores.items():
            self.rows[key][name].append(values)

    def add_size(self, key: tuple, proj, change: torch.Tensor) -> None:
        """Add one batch's squared change, in activations and in the layer's write.

        Args:
            key: Condition identifier tuple.
            proj: Layer down-projection module.
            change: Activation delta tensor from the intervention.
        """
        flat = change.reshape(-1, change.shape[-1])
        self.size[(*key, "act")] += flat.square().sum().item()
        self.size[(*key, "write")] += (
            _project(proj, flat)
            .sub(_project(proj, torch.zeros_like(flat[:1])))
            .square()
            .sum()
            .item()
        )
        self.tokens[key] += flat.shape[0]

    def values(self, key: tuple, name: str = "kl") -> torch.Tensor:
        """``[windows]``: one measure of one condition.

        Args:
            key: Condition identifier tuple.
            name: Metric name to concatenate across batches.
        """
        return torch.cat(self.rows[key][name])


def run_batch(runner, batch, constants, tally: Tally, generator, neurons, layers) -> None:
    """Add every condition's scores on one batch of test windows.

    Args:
        runner: Loaded model runner.
        batch: Test-window token ID batch.
        constants: Fit-split constants keyed by ``(layer, part)``.
        tally: Accumulator collecting per-window scores.
        generator: Random generator for null-condition shuffling.
        neurons: Single-neuron indices to test at ``STUDIED_LAYER``.
        layers: Layer indices to evaluate individually.
    """
    inputs = {"input_ids": batch}
    # Shift targets by one position to match next-token logits.
    targets = batch[:, 1:]
    clean, writes = read_writes(runner, batch)
    clean = clean[:, :-1]
    tally.add(("clean",), score(clean, clean, targets))

    def measure(key, interventions=None, output_interventions=None):
        """Run one intervened forward pass and store its scores in ``tally``.

        Args:
            key: Condition identifier tuple for ``tally``.
            interventions: Optional mapping of layer index to input hook.
            output_interventions: Optional mapping of layer index to output hook.
        """
        logits = runner.run_with_interventions(inputs, interventions, output_interventions)
        tally.add(key, score(clean, logits[:, :-1], targets))

    n_layers = runner.n_layers
    for name, interventions in all_layer_conditions(constants, n_layers, generator).items():
        measure(("all", name), interventions)
    for name, intervene in single_neuron_conditions(neurons).items():
        measure(("single", name), {STUDIED_LAYER: intervene})
    for layer in layers:
        _run_layer(runner, batch, constants, tally, generator, layer, clean, targets, writes)


def _run_layer(runner, batch, constants, tally, generator, layer, clean, targets, writes) -> None:
    """Add the conditions on one layer, for each side.

    Args:
        runner: Loaded model runner.
        batch: Test-window token ID batch.
        constants: Fit-split constants keyed by ``(layer, part)``.
        tally: Accumulator collecting per-window scores.
        generator: Random generator for null-condition shuffling.
        layer: Layer index under test.
        clean: Clean logits aligned with ``targets``.
        targets: Next-token target IDs.
        writes: Clean per-layer MLP output writes.
    """
    inputs = {"input_ids": batch}
    frozen = {
        later: (lambda out, kept=writes[later]: kept)  # noqa: ARG005  (a replace hook)
        for later in range(layer + 1, runner.n_layers)
    }
    for side in SIDES:
        apply = keep_first(clamp(constants[layer, side], side))

        def sizes(acts, key=("layer", layer, side), apply=apply):
            """Record intervention change norms and return clamped activations.

            Args:
                acts: Down-projection input activations.
                key: Condition identifier tuple for ``tally``.
                apply: Clamp function returning intervened activations.
            """
            tally.add_size(key, runner.down_proj(layer), apply(acts) - acts)
            return apply(acts)

        changes = {
            "clamp": ({layer: sizes}, None),
            "null": ({layer: shuffled_clamp(constants[layer, side], side, generator)}, None),
            "frozen": ({layer: apply}, frozen),
        }
        for name, (interventions, outputs) in changes.items():
            logits = runner.run_with_interventions(inputs, interventions, outputs)
            tally.add(("layer", layer, side, name), score(clean, logits[:, :-1], targets))
        with added_at_final_norm(runner, layer, apply), torch.no_grad():
            logits = runner.forward(inputs)
        tally.add(("layer", layer, side, "direct"), score(clean, logits[:, :-1], targets))


def ratio_interval(top: torch.Tensor, bottom: torch.Tensor, docs: torch.Tensor) -> list[float]:
    """Return the 95% interval of ``top``'s mean over ``bottom``'s, resampling documents.

    Args:
        top: Numerator per-window values.
        bottom: Denominator per-window values.
        docs: Document ID for each window.
    """
    unique = docs.unique()
    index = [torch.where(docs == d)[0] for d in unique]
    generator = torch.Generator().manual_seed(0)
    ratios = []
    for _ in range(BOOTSTRAPS):
        picks = torch.randint(len(unique), (len(unique),), generator=generator)
        rows = torch.cat([index[i] for i in picks.tolist()])
        ratios.append((top[rows].mean() / bottom[rows].mean()).item())
    low, high = torch.tensor(ratios).quantile(torch.tensor([0.025, 0.975])).tolist()
    return [low, high]


def summary_rows(tally: Tally, docs: torch.Tensor, constants: dict, layers) -> list[dict]:
    """Return the JSON rows: whole-model conditions, single neurons, then each layer.

    Args:
        tally: Accumulator holding per-window condition scores.
        docs: Document ID for each test window.
        constants: Fit-split constants keyed by ``(layer, part)``.
        layers: Layer indices included in the run.
    """
    base = tally.values(("clean",), "ce").mean().item()
    rows = [{"part": "clean", "ce": base}]
    for key in tally.rows:
        if key[0] in ("all", "single"):
            rows.append(_condition_row(tally, key, base))
    for layer in layers:
        share = {"negative_token_share": constants[layer, "negative_share"]}
        rows.append(_layer_row(tally, layer, docs) | share)
    return rows


def _condition_row(tally: Tally, key: tuple, base: float) -> dict:
    """One whole-model or single-neuron condition, against the clean cross-entropy.

    Args:
        tally: Accumulator holding per-window condition scores.
        key: Condition identifier tuple.
        base: Mean clean cross-entropy baseline.
    """
    return {
        "part": key[0],
        "condition": key[1],
        "kl": tally.values(key).mean().item(),
        "added_ce": tally.values(key, "ce").mean().item() - base,
        "same_top": tally.values(key, "same_top").mean().item(),
    }


def _layer_row(tally: Tally, layer: int, docs: torch.Tensor) -> dict:
    """One layer's KL per side and condition, the sizes of the changes, and the ratios.

    Args:
        tally: Accumulator holding per-window condition scores.
        layer: Layer index to summarize.
        docs: Document ID for each test window.
    """
    row: dict = {"part": "layer", "layer": layer}
    for side in SIDES:
        key = ("layer", layer, side)
        tokens = tally.tokens[key]
        row[f"{side}_act_variance"] = tally.size[(*key, "act")] / tokens
        row[f"{side}_write_variance"] = tally.size[(*key, "write")] / tokens
        for name in ("clamp", "null", "frozen", "direct"):
            row[f"{side}_{name}_kl"] = tally.values((*key, name)).mean().item()
    neg = tally.values(("layer", layer, "negative", "clamp"))
    pos = tally.values(("layer", layer, "positive", "clamp"))
    row["kl_ratio"] = (neg.mean() / pos.mean()).item()
    row["kl_ratio_interval"] = ratio_interval(neg, pos, docs)
    for space in ("act", "write"):
        row[f"{space}_variance_ratio"] = (
            row[f"negative_{space}_variance"] / row[f"positive_{space}_variance"]
        )
    return row


@click.command()
@click.option("--model", "model_name", required=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--max-tokens", type=int, default=DEFAULT_SAMPLE_TOKENS, show_default=True)
@click.option("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--neurons", default="", help="Comma-separated neurons of the studied layer.")
@click.option("--layers", "layer_list", default="", help="Comma-separated; default every layer.")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(model_name, corpus, max_tokens, sample_seed, device, neurons, layer_list, out):
    """Append the clamp rows of ``model_name`` to ``--out``.

    Args:
        model_name: Model name or Hugging Face repo ID.
        corpus: Path to the JSONL corpus file.
        max_tokens: Maximum tokens to sample from the corpus.
        sample_seed: Seed for corpus token sampling.
        device: Compute device name or ``"auto"``.
        neurons: Comma-separated neuron indices for single-neuron tests.
        layer_list: Comma-separated layer indices, or empty for every layer.
        out: Output JSONL path to append rows to.
    """
    runner = _load(model_name, resolve_device(device), torch.float32, None, None)
    split = load_split(runner.tokenizer, corpus, max_tokens, sample_seed)
    constants = fit_constants(runner, split.fit)
    generator = torch.Generator().manual_seed(0)
    picked = [int(n) for n in neurons.split(",") if n]
    layers = [int(n) for n in layer_list.split(",") if n] or list(range(runner.n_layers))
    tally = Tally()
    with torch.no_grad():
        for i, batch in enumerate(batched(split.test)):
            run_batch(runner, batch.to(runner.device), constants, tally, generator, picked, layers)
            click.echo(f"batch {i + 1}/{len(split.test) // 32 + 1} done", err=True)
    for row in summary_rows(tally, split.test_docs, constants, layers):
        write_row(out, {"model": model_name, "sample": split.sample, **row})


if __name__ == "__main__":
    main()
