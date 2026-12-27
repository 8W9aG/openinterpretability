"""Do VERIFIED explanations keep after a merged LoRA adapter (#6890)?

For each arm and seed, the script trains a LoRA on SST-2 (the task of ``papers/sequential-tuning``)
on ``--base``. It merges the adapter into one change Δ = scale · B A for each adapted weight.
Then it runs the keep test of ``scripts/random_delta_keep.py`` on every VERIFIED pole, with Δ
added to the base weights. The arms differ in where the adapter sits:

* ``lora_attn``: q, k, v and o projections (Hu et al., 2022's setting).
* ``lora_mlp``: gate, up and down projections.
* ``lora_all``: every linear layer of a block.

Each arm also has a null, ``<arm>_random``. On each adapted matrix, it is a random change.
The change has the rank and the Frobenius norm of the merged adapter
(``random_delta_changes.low_rank_like``).

The adapter is a small wrapper here, not ``peft``: a merged adapter is a weight change, and the
keep test needs nothing else. The base weights stay frozen. All arms train with one budget,
so the rows give each run's held-out loss, not a loss matched across arms.

    uv run python scripts/lora_keep.py --base Qwen/Qwen2.5-0.5B --device cuda \\
        --out papers/lora-keep/results.jsonl
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
from pathlib import Path

import click
import torch
from torch import nn
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import (  # noqa: E402
    base_columns,
    base_rows,
    cached_readings,
    first_position_activations,
    low_rank_like,
    probe_activations,
    run_condition,
)

from openinterpretability.interference.keep import (  # noqa: E402
    SAMPLE_TOKENS,
    sample_windows,
    verified_records,
)
from openinterpretability.interference.tuning import (  # noqa: E402
    TASKS,
    heldout_loss,
    load_rows,
    pair,
    sample,
    train_stage,
)

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ARMS = {"lora_attn": ATTENTION, "lora_mlp": MLP, "lora_all": ATTENTION + MLP}
RANK = 8
ALPHA = 16  # the scale of the adapter is ALPHA / RANK
LR = 2e-4  # the usual LoRA learning rate, ten times the full fine-tune's 2e-5
EPOCHS = 2
TRAIN = 2_000  # training pairs
HELDOUT = 200  # held-out pairs
SEED = 0  # the seed that draws the training and held-out pairs
BATCH, ACCUMULATE = 1, 8


class LoraLinear(nn.Module):
    """A linear layer with a frozen weight and a trainable low-rank change.

    The frozen weight and bias are buffers, so that ``requires_grad_(True)`` on the model
    reaches only ``A`` and ``B``. ``B`` starts at zero, so the layer starts as the original.

    Args:
        base: The linear layer to wrap.
        rank: The rank of the change.
        alpha: The change is multiplied by ``alpha / rank``.
        generator: The generator of ``A``'s initial values.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator):
        super().__init__()
        self.register_buffer("weight", base.weight.detach().clone())
        bias = None if base.bias is None else base.bias.detach().clone()
        self.register_buffer("bias", bias)
        self.scale = alpha / rank
        bound = 1 / math.sqrt(base.in_features)  # Kaiming uniform with a = sqrt(5)
        a = (torch.rand(rank, base.in_features, generator=generator) * 2 - 1) * bound
        self.lora_a = nn.Parameter(a.to(base.weight.device, base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank).to(base.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The layer's output: the frozen layer plus the scaled low-rank change.

        Args:
            x: The input of the layer.
        """
        out = functional.linear(x, self.weight, self.bias)
        return out + functional.linear(functional.linear(x, self.lora_a), self.lora_b) * self.scale

    def merged(self) -> torch.Tensor:
        """The change that the adapter adds to the weight, ``scale · B A``, on the CPU."""
        return (self.scale * self.lora_b.detach().float() @ self.lora_a.detach().float()).cpu()


def wrap(model: nn.Module, targets: tuple[str, ...], seed: int) -> dict[str, LoraLinear]:
    """Replace each linear layer of a block that ``targets`` names with a :class:`LoraLinear`.

    Args:
        model: The model, changed in place.
        targets: The names of the layers to adapt, such as ``q_proj``.
        seed: The seed of the adapters' initial values.

    Returns:
        The adapters, by the name of the weight that each changes.

    Examples:
        >>> class Block(nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.q_proj, self.other = nn.Linear(4, 4), nn.Linear(4, 4)
        >>> block = Block()
        >>> list(wrap(block, ("q_proj",), 0))
        ['q_proj.weight']
    """
    generator = torch.Generator().manual_seed(seed)
    found = {}
    for prefix, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                layer = LoraLinear(child, RANK, ALPHA, generator)
                setattr(parent, name, layer)
                found[f"{prefix}.{name}.weight" if prefix else f"{name}.weight"] = layer
    return found


def merged_change(adapters: dict[str, LoraLinear]) -> dict[str, torch.Tensor]:
    """The change of each adapted weight, keyed by parameter name, from :func:`wrap`'s adapters.

    Args:
        adapters: The adapters that :func:`wrap` made.
    """
    return {name: layer.merged() for name, layer in adapters.items()}


def random_like(change: dict[str, torch.Tensor], rank: int, seed: int) -> dict[str, torch.Tensor]:
    """A random change of the same rank and norm on each matrix of ``change``.

    Args:
        change: The merged adapter, from :func:`merged_change`.
        rank: The rank of each random change.
        seed: The seed of the draw.

    Examples:
        >>> change = {"w": torch.ones(6, 5)}
        >>> out = random_like(change, 2, 0)
        >>> bool(torch.isclose(out["w"].norm(), change["w"].norm()))
        True
    """
    generator = torch.Generator().manual_seed(seed)
    return {n: low_rank_like(t, min(rank, *t.shape), generator) for n, t in change.items()}


def touch(change: dict[str, torch.Tensor], weights: dict[str, torch.Tensor], layer: int,
          neuron: int) -> dict[str, float]:  # fmt: skip
    """How much a change moves one MLP neuron's weights, as a share of their size.

    ``touch_in`` is the change of the neuron's row of the gate and up weights.
    ``touch_out`` is the change of its column of the down weight.
    A neuron that the change does not adapt has 0.

    Args:
        change: The merged change, keyed by parameter name.
        weights: The base weights, keyed by parameter name.
        layer: The neuron's layer.
        neuron: The neuron's index.

    Examples:
        >>> w = {"model.layers.0.mlp.down_proj.weight": torch.ones(3, 2)}
        >>> c = {"model.layers.0.mlp.down_proj.weight": torch.ones(3, 2) * 0.5}
        >>> touch(c, w, 0, 1)
        {'touch_in': 0.0, 'touch_out': 0.5}
    """
    root = f"model.layers.{layer}.mlp."
    gate_up = [n for n in (f"{root}gate_proj.weight", f"{root}up_proj.weight") if n in change]
    down = f"{root}down_proj.weight"
    moved = sum(float(change[n][neuron].norm()) ** 2 for n in gate_up) ** 0.5
    size = sum(float(weights[n][neuron].norm()) ** 2 for n in gate_up) ** 0.5
    out = float(change[down][:, neuron].norm()) / float(weights[down][:, neuron].norm()) \
        if down in change else 0.0  # fmt: skip
    return {"touch_in": round(moved / size, 6) if size else 0.0, "touch_out": round(out, 6)}


def sst2_pairs(count: int) -> tuple[list, list]:
    """The SST-2 training and held-out pairs, drawn with :data:`SEED` as the tuning paper does.

    Args:
        count: The number of training pairs.
    """
    task = TASKS[0]
    train = [pair(task, r) for r in sample(load_rows(task, "train"), count, SEED)]
    heldout = [pair(task, r) for r in sample(load_rows(task, "heldout"), HELDOUT, SEED)]
    return train, heldout


def train_adapters(runner, arm: str, seed: int, train: list, heldout: list, device: str):
    """Train one arm's adapters on a copy of the model, and give their merged change.

    Args:
        runner: The base model. It is not changed.
        arm: A key of :data:`ARMS`.
        seed: The seed of the adapters' initial values and of the order of the pairs.
        train: The training pairs.
        heldout: The held-out pairs.
        device: The device of the model.

    Returns:
        ``(change, report)``: the merged change, and the held-out loss before and after.
    """
    model = copy.deepcopy(runner.model)
    adapters = wrap(model, ARMS[arm], seed)
    model.to(device)
    before = heldout_loss(model, runner.tokenizer, heldout, device)
    model.enable_input_require_grads()  # checkpointed blocks need an input that has a gradient
    losses = train_stage(model, runner.tokenizer, train, device=device, epochs=EPOCHS, lr=LR,
                         batch=BATCH, accumulate=ACCUMULATE, seed=seed)  # fmt: skip
    after = heldout_loss(model, runner.tokenizer, heldout, device)
    change = merged_change(adapters)
    del model, adapters
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return change, {"heldout_loss_before": round(before, 4), "heldout_loss_after": round(after, 4),
                    "train_loss_last": round(losses[-1], 4), "steps": len(losses)}  # fmt: skip


def with_touch(rows: list[dict], records, change, weights) -> None:
    """Add :func:`touch` to each pole row of ``rows``, in place.

    Args:
        rows: The result rows. The first is the base row, which is left alone.
        records: The explanation records, which name each pole's layer and neuron.
        change: The merged change, from :func:`merged_change`.
        weights: The base model's weights, by parameter name.
    """
    index = {r.submission.identifier.slug: r.submission.identifier for r in records}
    for row in rows[1:]:
        ident = index[row["slug"]]
        row.update(touch(change, weights, ident.layer, ident.neuron_idx))


@click.command()
@click.option("--base", "base_name", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--arm", "arms", multiple=True, type=click.Choice(sorted(ARMS)))
@click.option("--seeds", default=3, show_default=True)
@click.option("--first-seed", default=0, show_default=True, help="The first seed to run.")
@click.option("--train", "count", default=TRAIN, show_default=True, help="Training pairs.")
@click.option("--limit", type=int, default=None, help="Test only the first N poles: a timing run.")
def main(
    base_name, wiki_dir, out, device, arms, seeds, first_seed, count, limit
) -> None:  # pragma: no cover
    """Train each arm for each seed, and test each VERIFIED pole on its merged change and null.

    Args:
        base_name: The base model.
        wiki_dir: The registry that holds the VERIFIED records.
        out: The JSONL file to write. It is written again after each run.
        device: The device of the model.
        arms: The arms to run. With none, every arm runs.
        seeds: The number of seeds of each arm.
        first_seed: The first seed, so that a run can go on after the seeds already run.
        count: The training pairs.
        limit: Test only this many poles, for a timing run.
    """
    from openinterpretability.cli import _load_runner

    records = verified_records(wiki_dir, base_name)[:limit]
    click.echo(f"{len(records)} VERIFIED poles", err=True)
    runner = _load_runner(base_name, device, "float32", None)
    weights = {n: p.detach().float().cpu() for n, p in runner.model.named_parameters()}
    train, heldout = sst2_pairs(count)
    batches = sample_windows(runner.tokenizer)
    base = base_columns(runner, batches, records)
    cache, firsts = probe_activations(runner, records), first_position_activations(runner, records)
    on_base = {
        r.submission.identifier.slug: cached_readings(runner, r, cache, firsts) for r in records
    }
    lines = base_rows(records, on_base, base_name)
    for arm in arms or tuple(ARMS):
        for seed in range(first_seed, first_seed + seeds):
            change, report = train_adapters(runner, arm, seed, train, heldout, device)
            click.echo(f"{arm} seed {seed}: {report}", err=True)
            for label, delta in ((arm, change), (f"{arm}_random", random_like(change, RANK, seed))):
                fields = {"model": base_name, "condition": label, "seed": seed, "rank": RANK,
                          "alpha": ALPHA, "lr": LR, "ab_lr_ratio": 1, **report,
                          "sample_tokens": SAMPLE_TOKENS}  # fmt: skip
                rows = run_condition(runner, batches, records, base, on_base, delta, fields)
                with_touch(rows, records, delta, weights)
                lines += rows
                click.echo(
                    json.dumps({k: v for k, v in rows[0].items() if k != "flipped"}), err=True
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("".join(json.dumps(r) + "\n" for r in lines))


if __name__ == "__main__":
    main()
