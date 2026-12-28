"""Rank-1 LoRA adapter directions of Qwen2.5-0.5B as registry units (#5166).

Ward et al. (``docs/literature/rank-1-lora-reasoning-signals.md``) train a rank-1 LoRA on a
reasoning model. They read each adapter's ``lora_A`` as a unit: one scalar per token, the
projection of the adapted matrix's input on ``lora_A``. This script trains such a LoRA on
the MLP projections of every layer of Qwen2.5-0.5B, on s1K-1.1 as they did. The base
weights stay frozen.

``train`` fits the adapters and saves them, with the loss before and after on held-out
trajectories. ``units`` writes each ``down_proj`` adapter as two superposition files, for
``+lora_A`` and ``−lora_A``, which ``open-interpretability audit --superposition`` reads.
A ``down_proj`` adapter reads the MLP's hidden activations, as a superposition does. It
also writes each adapter's loading on its layer's VERIFIED poles. ``inputs`` writes the
``gate_proj`` and ``up_proj`` adapters of the same poles, dense and top-k. They read the
MLP's input, so their files have the site ``mlp_in_normalized`` (#7022). ``train --seed``
trains one more adapter, and ``seed-units`` writes its ``down_proj`` directions at the same
poles (#7022).

    uv run python scripts/lora_units.py train --device cuda
    uv run python scripts/lora_units.py units
    uv run python scripts/lora_units.py inputs
    uv run python scripts/lora_units.py train --device mps --seed 5167
    uv run python scripts/lora_units.py seed-units --seed 5167
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

import click
import torch

from openinterpretability.harness.attention_kernels import exact_attention_grads

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = "Qwen/Qwen2.5-0.5B"
OUT = Path("papers/lora-units")
DATA = "simplescaling/s1K-1.1"
DATA_REVISION = "96c411f1fe4c49d20f0e2a1565f61e1a28b0b84d"
DATA_FILE = "data/train-00000-of-00001.parquet"
PROJS = ("gate_proj", "up_proj", "down_proj")
SEED = 5166
TRAIN, HELD_OUT = 950, 50  # trajectories of s1K-1.1 used to fit and to measure the loss
MAX_TOKENS = 1024  # each trajectory is cut to this many tokens, to fit one 12 GB GPU
ACCUM, LR, ALPHA = 8, 1e-3, 1.0  # trajectories per optimiser step, learning rate, LoRA scale
EPOCHS = 2  # passes over the training trajectories
# lora_A starts this small, so that the direction it ends at is learned, not its random start.
INIT = 0.01
SPARSE_K = 32  # entries of |lora_A| that the sparse arm keeps (#7022)
UNITS = 20  # down_proj adapter directions to audit, drawn with SEED
LOG_EVERY = 10  # optimiser steps between two progress lines


class RankOne(torch.nn.Module):
    """A frozen linear layer plus a rank-1 LoRA: ``W x + α (lora_A · x) lora_B``.

    ``lora_A`` starts small and random, and ``lora_B`` at zero, so the adapted layer starts
    as the base. A small start lets the learned part of ``lora_A`` dominate its final value.
    """

    def __init__(self, base: torch.nn.Linear, generator: torch.Generator):
        """Wrap ``base``, and draw ``lora_A`` from ``generator``.

        Args:
            base: The frozen linear layer.
            generator: The generator of the ``lora_A`` initialisation.
        """
        super().__init__()
        self.base = base
        a = INIT * torch.randn(base.in_features, generator=generator) / base.in_features**0.5
        self.lora_A = torch.nn.Parameter(a.to(base.weight.device))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The base output plus the adapter's rank-1 write.

        Args:
            x: The layer's input, ``[..., in_features]``.
        """
        scalar = x @ self.lora_A.to(x.dtype)
        return self.base(x) + ALPHA * scalar.unsqueeze(-1) * self.lora_B.to(x.dtype)


def attach(model, seed: int = SEED) -> dict[str, RankOne]:
    """Wrap every MLP projection of ``model`` in a :class:`RankOne`, in place.

    Args:
        model: A Qwen2 causal language model.
        seed: The seed of the ``lora_A`` initialisation.

    Returns:
        The adapters by name, ``layers.<i>.<projection>``.
    """
    generator = torch.Generator().manual_seed(seed)
    adapters = {}
    for i, layer in enumerate(model.model.layers):
        for proj in PROJS:
            wrapped = RankOne(getattr(layer.mlp, proj), generator)
            setattr(layer.mlp, proj, wrapped)
            adapters[f"layers.{i}.{proj}"] = wrapped
    return adapters


def texts(rows) -> list[str]:
    """Each s1K-1.1 row as one plain-text trajectory: question, thinking and answer.

    Args:
        rows: Rows with ``question``, ``deepseek_thinking_trajectory`` and
            ``deepseek_attempt``.

    Examples:
        >>> texts([{"question": "Q", "deepseek_thinking_trajectory": "T",
        ...         "deepseek_attempt": "A"}])
        ['Question: Q\\n\\nThinking: T\\n\\nAnswer: A']
    """
    return [f"Question: {r['question']}\n\nThinking: {r['deepseek_thinking_trajectory']}"
            f"\n\nAnswer: {r['deepseek_attempt']}" for r in rows]  # fmt: skip


def split(n: int, seed: int = SEED) -> tuple[list[int], list[int]]:
    """Seeded, disjoint indices of the train and held-out trajectories.

    Args:
        n: The number of rows.
        seed: The seed.

    Examples:
        >>> train, held = split(1000)
        >>> len(train), len(held), set(train) & set(held)
        (950, 50, set())
    """
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order[:TRAIN], order[TRAIN : TRAIN + HELD_OUT]


def mean_loss(model, batches: list[torch.Tensor]) -> float:
    """The mean next-token loss over ``batches``, with no gradient.

    Args:
        model: The model.
        batches: Token ids, one trajectory each.
    """
    with torch.no_grad():
        return sum(float(model(b, labels=b).loss) for b in batches) / len(batches)


def cos_to_init(adapters: dict, initial: dict) -> dict[str, float]:
    """The median cosine of each projection's ``lora_A`` with its starting value.

    A value near 1 means the direction is still mostly its random start.

    Args:
        adapters: The trained adapters, from :func:`attach`.
        initial: Each adapter's ``lora_A`` before training, by name.
    """
    out = {}
    for proj in PROJS:
        cos = [float(torch.nn.functional.cosine_similarity(
                   a.lora_A.detach().float(), initial[name].float(), dim=0))
               for name, a in adapters.items() if name.endswith(proj)]  # fmt: skip
        out[proj] = round(statistics.median(cos), 4)
    return out


def seed_dir(seed: int, out: Path = OUT) -> Path:
    """The folder of one training seed's adapter: ``out`` for SEED, a subfolder for others.

    Args:
        seed: The training seed.
        out: The paper's folder.

    Examples:
        >>> seed_dir(SEED).as_posix(), seed_dir(5167).as_posix()
        ('papers/lora-units', 'papers/lora-units/seeds/5167')
    """
    return out if seed == SEED else out / "seeds" / str(seed)


@click.group()
def main() -> None:
    """Train the rank-1 LoRA, then write its units."""


def fit_adapters(
    model, adapters: dict, batches: list[torch.Tensor], seed: int = SEED
) -> None:  # pragma: no cover - trains the model
    """Train the adapters in float32 with AdamW: EPOCHS passes, ACCUM trajectories per step.

    Args:
        model: The model, with the adapters attached and its base weights frozen.
        adapters: The adapters, from :func:`attach`.
        batches: Token ids, one training trajectory each.
        seed: The seed of the order of the trajectories.
    """
    params = [p for a in adapters.values() for p in (a.lora_A, a.lora_B)]
    for p in params:
        p.data = p.data.float()
    optimiser = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    order = random.Random(seed)
    losses: list[torch.Tensor] = []  # since the last progress line
    steps, total, start = 0, EPOCHS * (len(batches) // ACCUM), time.monotonic()
    for _ in range(EPOCHS):
        for step, i in enumerate(order.sample(range(len(batches)), len(batches))):
            with exact_attention_grads(batches[i].device):
                loss = model(batches[i], labels=batches[i]).loss
                (loss / ACCUM).backward()
            losses.append(loss.detach())
            if (step + 1) % ACCUM == 0:
                optimiser.step()
                optimiser.zero_grad()
                steps += 1
                if steps % LOG_EVERY == 0:
                    left = (time.monotonic() - start) / steps * (total - steps)
                    recent = float(torch.stack(losses).mean())  # a jump shows a run gone wrong
                    losses.clear()
                    click.echo(f"step {steps}/{total}, training loss {recent:.4f}, "
                               f"about {left / 60:.0f} min left", err=True)  # fmt: skip


def training_record(
    adapters: dict, initial: dict, fitted: int, before: float, after: float, seed: int = SEED
) -> dict:
    """The ``training.json`` record: the settings, the held-out loss and the cosine to init.

    Args:
        adapters: The trained adapters.
        initial: Each adapter's ``lora_A`` before training, by name.
        fitted: The number of training trajectories.
        before: The held-out loss of the base model.
        after: The held-out loss with the adapters.
        seed: The training seed.
    """
    return {
        "table": "training",
        "model": MODEL,
        "data": DATA,
        "train": TRAIN,
        "held_out": HELD_OUT,
        "max_tokens": MAX_TOKENS,
        "accum": ACCUM,
        "lr": LR,
        "alpha": ALPHA,
        "seed": seed,
        "epochs": EPOCHS,
        "init": INIT,
        "steps": EPOCHS * (fitted // ACCUM),
        "cos_to_init": cos_to_init(adapters, initial),
        "held_out_loss_before": round(before, 5),
        "held_out_loss_after": round(after, 5),
    }


@main.command()
@click.option("--device", default="cuda", show_default=True)
@click.option("--seed", default=SEED, show_default=True, help="Seed of the start and the order.")
def train(device: str, seed: int) -> None:  # pragma: no cover - trains the model
    """Fit the adapters on s1K-1.1 and save them, with the held-out loss before and after.

    The seed sets the random start and the order of the trajectories. The held-out rows stay
    those of SEED, so the losses of two seeds compare.

    Args:
        device: The device of the model.
        seed: The training seed.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = hf_hub_download(DATA, DATA_FILE, repo_type="dataset", revision=DATA_REVISION)
    rows = pq.read_table(source).to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    fit, held = split(len(rows))
    corpus = texts(rows)

    def ids(i):
        """The token ids of trajectory ``i``, cut to MAX_TOKENS.

        Args:
            i: The trajectory's row.
        """
        return tokenizer(corpus[i], return_tensors="pt").input_ids[:, :MAX_TOKENS].to(device)

    fit_ids, held_ids = [ids(i) for i in fit], [ids(i) for i in held]
    before = mean_loss(model, held_ids)
    adapters = attach(model, seed)
    initial = {name: a.lora_A.detach().clone() for name, a in adapters.items()}
    fit_adapters(model, adapters, fit_ids, seed)
    after = mean_loss(model, held_ids)
    out = seed_dir(seed)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {f"{name}.{part}": getattr(a, part).detach().float().cpu().contiguous()
               for name, a in adapters.items() for part in ("lora_A", "lora_B")}  # fmt: skip
    save_file(tensors, str(out / "adapters.safetensors"))
    meta = training_record(adapters, initial, len(fit_ids), before, after, seed)
    (out / "training.json").write_text(json.dumps(meta, indent=1) + "\n")
    click.echo(json.dumps(meta))


def superposition(layer: int, direction: torch.Tensor, sign: int, proj: str = "down_proj") -> dict:
    """The ``--superposition`` file of one adapter pole: every nonzero entry, signed.

    Args:
        layer: The adapter's layer.
        direction: The adapter's direction: ``lora_A`` over the MLP's hidden units, or
            :func:`input_direction` for a projection that reads the MLP's input.
        sign: 1 for the ``+lora_A`` pole, -1 for ``−lora_A``.
        proj: The projection that the adapter is on.

    Examples:
        >>> superposition(3, torch.tensor([0.5, 0.0, -2.0]), -1)["members"]
        [{'neuron_idx': 0, 'weight': -0.5}, {'neuron_idx': 2, 'weight': 2.0}]
        >>> superposition(3, torch.tensor([0.5, 2.0]), 1, "gate_proj")["site"]
        'mlp_in_normalized'
    """
    members = [{"neuron_idx": i, "weight": round(sign * float(w), 8)}
               for i, w in enumerate(direction.tolist()) if w != 0]  # fmt: skip
    pole = "positive" if sign > 0 else "negative"
    site = {} if proj == "down_proj" else {"site": "mlp_in_normalized"}
    return {"model": MODEL, "layer": layer, "members": members, "method": "rank-one-lora", **site,
            "source": f"{proj} lora_A of the rank-1 LoRA of papers/lora-units/, "
                      f"layer {layer}, {pole} side (#5166)"}  # fmt: skip


def input_direction(lora_a: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """The direction of a ``gate_proj`` or ``up_proj`` adapter over ``mlp_in_normalized``.

    The adapter reads the norm's output, ``gain ⊙ x`` for the normalised input x. So its
    scalar ``lora_A · (gain ⊙ x)`` is the projection of x on ``gain ⊙ lora_A``.

    Args:
        lora_a: The adapter's ``lora_A``.
        gain: The weight of the norm before the MLP.

    Examples:
        >>> input_direction(torch.tensor([1.0, -2.0]), torch.tensor([3.0, 0.5])).tolist()
        [3.0, -1.0]
    """
    return lora_a.float() * gain.float()


def top_k(direction: torch.Tensor, k: int = SPARSE_K) -> torch.Tensor:
    """``direction`` with all but its ``k`` largest entries of ``|direction|`` set to zero.

    Args:
        direction: The adapter's ``lora_A``.
        k: How many entries to keep.

    Examples:
        >>> top_k(torch.tensor([0.1, -3.0, 0.2, 2.0]), 2).tolist()
        [0.0, -3.0, 0.0, 2.0]
    """
    keep = direction.abs().topk(min(k, len(direction))).indices
    out = torch.zeros_like(direction)
    out[keep] = direction[keep]
    return out


def draw(layers: int, n: int = UNITS, seed: int = SEED) -> list[tuple[int, int]]:
    """``n`` adapter poles ``(layer, sign)`` drawn without replacement, in a seeded order.

    Args:
        layers: The model's number of layers.
        n: How many to draw.
        seed: The seed.

    Examples:
        >>> picks = draw(24)
        >>> len(picks), len(set(picks)), all(s in (1, -1) for _, s in picks)
        (20, 20, True)
    """
    poles = [(layer, sign) for layer in range(layers) for sign in (1, -1)]
    return random.Random(seed).sample(poles, n)


def loading(direction: torch.Tensor, verified: list[int]) -> dict:
    """How much of an adapter's ``|lora_A|`` sits on its layer's VERIFIED neurons.

    Each neuron's percentile is its rank by ``|lora_A|`` among the layer's neurons, from 0
    (smallest) to 1. Random neurons give a median of about 0.5.

    Args:
        direction: The adapter's ``lora_A`` over the layer's neurons.
        verified: The layer's neurons with a VERIFIED pole.

    Examples:
        >>> got = loading(torch.tensor([0.1, 3.0, 0.2, 2.0]), [1, 3])
        >>> got["median_percentile"], got["share_of_norm"]
        (0.8333, 0.9962)
    """
    mags = direction.abs()
    order = mags.argsort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order))
    pct = [float(rank[i]) / (len(order) - 1) for i in verified]
    share = float((mags[verified] ** 2).sum() / (mags**2).sum()) if verified else None
    return {"verified": len(verified),
            "median_percentile": round(statistics.median(pct), 4) if pct else None,
            "share_of_norm": round(share, 4) if share is not None else None,
            "share_expected": round(len(verified) / len(order), 4)}  # fmt: skip


@main.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
def units(wiki_dir: Path) -> None:  # pragma: no cover - reads the registry and the adapters
    """Write the superposition files of the drawn poles, and every adapter's loadings.

    Args:
        wiki_dir: The registry that holds the VERIFIED records.
    """
    from safetensors.torch import load_file

    from openinterpretability.interference.keep import verified_records

    tensors = load_file(str(OUT / "adapters.safetensors"))
    layers = 1 + max(int(k.split(".")[1]) for k in tensors)
    verified: dict[int, set[int]] = {}
    for r in verified_records(wiki_dir, MODEL):
        ident = r.submission.identifier
        verified.setdefault(ident.layer, set()).add(ident.neuron_idx)
    rows = []
    for layer in range(layers):
        a = tensors[f"layers.{layer}.down_proj.lora_A"]
        rows.append({"table": "loading", "layer": layer, "norm": round(float(a.norm()), 6),
                     **loading(a, sorted(verified.get(layer, ())))})  # fmt: skip
    (OUT / "units").mkdir(parents=True, exist_ok=True)
    for i, (layer, sign) in enumerate(draw(layers)):
        unit = superposition(layer, tensors[f"layers.{layer}.down_proj.lora_A"], sign)
        name = f"L{layer}-{'pos' if sign > 0 else 'neg'}.json"
        (OUT / "units" / name).write_text(json.dumps(unit) + "\n")
        rows.append({"table": "unit", "order": i, "layer": layer, "sign": sign, "file": name})
    (OUT / "results.units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{len(rows)} rows; units in {OUT / 'units'}")


@main.command()
@click.option("--k", default=SPARSE_K, show_default=True, help="Entries of |lora_A| to keep.")
def sparse(k: int) -> None:  # pragma: no cover - reads the adapters
    """Write the drawn poles again, with all but the top ``k`` entries of ``|lora_A|`` zeroed.

    Args:
        k: How many entries of each direction to keep.
    """
    from safetensors.torch import load_file

    tensors = load_file(str(OUT / "adapters.safetensors"))
    layers = 1 + max(int(k_.split(".")[1]) for k_ in tensors)
    out = OUT / "units-sparse"
    out.mkdir(parents=True, exist_ok=True)
    for layer, sign in draw(layers):
        unit = superposition(layer, top_k(tensors[f"layers.{layer}.down_proj.lora_A"], k), sign)
        unit["source"] += f"; all but the top {k} entries of |lora_A| set to zero (#7022)"
        name = f"L{layer}-{'pos' if sign > 0 else 'neg'}.json"
        (out / name).write_text(json.dumps(unit) + "\n")
    click.echo(f"{layers} layers; sparse units in {out}")


@main.command("seed-units")
@click.option("--seed", type=int, required=True, help="The training seed of the adapter.")
def seed_units(seed: int) -> None:
    """Write the drawn ``down_proj`` poles of another seed's adapter, whole.

    The poles are those of SEED, so the arms compare at the same layers.

    Args:
        seed: The training seed, trained by ``train --seed``.
    """
    from safetensors.torch import load_file

    if seed == SEED:
        raise click.BadParameter(f"{SEED} is the first adapter: its command is `units`")
    out = seed_dir(seed)
    tensors = load_file(str(out / "adapters.safetensors"))
    layers = 1 + max(int(name.split(".")[1]) for name in tensors)
    (out / "units").mkdir(parents=True, exist_ok=True)
    for layer, sign in draw(layers):
        unit = superposition(layer, tensors[f"layers.{layer}.down_proj.lora_A"], sign)
        unit["source"] += f"; training seed {seed} (#7022)"
        name = f"L{layer}-{'pos' if sign > 0 else 'neg'}.json"
        (out / "units" / name).write_text(json.dumps(unit) + "\n")
    click.echo(f"{layers} layers; units in {out / 'units'}")


@main.command()
@click.option("--k", default=SPARSE_K, show_default=True, help="Entries of a direction to keep.")
def inputs(k: int) -> None:  # pragma: no cover - reads the adapters and the model's norms
    """Write the drawn poles of the gate_proj and up_proj adapters, dense and top ``k``.

    Args:
        k: How many entries of each sparse direction to keep.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import load_file

    tensors = load_file(str(OUT / "adapters.safetensors"))
    layers = 1 + max(int(name.split(".")[1]) for name in tensors)
    with safe_open(hf_hub_download(MODEL, "model.safetensors"), "pt") as weights:
        gains = [weights.get_tensor(f"model.layers.{i}.post_attention_layernorm.weight")
                 for i in range(layers)]  # fmt: skip
    for proj in ("gate_proj", "up_proj"):
        for layer, sign in draw(layers):
            whole = input_direction(tensors[f"layers.{layer}.{proj}.lora_A"], gains[layer])
            name = f"L{layer}-{'pos' if sign > 0 else 'neg'}.json"
            for folder, direction in ((proj, whole), (f"{proj}-sparse", top_k(whole, k))):
                unit = superposition(layer, direction, sign, proj)
                unit["source"] += "; times the norm's gain (#7022)"
                if folder != proj:
                    unit["source"] += f"; all but the top {k} entries set to zero"
                path = OUT / "units-input" / folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(unit) + "\n")
    click.echo(f"{layers} layers; units in {OUT / 'units-input'}")


if __name__ == "__main__":
    main()
