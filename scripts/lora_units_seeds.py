"""Do adapters from different training seeds read the same thing? For papers/lora-units (#7022).

Three rank-1 LoRAs differ only in their training seed. At each layer and projection, this script
reads the scalar ``lora_A · x`` of each adapter on the same tokens of the base model. It compares
each pair of seeds in three ways: the cosine of the two directions, the correlation of the two
scalars, and the share of their strongest tokens that they have in common. As a baseline, the
entries of the second direction are shuffled.

It writes one ``pair`` row per layer, projection and pair of seeds to ``results.seeds.jsonl``,
and one ``summary`` row per projection and pair.

    uv run open-interpretability corpus --dataset pile-10k --first --ascii \\
        --out corpus.jsonl
    uv run python scripts/lora_units_seeds.py --corpus corpus.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lora_units import MODEL, OUT, PROJS, SEED, seed_dir  # noqa: E402
from scripts.lora_units_basis import DOCS, TOKENS  # noqa: E402

SEEDS = (SEED, 5167, 5168)
TOP = 0.01  # the share of tokens that count as a pole's strongest


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """The Pearson correlation of two scalars over the same tokens.

    Args:
        a: One value per token.
        b: One value per token.

    Examples:
        >>> round(correlation(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([5.0, 3.0, 1.0])), 4)
        -1.0
    """
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def top_overlap(a: torch.Tensor, b: torch.Tensor, share: float = TOP) -> float:
    """The share of the strongest tokens that ``a`` and ``b`` have in common, as a mean of poles.

    Args:
        a: One value per token.
        b: One value per token, with the same sign convention as ``a``.
        share: The share of tokens to take from each end.

    Examples:
        >>> a = torch.tensor([4.0, 3.0, 0.0, 0.0, -3.0, -4.0])
        >>> top_overlap(a, torch.tensor([4.0, 0.0, 3.0, 0.0, -3.0, -4.0]), 1 / 3)
        0.75
    """
    k = max(1, round(share * len(a)))
    found = [
        len(set((s * a).topk(k).indices.tolist()) & set((s * b).topk(k).indices.tolist())) / k
        for s in (1, -1)
    ]
    return statistics.mean(found)


def shuffled(direction: torch.Tensor, seed: int = SEED) -> torch.Tensor:
    """The same entries of ``direction`` in a random order, as a baseline.

    Args:
        direction: The adapter's ``lora_A``.
        seed: The seed of the order.

    Examples:
        >>> sorted(shuffled(torch.tensor([3.0, 1.0, 2.0])).tolist())
        [1.0, 2.0, 3.0]
    """
    order = torch.randperm(len(direction), generator=torch.Generator().manual_seed(seed))
    return direction[order]


def record(model, directions: dict[str, torch.Tensor]) -> dict[str, list[torch.Tensor]]:
    """Store each direction's scalar as the model runs, without the text's first token.

    It keeps no activations: those of every layer take several gigabytes.

    Args:
        model: The model.
        directions: One matrix per projection, by its name (``layers.3.up_proj``). Each column
            is one direction over the projection's input.

    Returns:
        The scalars by name, one tensor per text. It fills as the model runs.
    """
    seen: dict[str, list[torch.Tensor]] = {name: [] for name in directions}

    def keep(name: str):
        """A hook that adds the scalars of one projection.

        Args:
            name: The projection.
        """
        return lambda _module, args: seen[name].append(args[0][0, 1:].float() @ directions[name])

    for name in directions:
        _, layer, proj = name.split(".")
        module = getattr(model.model.layers[int(layer)].mlp, proj)
        module.register_forward_pre_hook(keep(name))
    return seen


def pair_row(one: torch.Tensor, two: torch.Tensor, baseline: torch.Tensor) -> dict:
    """Compare the scalars of two directions, and the first with the shuffled second.

    A direction and its negative are one adapter, so the overlap flips the second scalar when
    the correlation is negative.

    Args:
        one: The first direction's scalar, one value per token.
        two: The second direction's.
        baseline: The scalar of the shuffled second direction.
    """
    out = {}
    for name, other in (("", two), ("shuffled_", baseline)):
        r = correlation(one, other)
        out[name + "correlation"] = round(r, 4)
        out[name + "top_overlap"] = round(top_overlap(one, other if r >= 0 else -other), 4)
    return out


def summary_row(rows: list[dict]) -> dict:
    """The medians of one projection and one pair of seeds, without the signs.

    Args:
        rows: The ``pair`` rows, one per layer.
    """
    first = rows[0]
    keys = ("cosine", "correlation", "top_overlap", "shuffled_correlation", "shuffled_top_overlap")
    return {"table": "summary", "proj": first["proj"], "seeds": first["seeds"], "layers": len(rows),
            "flipped": sum(row["correlation"] < 0 for row in rows),
            **{f"median_{key}": round(statistics.median(abs(row[key]) for row in rows), 4)
               for key in keys}}  # fmt: skip


@click.command()
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
def main(corpus: Path) -> None:  # pragma: no cover - reads the model
    """Compare the adapters of each pair of seeds at every layer, and write the rows.

    Args:
        corpus: The audits' corpus, one ``{"text": ...}`` per line.
    """
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapters = {seed: load_file(str(seed_dir(seed) / "adapters.safetensors")) for seed in SEEDS}
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    names = [f"layers.{i}.{proj}" for i in range(len(model.model.layers)) for proj in PROJS]
    # The columns: one direction per seed, then the shuffled direction of each seed.
    found = {name: [adapters[seed][f"{name}.lora_A"].float() for seed in SEEDS] for name in names}
    seen = record(model, {name: torch.stack([*own, *map(shuffled, own)], dim=1)
                          for name, own in found.items()})  # fmt: skip
    texts = [json.loads(line)["text"] for line in corpus.open()][:DOCS]
    with torch.no_grad():
        for i, text in enumerate(texts, 1):
            model.model(tokenizer(text, return_tensors="pt").input_ids[:, :TOKENS])
            if i % 25 == 0:
                click.echo(f"read {i}/{len(texts)} documents", err=True)
    rows = []
    for name in names:
        x = torch.cat(seen[name])
        _, layer, proj = name.split(".")
        for i, j in combinations(range(len(SEEDS)), 2):
            cosine = torch.nn.functional.cosine_similarity(found[name][i], found[name][j], dim=0)
            rows.append({"table": "pair", "layer": int(layer), "proj": proj,
                         "seeds": [SEEDS[i], SEEDS[j]], "tokens": len(x),
                         "cosine": round(float(cosine), 4),
                         **pair_row(x[:, i], x[:, j], x[:, len(SEEDS) + j])})  # fmt: skip
    groups = [[r for r in rows if r["proj"] == proj and r["seeds"] == list(pair)]
              for proj in PROJS for pair in combinations(SEEDS, 2)]  # fmt: skip
    summaries = [summary_row(group) for group in groups]
    out = OUT / "results.seeds.jsonl"
    out.write_text("".join(json.dumps(row) + "\n" for row in [*summaries, *rows]))
    click.echo("\n".join(json.dumps(row) for row in summaries))


if __name__ == "__main__":
    main()
