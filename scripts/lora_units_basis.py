"""How often one coordinate of each MLP space is active, for papers/lora-units (#7022).

The paper cuts adapter directions to 32 coordinates of the MLP's hidden space or its input.
This script measures the coordinates themselves. A coordinate has two poles, as a unit has.
A pole is active on a token when it is at least a quarter of its maximum.

It reads the audited layers of the base model on the first documents of the audits' corpus.
It writes one ``basis`` row per space to ``results.basis.jsonl``.

    uv run open-interpretability corpus --dataset pile-10k --first --ascii \\
        --out corpus.jsonl
    uv run python scripts/lora_units_basis.py --corpus corpus.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lora_units import MODEL, OUT, draw  # noqa: E402

DOCS, TOKENS = 100, 256  # documents read, and the tokens kept of each
LINE = 0.25  # a pole is active from this share of its maximum, as in the review
SPACES = {"hidden": "the MLP's hidden neurons", "input": "the MLP's input coordinates"}


def pole_shares(values: torch.Tensor) -> torch.Tensor:
    """The active share of both poles of each column, for the poles that ever fire.

    Args:
        values: One row per token and one column per coordinate.

    Examples:
        >>> values = torch.tensor([[4.0, -1.0], [1.0, -1.0], [0.5, -1.0], [-2.0, -0.1]])
        >>> pole_shares(values).tolist()
        [0.5, 0.25, 0.75]
    """
    shares = []
    for sign in (1, -1):
        pole = (sign * values.float()).clamp(min=0)
        top = pole.max(dim=0).values
        shares.append((pole >= LINE * top).float().mean(dim=0)[top > 0])
    return torch.cat(shares)


def basis_row(space: str, shares: torch.Tensor, tokens: int) -> dict:
    """The ``basis`` row of one space.

    Args:
        space: A key of ``SPACES``.
        shares: The active share of each of its poles, over the audited layers.
        tokens: The number of tokens read.
    """
    return {"table": "basis", "space": space, "poles": len(shares), "tokens": tokens,
            "mean_active_share": round(float(shares.mean()), 4),
            "median_active_share": round(float(shares.median()), 4)}  # fmt: skip


def record(model, layers: list[int]) -> dict[tuple[str, int], list[torch.Tensor]]:
    """Store both spaces of each layer as the model runs, without the text's first token.

    Args:
        model: The model.
        layers: The layers to record.

    Returns:
        The values by space and layer, one tensor per text. It fills as the model runs.
    """
    seen: dict[tuple[str, int], list[torch.Tensor]] = {
        (space, layer): [] for space in SPACES for layer in layers
    }

    def keep(values: list[torch.Tensor]):
        """A hook that adds a module's input to ``values``.

        Args:
            values: The list to fill.
        """
        return lambda _module, args: values.append(args[0][0, 1:].half())

    for layer in layers:
        mlp = model.model.layers[layer].mlp
        mlp.register_forward_pre_hook(keep(seen["input", layer]))
        mlp.down_proj.register_forward_pre_hook(keep(seen["hidden", layer]))
    return seen


@click.command()
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
def main(corpus: Path) -> None:  # pragma: no cover - reads the model
    """Measure both spaces at the audited layers, and write the rows.

    Args:
        corpus: The audits' corpus, one ``{"text": ...}`` per line.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    layers = sorted({layer for layer, _ in draw(len(model.model.layers))})
    seen = record(model, layers)
    texts = [json.loads(line)["text"] for line in corpus.open()][:DOCS]
    with torch.no_grad():
        for text in texts:
            model.model(tokenizer(text, return_tensors="pt").input_ids[:, :TOKENS])
    rows = []
    for space in SPACES:
        values = [torch.cat(seen[space, layer]) for layer in layers]
        shares = torch.cat([pole_shares(v) for v in values])
        rows.append(basis_row(space, shares, len(values[0])))
    (OUT / "results.basis.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo("\n".join(json.dumps(r) for r in rows))


if __name__ == "__main__":
    main()
