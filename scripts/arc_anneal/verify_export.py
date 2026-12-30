"""Repeat all full-set gates from local exports and cached original states."""

import argparse
import json
from pathlib import Path

import torch

from .full_data import FULL
from .full_export import reload_export
from .full_score import controls, measure
from .score import corpus


def verify(root, device, folder):
    """Read no training assignments, frozen patch files or previous scores.

    Args:
        root: Original cached states and exported models.
        folder: Export directory name.
        device: Device for vocabulary projection.
    """
    fresh = torch.load(root / "fresh.pt", weights_only=True)
    # Reuse only the original states across exports. Each model supplies its own weights.
    data = None
    for seed in FULL["seeds"]:
        model, _ = reload_export(root / folder / f"export-{seed}", device)
        block = model.gpt_neox.layers[-1].mlp
        p = dict(
            site="width",
            act=block.act,
            k=block.read.weight.cpu(),
            b=block.read.bias.cpu(),
            w=block.write.weight.T.contiguous().cpu(),
        )
        if data is None:
            data = controls(model, root)
        result = measure(model, data, p)
        more = corpus(model, fresh, p)
        result["flags"]["fresh_text"] = (
            more["kl"] <= 0.001 and more["opened"] <= 0.001 * more["n"] and more["leak"] == 0
        )
        result["passed"] = all(result["flags"].values())
        print(json.dumps(dict(seed=seed, extra_text=more, **result)), flush=True)
        del model, block


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--jump", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.device, "jump" if args.jump else "guard")
