"""Test direct wording and individual links on each verified scale."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from openinterpretability.cli import _load_runner
from scripts.knowledge.benchmark import manifest
from scripts.knowledge.replay import install, raw
from scripts.knowledge.replicate import REPEATS, fresh


def probes(seed):
    """Swap the first prompt for reserved direct wording and retain city probes.

    Args:
        seed: World identifier.

    Returns:
        Direct and composed questions in subject order.
    """
    wording = iter(r["prompt"] for r in manifest() if r["kind"] == "direct")
    return [
        dict(q, prompt=next(wording)) if q["kind"] == "first" else q for q in list(fresh(seed))[4:]
    ]


def ablate(model, tok, folder, seed):
    """Measure direct transfer and remove each step on the common prompts.

    Args:
        model: Loaded transformer.
        tok: Tokenizer.
        folder: Run directory.
        seed: Assignment index.

    Returns:
        Correct counts for intact and disabled links.

    Raises:
        ValueError: Ablation did not restore destination logits.
    """
    rows = probes(seed)
    y = torch.tensor([r["options"].index(r["answer"]) for r in rows])
    p = load_file(str(folder / f"strict-{seed}.safetensors"), device=str(model.device))
    base = raw(model, tok, rows)
    result = dict(seed=seed, base=(base.argmax(1) == y).view(-1, 3).sum(0).tolist())
    # Removing either link should eliminate the composed write.
    for key in ("full", "first", "link"):
        patch = p if key == "full" else dict(p, **{key: torch.zeros_like(p[key])})
        with install(model, patch):
            scores = raw(model, tok, rows)
        result[key] = (scores.argmax(1) == y).view(-1, 3).sum(0).tolist()
        if key != "full" and not torch.equal(
            scores.view(-1, 3, 4)[:, 1:], base.view(-1, 3, 4)[:, 1:]
        ):
            raise ValueError("Ablation did not restore destination logits")
    return result


def run(folder, device):
    """Reload the independently tested model and score its saved branches.

    Args:
        folder: One verified scale.
        device: Torch device.

    Raises:
        ValueError: Direct or composition failure.
    """
    data = json.loads((folder / "replay.json").read_text())
    runner = _load_runner(data["model"], device, "float32")
    model = runner.model.eval().requires_grad_(False)
    rows = [ablate(model, runner.tokenizer, folder, s) for s in REPEATS]
    (folder / "transfer.json").write_text(json.dumps(rows) + "\n")
    if any(r["full"] != [100, 100, 100] or r["link"][0] != 100 for r in rows):
        raise ValueError("Direct or composition failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.folder, args.device)
