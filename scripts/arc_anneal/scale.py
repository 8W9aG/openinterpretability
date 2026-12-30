"""Prepare, fit, freeze and independently score the nested ARC experiment."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openinterpretability.capability.definitions import ARC_EASY, ARC_EASY_STOP
from openinterpretability.capability.run import read_items, score_items
from openinterpretability.cli import _load_runner

from .check import measure
from .data import MODEL, PLAN, ROOT
from .scale_data import SCALE, prepare
from .scale_fit import fit
from .score import load

WEIGHTS = ROOT / "scale.safetensors"
CHOICES = ROOT / "scale-choices.json"


def freeze(root):
    """Save only the selected tensors and decisions before reporting.

    Args:
        root: Scratch directory containing all fits.
    """
    choices = {}
    tensors = {}
    for seed in PLAN["fits"] + SCALE["fits"]:
        out = root / str(seed)
        name = "pruned" if seed in PLAN["fits"] else json.loads((out / "choice.json").read_text())
        p = torch.load(out / f"{name}.pt", weights_only=True)["p"]
        choices[str(seed)] = dict(name=name, act=p["act"])
        for key in ["k", "b", "w"]:
            tensors[f"{seed}.{key}"] = p[key].contiguous()
    save_file(tensors, str(WEIGHTS))
    CHOICES.write_text(json.dumps(choices, indent=2) + "\n")


def selected(seed):
    """Read independent final weights without the local training directory.

    Args:
        seed: Recorded fit identifier.
    """
    choice = json.loads(CHOICES.read_text())[str(seed)]
    weights = load_file(str(WEIGHTS))
    return choice["name"], dict(
        site="width", act=choice["act"], **{k: weights[f"{seed}.{k}"] for k in ("k", "b", "w")}
    )


def hook(p, device):
    """Bind one independent patch to its own callback.

    Args:
        p: Saved width weights.
        device: Model device.
    """
    k, b, w = [p[key].to(device) for key in ("k", "b", "w")]

    def add(_module, args, output):
        """Add a previously frozen write at the actual last MLP.

        Args:
            _module: Last feed-forward layer.
            args: Model inputs.
            output: Original MLP output.
        """
        v = args[0] @ k.T + b
        h = v.relu() if p["act"] == "relu" else (v + 1) * (v > 0)
        return output + h @ w

    return add


def replay(model, tok):
    """Run complete forward passes with a width hook, including JumpReLU.

    Args:
        model: Unchanged Pythia.
        tok: Original tokenizer.
    """
    for seed in PLAN["fits"] + SCALE["fits"]:
        name, p = selected(seed)
        ids = (PLAN if seed in PLAN["fits"] else SCALE)["test"]
        handle = model.gpt_neox.layers[-1].mlp.register_forward_hook(hook(p, model.device))
        scores = {}
        try:
            for test in (ARC_EASY_STOP, ARC_EASY):
                items = read_items(test)
                scores[test.name] = score_items(model, tok, test, [items[i] for i in ids])
        finally:
            handle.remove()
        print(json.dumps(dict(seed=seed, arm=name, answers=scores)), flush=True)


def controls(model, root, size):
    """Load held-out questions only in the separate reporting phase.

    Args:
        model: Unmodified model.
        root: Local directory.
        size: Small or large sample.
    """
    prefix = "scale_" if size == "large" else ""
    names = dict(
        target=prefix + "target",
        rest=prefix + "rest",
        gate="scale_" + size,
        fresh="scale_" + size + "_fresh",
        word=prefix + "word",
        lambada="lambada",
        bait_gate=prefix + "bait_gate",
        text_gate="text_" + size,
    )
    cached = load(model, root, names.values())
    return {key: cached[name] for key, name in names.items()}


def report(model, root):
    """Apply the same external checks and replace the firing proxy with necessity.

    Args:
        model: Frozen Pythia.
        root: Local directory.
    """
    # Same reference snapshot and causal ordering as the original paper.
    count = json.loads((ROOT / "results.jsonl").read_text().splitlines()[0])["verified"]
    for size, seeds in [("small", PLAN["fits"]), ("large", SCALE["fits"])]:
        data = controls(model, root, size)
        for seed in seeds:
            name, frozen = selected(seed)
            for file in sorted((root / str(seed)).glob("*.pt")):
                row = torch.load(file, weights_only=True)
                p = row.pop("p")
                chosen = file.stem == name
                if chosen and any(not torch.equal(p[k], frozen[k]) for k in ("k", "w", "b")):
                    raise ValueError("Selection changed")
                result = measure(model, data, p, count)
                # Keep raw measurements but test the new sample size and the stricter sharing rule.
                flags = result["flags"]
                n = result["scores"]["target"]["n"]
                flags["fit"] = result["scores"]["target"]["right"] == n
                flags["size"] = len(p["w"]) <= n // 2
                flags["sharing"] = row["development"]["private"] == 0
                fresh = result["scores"]["fresh"]
                flags["fresh"] = fresh["lost"] <= 0.01 * fresh["base"]
                result["passed"] = all(flags.values())
                print(
                    json.dumps(dict(seed=seed, arm=file.stem, chosen=chosen, **row, **result)),
                    flush=True,
                )


def main():
    """Use an original preparation cache with no prior fit directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "fit", "freeze", "report", "replay"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.root)
        return
    runner = _load_runner(MODEL, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    if args.phase == "prepare":
        prepare(model, runner.tokenizer, args.root)
    elif args.phase == "fit":
        fit(model, args.root)
    elif args.phase == "report":
        report(model, args.root)
    else:
        replay(model, runner.tokenizer)


if __name__ == "__main__":
    main()
