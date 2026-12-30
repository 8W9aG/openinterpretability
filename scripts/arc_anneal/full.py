"""Run the whole ARC fit, selection, evaluation and independent checkpoint replay."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openinterpretability.capability.definitions import ARC_EASY, ARC_EASY_STOP
from openinterpretability.capability.run import read_items, score_items
from openinterpretability.cli import _load_runner

from .data import MODEL, ROOT
from .fit import design
from .full_data import FULL, prepare
from .full_export import export, reload_export
from .full_fit import polish, teacher
from .full_repair import repair
from .full_score import controls, measure
from .full_trials import training, trial
from .pivotal import removals
from .run import internal
from .score import load

WEIGHTS = ROOT / "full.safetensors"


def read(path):
    """Load a local tensor dictionary without executable objects.

    Args:
        path: Run file.
    """
    return torch.load(path, weights_only=True)


def fit(model, root):
    """Fit every seed independently after the common teacher.

    Args:
        model: Unmodified Pythia.
        root: Scratch folder.
    """
    d = load(model, root, ["all_target"])["all_target"]
    t = teacher(model, d)
    torch.save(t, root / "teacher.pt")
    data, neg = training(model, root, d)
    ix = t["ix"][t["keep"]]
    for seed in FULL["seeds"]:
        out = root / str(seed)
        out.mkdir(exist_ok=True)
        trial(model, data, neg, t, seed, out)
        # Lower the required margin for answers that still lose.
        for act in ("relu", "jumprelu"):
            a = read(out / f"{act}.pt")
            p = a["p"]
            p["w"] = polish(model, d, ix, design(p, d["x"][ix]), p["w"])
            a["check"] = internal(model, data, p)
            torch.save(a, out / f"small-{act}.pt")
        repair(model, data, neg, t, seed, out)


def freeze(model, root):
    """Require fitted accuracy and two losses per neuron before opening reserved data.

    Args:
        model: Unmodified Pythia.
        root: Scratch directory.
    """
    d = load(model, root, ["all_target"])["all_target"]
    tensors = {}
    for seed in FULL["seeds"]:
        out = root / str(seed)
        a = read(out / "final.pt")
        p = a["p"]
        _, audit = removals(model, d, p)
        minimum = min(len(v["lost"]) for v in audit)
        print(seed, a["check"], minimum, flush=True)
        if minimum < 2 or not a["check"]["safe"] or a["check"]["right"] != 2376:
            raise ValueError("Development requirements failed")
        for key in ("k", "w", "b"):
            tensors[f"{seed}.{key}"] = p[key].contiguous()
    save_file(tensors, str(WEIGHTS))


def frozen(seed):
    """Read one frozen fit without training data.

    Args:
        seed: Assignment seed.
    """
    weights = load_file(str(WEIGHTS))
    return dict(site="width", act="relu", **{k: weights[f"{seed}.{k}"] for k in ("k", "b", "w")})


def report(model, root):
    """Measure all selected changes first, then comparisons.

    Args:
        model: Frozen model.
        root: Scratch directory.
    """
    data = controls(model, root)
    for seed in FULL["seeds"]:
        result = measure(model, data, frozen(seed))
        print(json.dumps(dict(seed=seed, arm="selected", **result)), flush=True)
    for seed in FULL["seeds"]:
        out = root / str(seed)
        for file in sorted(out.glob("*.pt")):
            if file.stem in ("final", "merged"):
                continue
            saved = read(file)
            p = saved.pop("p")
            saved.pop("g", None)
            result = measure(model, data, p, strict=file.stem == "final-jump")
            print(json.dumps(dict(seed=seed, arm=file.stem, **saved, **result)), flush=True)


def replay(root, device):
    """Replay all original questions from disk in benchmark order.

    Args:
        root: Scratch directory.
        device: Device for the independent inference run.
    """
    for seed in FULL["seeds"]:
        model, tok = reload_export(root / f"export-{seed}", device)
        for bench in (ARC_EASY_STOP, ARC_EASY):
            answers = score_items(model, tok, bench, read_items(bench))
            print(
                json.dumps(
                    dict(seed=seed, score=bench.name, right=answers.count("1"), answers=answers)
                ),
                flush=True,
            )
        del model


def main():
    """Select one experiment phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["prepare", "fit", "freeze", "report", "export", "replay", "comparisons"]
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    # Reload from disk before constructing any base runner, so replay is independent.
    if args.phase == "replay":
        replay(args.root, args.device)
        return
    runner = _load_runner(MODEL, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    if args.phase == "prepare":
        prepare(model, runner.tokenizer, args.root)
    elif args.phase == "comparisons":
        from .full_controls import report_controls

        report_controls(model, args.root)
    elif args.phase == "export":
        for seed in FULL["seeds"]:
            export(model.cpu(), runner.tokenizer, frozen(seed), args.root / f"export-{seed}")
    else:
        {"fit": fit, "freeze": freeze, "report": report}[args.phase](model, args.root)


if __name__ == "__main__":
    main()
