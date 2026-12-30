"""A second, separately frozen trial giving ordinary training tokens more weight."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openinterpretability.cli import _load_runner
from openinterpretability.interference.keep import sample_windows

from .data import MODEL, ROOT, read
from .fit import design
from .full import frozen, replay
from .full_data import FULL
from .full_export import export
from .full_keys import detectors
from .full_score import controls, measure
from .full_trials import training
from .run import internal
from .score import corpus, load

FILE = ROOT / "guard.safetensors"


def ordinary(model, tok, root):
    """Cache new training and reserved windows without reading any outputs.

    Args:
        model: Frozen original model.
        tok: Original tokenizer.
        root: Working directory.
    """
    windows = torch.cat(sample_windows(tok, 428 * 512, "corpus.jsonl"))
    if len(windows) != 428:
        raise ValueError("Missing required windows")
    for name, a, b in [("extra", 288, 352), ("fresh", 352, 428)]:
        x, z = read(model, list(windows[a:b]), True)
        torch.save(dict(x=x, z=z), root / f"{name}.pt")
        print(name, len(x), flush=True)


def weighted(model, d, neg, extra):
    """Whiten with 80 percent ordinary text by weight, excluding all evaluation tokens.

    Args:
        model: Frozen Pythia.
        d: Fitted inputs.
        neg: Original training negatives, ordinary text first.
        extra: Further training windows.
    """
    scale = model.gpt_neox.layers[-1].post_attention_layernorm.weight.cpu().double()
    arc = torch.cat([d["x"], neg[12288:]]).double()
    text = torch.cat([neg[:12288], extra]).double()
    mean = 0.2 * arc.mean(0) + 0.8 * text.mean(0)
    a = (arc - mean) / scale
    b = (text - mean) / scale
    moment = 0.2 * (a.T @ a) / len(a) + 0.8 * (b.T @ b) / len(b) + 0.005 * torch.eye(a.size(1))
    transform = torch.linalg.inv(torch.linalg.cholesky(moment)).T / scale[:, None]
    x = (torch.cat([arc, text]) - mean) @ transform
    return x.float(), mean, transform


def rollback(p, old, x):
    """Restore original detectors with new development openings.

    Args:
        p: Revised weights.
        old: First trial weights.
        x: Nearby development states.
    """
    changed = ((design(p, x) > 0) & (design(old, x) == 0)).any(0)
    for key in ("k", "b"):
        p[key][changed] = old[key][changed]
    return int(changed.sum())


def refit(model, root):
    """Keep the original assignments and outputs and change only the read weights.

    Args:
        model: Frozen original model.
        root: Scratch directory.
    """
    d = load(model, root, ["all_target"])["all_target"]
    data, neg = training(model, root, d)
    extra = torch.load(root / "extra.pt", weights_only=True)["x"]
    geo = weighted(model, d, neg, extra)
    t = torch.load(root / "teacher.pt", weights_only=True)
    ix = t["ix"][t["keep"]]
    tensors = {}
    for seed in FULL["seeds"]:
        out = root / str(seed)
        g = torch.load(out / "final.pt", weights_only=True)["g"]
        p = dict(detectors(geo, ix, g), w=frozen(seed)["w"])
        print("restored", rollback(p, frozen(seed), data["dev"]["x"]), flush=True)
        check = internal(model, data, p)
        print(seed, check, flush=True)
        torch.save(dict(p=p, check=check), root / f"guard-{seed}.pt")
        for key in ("k", "w", "b"):
            tensors[f"{seed}.{key}"] = p[key].contiguous()
    save_file(tensors, str(FILE))


def candidate(seed):
    """Return the second frozen fit from its own record.

    Args:
        seed: Grouping seed.
    """
    tensors = load_file(str(FILE))
    return dict(site="width", act="relu", **{k: tensors[f"{seed}.{k}"] for k in ("k", "w", "b")})


def report(model, root):
    """Check both ordinary text samples and both activations.

    Args:
        model: Unmodified Pythia.
        root: Cache directory.
    """
    data = controls(model, root)
    fresh = torch.load(root / "fresh.pt", weights_only=True)
    for act in ("relu", "jumprelu"):
        for seed in FULL["seeds"]:
            p = candidate(seed)
            if act == "jumprelu":
                p.update(act=act, w=p["w"] / 2)
            result = measure(model, data, p)
            more = corpus(model, fresh, p)
            result["flags"]["fresh_text"] = (
                more["kl"] <= 0.001 and more["opened"] <= 0.001 * more["n"] and more["leak"] == 0
            )
            result["passed"] = all(result["flags"].values())
            print(
                json.dumps(dict(seed=seed, arm="guard-" + act, extra_text=more, **result)),
                flush=True,
            )


def main():
    """Reproduce the separate guard trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "fit", "report", "export", "replay"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--jump", action="store_true", help="Export or replay JumpReLU")
    args = parser.parse_args()
    folder = args.root / ("jump" if args.jump else "guard")
    # Keep the original checkpoint available for an independent first-trial replay.
    if args.phase == "replay":
        replay(folder, args.device)
        return
    runner = _load_runner(MODEL, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    if args.phase == "prepare":
        ordinary(model, runner.tokenizer, args.root)
    elif args.phase == "export":
        for seed in FULL["seeds"]:
            p = candidate(seed)
            if args.jump:
                p.update(act="jumprelu", w=p["w"] / 2)
            export(
                model.cpu(),
                runner.tokenizer,
                p,
                folder / f"export-{seed}",
            )
    else:
        {"fit": refit, "report": report}[args.phase](model, args.root)


if __name__ == "__main__":
    main()
