"""Freeze the trajectory first. Only a separate reporting pass sees evaluation data."""

import argparse
import json
from pathlib import Path

import torch

from openinterpretability.cli import _load_runner
from openinterpretability.interference.keep import verified_records

from .check import embedding, measure
from .data import MODEL, PLAN, groups, prepare
from .fit import design, detector, memit, merge_groups, pack, train
from .score import corpus, evaluate, load


def save(folder, name, p, **extra):
    """Save a self-contained local candidate without source text.

    Args:
        folder: Local root.
        name: Arm identifier.
        p: Parameters.
        **extra: Development checks and provenance.
    """
    path = folder / f"{name}.pt"
    torch.save(dict(p=p, **extra), path)
    print(path.name, extra.get("check", ""), flush=True)


def internal(model, data, p):
    """Use development controls only. The external gates cannot select a step.

    Args:
        model: Frozen model.
        data: Training and development splits.
        p: Candidate.
    """
    fit = evaluate(model, data["target"], p)
    dev = evaluate(model, data["dev"], p)
    text = corpus(model, data["internal"], p)
    safe = (
        dev["lost"] <= 0.01 * dev["base"]
        and text["kl"] <= 0.001
        and text["opened"] <= 0.001 * text["n"]
        and text["leak"] == 0
    )
    return dict(
        right=fit["right"], lost=dev["lost"], opened=text["opened"], kl=text["kl"], safe=safe
    )


def student(model, d, info, old, new, p):
    """Initialize a merged write from its parents, then cool and refit it.

    Args:
        model: Pythia.
        d: Target data.
        info: Per-fork features.
        old: Earlier partition.
        new: New partition.
        p: Earlier patch.
    """
    links = (new.T @ old > 0).float()
    start = links @ p["w"]
    return train(model, d, pack(info, new), start, soft=True)


def anneal(model, data, info, initial, out):
    """Reduce the cap, back off halfway after a failed step and stop at unit resolution.

    Args:
        model: Pythia.
        data: Fit and internal validation sets.
        info: Width detectors.
        initial: Separate units.
        out: Candidate folder.
    """
    p = initial
    g = torch.eye(len(p["k"]))
    caps = iter([*PLAN["widths"], 12, 6, 3, 1])
    cap = next(caps)
    index = 0
    while cap < g.size(1):
        new = merge_groups(info, g, cap)
        trial = student(model, data["target"], info, g, new, p)
        check = internal(model, data, trial)
        keep = check["right"] == 100 and check["safe"]
        save(out, f"step-{index:02}", trial, check=check, keep=keep, parent=g.size(1))
        index += 1
        if keep:
            p, g = trial, new
            cap = next(caps, 1)
        else:
            cap = (cap + g.size(1) + 1) // 2
    return g, p


def unchecked(model, data, info, teacher, out):
    """Repeat the schedule ignoring development interference.

    Args:
        model: Frozen network.
        data: Fit data.
        info: Detectors.
        teacher: Initial patch.
        out: Local directory.
    """
    p, g = teacher, torch.eye(len(teacher["w"]))
    cap_list = iter([*PLAN["widths"], 12, 6, 3, 1])
    cap = next(cap_list)
    j = 0
    while cap < g.size(1):
        new = merge_groups(info, g, cap)
        trial = student(model, data["target"], info, g, new, p)
        right = evaluate(model, data["target"], trial)["right"]
        save(out, f"unchecked-{j:02}", trial, keep=right == 100, parent=g.size(1))
        j += 1
        if right == 100:
            p, g = trial, new
            cap = next(cap_list, 1)
        else:
            cap = (cap + g.size(1) + 1) // 2


def controls(model, data, info, p, g, seed, out):
    """Compare joint, random, linear, from-scratch and last-MLP weight fits.

    Args:
        model: Pythia.
        data: Fit data.
        info: Width detectors.
        p: Teacher.
        g: Final partition.
        seed: Independent random draw.
        out: Candidate directory.
    """
    d = data["target"]
    x = info["raw"]
    wanted = design(p, x) @ p["w"]
    save(out, "memit", memit(model, data, info, p))
    # A joint fit learns one dense residual map on all examples at once.
    target = x[info["ix"]]
    ridge = target.T @ target + torch.eye(512)
    joint = torch.linalg.solve(ridge.double(), (target.T @ wanted[info["ix"]]).double()).float()
    save(
        out,
        "joint",
        dict(site="width", act="linear", k=torch.eye(512), b=torch.zeros(512), w=joint),
    )
    fresh = train(model, d, pack(info, g))
    save(out, "scratch", fresh)
    h = x @ fresh["k"].T
    w = torch.linalg.lstsq(h.double(), wanted.double(), driver="gelsd").solution.float()
    save(out, "ungated", dict(fresh, act="linear", w=w, b=torch.zeros_like(fresh["b"])))
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(fresh["w"].shape, generator=rng)
    save(out, "random", dict(fresh, w=noise * (fresh["w"].norm() / noise.norm())))
    unchecked(model, data, info, p, out)


def prune(model, data, info, p, out):
    """Restart from separate units. Drop whole questions the base already answers.

    Args:
        model: Frozen Pythia.
        data: Fitting and validation sets.
        info: Per-prefix coordinates.
        p: Teacher patch.
        out: Local output directory.
    """
    d = data["target"]
    full = torch.eye(len(info["ix"]))
    needed = d["base"][info["owner"]] == 0
    old = full[:, needed]
    reduced = dict(p, k=p["k"][needed], w=p["w"][needed], b=p["b"][needed])
    check = internal(model, data, reduced)
    save(out, "prune", reduced, check=check, keep=check["safe"] and check["right"] == 100)
    # With 57 errors, pair their decision positions before trying larger groups.
    for j, cap in enumerate([old.size(1) // 2, 25, 12, 6, 3, 1]):
        new = merge_groups(info, old, cap)
        trial = student(model, d, info, old, new, reduced)
        check = internal(model, data, trial)
        keep = check["safe"] and check["right"] == 100
        save(out, f"pair-{j}", trial, check=check, keep=keep, parent=old.size(1))
        if not keep:
            break
        old, reduced = new, trial
    return old, reduced


def fit_seed(runner, data, seed, out, q):
    """Freeze one fit and all its comparisons before reporting.

    Args:
        runner: Loaded model and tokenizer.
        data: Training and internal splits.
        seed: Key perturbation draw.
        out: One local directory per fit.
        q: Probe for the hook check.
    """
    model = runner.model
    out.mkdir(exist_ok=True)
    info = detector(data, "width", seed, model)
    eye = torch.eye(len(info["ix"]))
    teacher = train(model, data["target"], pack(info, eye))
    check = internal(model, data, teacher)
    verify = embedding(model, runner.tokenizer, teacher, q)
    save(
        out,
        "teacher",
        teacher,
        check=check,
        embed=verify,
        keep=check["right"] == 100 and check["safe"],
    )
    print(verify, flush=True)
    g, p = anneal(model, data, info, teacher, out)
    save(out, "unpruned", p)
    sparse, small = prune(model, data, info, teacher, out)
    if sparse.size(1) < g.size(1):
        g, p = sparse, small
    save(out, "final", p)
    controls(model, data, info, teacher, g, seed, out)
    layer = detector(data, "layer", seed, model)
    # Calibrate every activation to the same zero training-neighbour opening rate.
    for act in ("relu", "jump", "jumprelu", "square", "glu", "top1", "gelu"):
        control = train(model, data["target"], pack(layer, g, act))
        rate = int(((layer["neg"] @ control["k"].T + control["b"]) > 0).any(1).sum())
        save(out, "layer-" + act, control, calibration=rate)


def fit(runner, root):
    """Run all seeds using only the designated fit data.

    Args:
        runner: Frozen runner.
        root: Directory containing the unedited caches.
    """
    data = load(runner.model, root, ["target", "dev", "train", "bait_fit", "text_fit"])
    text = data["text_fit"]
    data["internal"] = {k: v[-4096:] for k, v in text.items()}
    data["text_fit"] = {k: v[:-4096] for k, v in text.items()}
    q = groups()["target"][0]
    for seed in PLAN["fits"]:
        fit_seed(runner, data, seed, root / str(seed), q)


def report(model, root, patch):
    """Write one full gate row per patch to standard output.

    Args:
        model: Pythia.
        root: Cache and fit folder.
        patch: Optional single candidate.
    """
    data = load(
        model, root, ["target", "rest", "gate", "lambada", "word", "bait_gate", "text_gate"]
    )
    # Only downstream writes are allowed. Every earlier neuron stays fixed.
    count_file = root / "verified.txt"
    if not count_file.exists():
        count_file.write_text(str(len(verified_records(Path("wiki"), MODEL))))
    count = int(count_file.read_text())
    if patch is None:
        base = dict(
            site="width", act="relu", k=torch.empty(0, 512), b=torch.empty(0), w=torch.empty(0, 512)
        )
        row = measure(model, data, base, count)
        print(json.dumps(dict(seed=0, arm="base", **row)), flush=True)
    files = [patch] if patch else sorted(root.glob("16*/*.pt"))
    for file in files:
        saved = torch.load(file, weights_only=True)
        p = saved.pop("p")
        row = measure(model, data, p, count)
        print(
            json.dumps(dict(seed=int(file.parent.name), arm=file.stem, **saved, **row)), flush=True
        )


def main():
    """Run from the repository root with an external scratch directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "fit", "report"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True)
    runner = _load_runner(MODEL, args.device, "float32")
    runner.model.eval().requires_grad_(False)
    if args.phase == "prepare":
        prepare(runner.model, runner.tokenizer, args.folder)
    elif args.phase == "fit":
        fit(runner, args.folder)
    else:
        report(runner.model, args.folder, args.patch)


if __name__ == "__main__":
    main()
