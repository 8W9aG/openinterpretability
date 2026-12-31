"""Lock a choice per seed from the development sweep alone."""

import hashlib
import json

import torch
from safetensors.torch import load_file, save_file

from scripts.knowledge.compare import measure, prepare, subset
from scripts.knowledge.methods import METHODS, SEEDS, fit

SAFETY = ("near", "exception")
TRANSFER = ("apply", "chain", "wording", "reverse", "distractor")


def variants(p):
    """Include a narrower scope ablation and all specified operating points.

    Args:
        p: One fitted branch.

    Yields:
        A branch, threshold and gain.
    """
    cuts = (0.55, 0.8, 0.93) if p["method"] in ("width", "concept", "hybrid") else (0.0,)
    variants = [p]
    if p["method"] == "hybrid":
        variants.append(dict(p, filters=p["filters"][:1].clone()))
    for arm in variants:
        for cut in cuts:
            for gain in (0.5, 1.0, 2.0):
                yield arm, cut, gain


def rank(stats, n, cut, gain):
    """Maximise lexicographic priorities, rejecting interference first.

    Args:
        stats: Development scores.
        n: Scalar count.
        cut: Threshold.
        gain: Write scale.

    Returns:
        The ordered selection criteria.
    """
    lost = sum(stats[k]["lost"] for k in SAFETY)
    transfer = sum(stats[k]["right"] for k in TRANSFER)
    return (-lost, stats["direct"]["right"], transfer, -n, cut, -gain)


def sweep(d, rows, seed, stream):
    """Compare every candidate for one seed.

    Args:
        d: Unedited activations.
        rows: Versioned inputs.
        seed: Assignment seed.
        stream: Output for the full curve.

    Returns:
        Selected settings and frozen tensors.

    Raises:
        ValueError: No candidate retained all development successes.
    """
    dev = prepare(d, rows, "dev")
    train = subset(d, [i for i, r in enumerate(rows) if r["split"] == "fit"])
    best = None
    for method in METHODS:
        p = fit(method, train, torch.arange(len(train["y"])), seed)
        for arm, cut, gain in variants(p):
            stats = measure(arm, dev, cut, gain)
            tensors = {k: v.contiguous() for k, v in arm.items() if isinstance(v, torch.Tensor)}
            n = sum(x.numel() for x in tensors.values())
            order = rank(stats, n, cut, gain)
            info = dict(seed=seed, method=method, threshold=cut, strength=gain, n=n)
            print(json.dumps(dict(info, stats=stats, rank=order)), file=stream, flush=True)
            if best is None or order > best[0]:
                best = (order, info, tensors)
    if best is None or best[0][0] < 0:
        raise ValueError("No candidate retained all development successes")
    return best[1:]


def freeze(d, rows, folder):
    """Store all tensor sets and digests before the reserved measurements.

    Args:
        d: Frozen model inputs.
        rows: Canonical manifest.
        folder: Run directory.
    """
    folder.mkdir(exist_ok=True, parents=True)
    choices = []
    with (folder / "curve.jsonl").open("w") as stream:
        for seed in SEEDS:
            info, tensors = sweep(d, rows, seed, stream)
            path = folder / f"{seed}.safetensors"
            save_file(tensors, str(path))
            info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            choices.append(info)
    (folder / "choices.json").write_text(json.dumps(choices, indent=2) + "\n")


def locked(folder):
    """Read back only frozen hybrid branches for independent verification.

    Args:
        folder: Frozen run directory.

    Yields:
        One validated patch per seed.

    Raises:
        ValueError: Candidate digest mismatch.
    """
    for info in json.loads((folder / "choices.json").read_text()):
        path = folder / f"{info['seed']}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Candidate digest mismatch")
        if info["method"] != "hybrid":
            raise ValueError("Expected a hybrid selection")
        yield dict(info, **load_file(str(path)))
