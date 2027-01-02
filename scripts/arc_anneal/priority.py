"""Select a reversible Pythia edit by losses, fitted answers and wording transfer."""

import json

import torch

from .constrain import constrain
from .data import examples, groups, read
from .full_data import FULL, partitions
from .full_export import export
from .score import base, evaluate
from .text_guard import candidate


def panels():
    """Keep selection separate from the final tests."""
    for name, rows in partitions():
        if name == "target":
            yield name, rows
        if name == "word":
            yield "devword", rows[:500]
    controls = groups()
    yield "near", controls["gate"]
    yield "language", controls["lambada"][:1000]


def capture(runner, rows, stop):
    """Cache the inputs and outputs of the last block for one panel.

    Args:
        runner: Loaded base model and tokenizer.
        rows: Multiple choice or greedy questions.
        stop: Include the ARC newline and score by log probability.
    """
    seqs, data = examples(rows, runner.tokenizer, stop)
    data["x"], data["z"] = read(runner.model, seqs)
    data["greedy"] = not stop
    base(runner.model, data)
    return data


def branch(seeds, shift):
    """Combine independent detector banks into a single parallel MLP.

    Args:
        seeds: Nonempty collection of saved assignments.
        shift: Additive change to the detector biases.
    """
    banks = [candidate(seed) for seed in seeds]
    params = {k: torch.cat([p[k] for p in banks]) for k in ("k", "w", "b")}
    # Convert ReLU writes to JumpReLU and average across banks.
    params["w"] /= 2 * len(banks)
    params["b"] += shift
    return dict(site="width", act="jumprelu", **params)


def rank(record):
    """Order candidates without allowing gains to compensate for losses.

    Args:
        record: Configuration and development scores.
    """
    scores = record["scores"]
    lost = sum(scores[name]["lost"] for name in ("target", "near", "language"))
    return (
        lost,
        -scores["target"]["right"],
        -scores["devword"]["right"],
        len(record["seeds"]),
        abs(record["shift"]),
    )


def select(runner, folder, *, project=False):
    """Write a decision before loading any evaluation panels.

    Args:
        runner: Unmodified Pythia.
        folder: Fresh directory for this run.
        project: Close nearby openings using the first pass caches.
    """
    seeds = FULL["seeds"]
    records = [dict(seeds=[], shift=0, scores={})]
    for bank in [[s] for s in seeds] + [seeds]:
        for shift in (-0.2, 0, 0.2):
            records.append(dict(seeds=bank, shift=shift, scores={}))
    patches = [branch(r["seeds"], r["shift"]) for r in records[1:]]
    if project:
        target, near = [
            torch.load(folder / f"{name}.pt", weights_only=True)["x"] for name in ("target", "near")
        ]
        for patch in patches:
            constrain(patch, target, near)
    for name, rows in panels():
        path = folder / f"{name}.pt"
        if not path.exists():
            torch.save(capture(runner, rows, name != "language"), path)
        data = torch.load(path, weights_only=True)
        correct = int(data["base"].sum())
        records[0]["scores"][name] = dict(right=correct, lost=0)
        for item, patch in zip(records[1:], patches, strict=True):
            item["scores"][name] = evaluate(runner.model, data, patch)
        print(name, [r["scores"][name]["right"] for r in records], flush=True)
    # Index the original patch list before sorting the published table.
    best = min(records, key=rank)
    index = records.index(best)
    records.sort(key=rank)
    (folder / "selection.json").write_text(json.dumps(records) + "\n")
    if best["seeds"]:
        patch = patches[index - 1]
        export(runner.model, runner.tokenizer, patch, folder / "checkpoint")
    return best
