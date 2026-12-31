"""Evaluate a frozen reader on a separate split and generated problems."""

import argparse
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

from openinterpretability.capability.definitions import (
    Question,
    arc_prompt,
    arc_question,
)
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.arc_anneal.reader import load_reader, predict
from scripts.arc_anneal.transfer import empty, normalized, paired, questions

HASHES = {
    "validation": "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    "train": "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
}


def challenge(folder, split):
    """Verify the source parquet before extracting ARC items.

    Args:
        folder: Data directory.
        split: Challenge split.
    """
    import pyarrow.parquet as pq

    path = folder / f"{split}.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
        raise ValueError("Unexpected Challenge file")
    return [arc_question(r) for r in pq.read_table(path).to_pylist()]


def heldout(folder):
    """Remove normalized stems seen in any earlier ARC experiment.

    Args:
        folder: Challenge data directory.
    """
    seen = {normalized(q) for s in ("train", "validation", "test") for q in questions(s)}
    seen.update(map(normalized, challenge(folder, "train")))
    seen.update(map(normalized, questions("test", folder / "test.parquet")))
    return [q for q in challenge(folder, "validation") if normalized(q) not in seen]


def generated():
    """Make 90 quantitative items with matched options for different operations."""
    rng = random.Random(16314)
    rows = []
    # Each triple shares its numbers and alternatives. The requested quantity changes.
    for a, b in rng.sample([(i, j) for i in range(8, 21) for j in range(2, 7) if i != 2 * j], 30):
        texts = [
            f"A lamp draws {a} watts for {b} seconds. How many joules does it consume?",
            f"A rock starts at {a} degrees Celsius and warms by {b} degrees."
            " What is its final temperature in degrees Celsius?",
            f"A container and its water weigh {a} grams together."
            f" The empty container weighs {b} grams. What is the mass of the water in grams?",
        ]
        values = [a * b, a + b, a - b, a + 2 * b]
        if len(set(values)) != 4:
            raise ValueError("Duplicate numerical choices")
        order = list(range(4))
        rng.shuffle(order)
        choices = tuple(f" {values[k]}" for k in order)
        rows.extend(Question(arc_prompt(s), choices, order.index(j)) for j, s in enumerate(texts))
    return rows


def summarize(rows, predictions):
    """Require positive paired gains over all three predeclared controls.

    Args:
        rows: Held-out labels.
        predictions: Choices by method.
    """
    gold = torch.tensor([q.right for q in rows])
    hits = {k: torch.tensor(v) == gold for k, v in predictions.items()}
    comparisons = {k: paired(hits["assisted"], v) for k, v in hits.items() if k != "assisted"}
    passed = all(
        comparisons[k]["gained"] > comparisons[k]["lost"] and comparisons[k]["p"] < 0.05
        for k in ("base", "blank", "swapped")
    )
    return dict(
        n=len(rows),
        right={k: int(v.sum()) for k, v in hits.items()},
        pairs=comparisons,
        passed=passed,
        choices=predictions,
    )


def run(folder, runner, reader):
    """Keep each evaluation set and its controls separate.

    Args:
        folder: Data and results directory.
        runner: Base runner.
        reader: Frozen model and tokenizer.
    """
    for name, rows in [("validation", heldout(folder)), ("generated", generated())]:
        print(name, len(rows), flush=True)
        original = predict(rows, runner, reader)
        pred = {k: [v[k] for v in original] for k in original[0]}
        swapped = [replace(q, context=rows[i - 1].context) for i, q in enumerate(rows)]
        for key, items in [("blank", empty(rows)), ("swapped", swapped)]:
            print(name, key, flush=True)
            pred[key] = [r["assisted"] for r in predict(items, runner, reader)]
        result = summarize(rows, pred)
        (folder / f"{name}.json").write_text(json.dumps(result) + "\n")
        print(name, result["right"], result["pairs"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    base = _load_runner(MODEL, args.device, "float32")
    base.model.eval().requires_grad_(False)
    run(args.folder, base, load_reader(args.device))
