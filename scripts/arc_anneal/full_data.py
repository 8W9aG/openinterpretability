"""Prepare all ARC questions in the frozen order, keeping shared contexts together."""

import json
from dataclasses import replace

import torch

from openinterpretability.capability.definitions import ARC_EASY, arc_prompt
from openinterpretability.capability.run import read_items
from openinterpretability.interference.keep import sample_windows

from .data import ROOT, examples, groups, read
from .scale_data import SCALE

FULL = json.loads((ROOT / "full-plan.json").read_text())


def indices():
    """Append the remaining test questions in canonical order."""
    ids = SCALE["test"]
    return ids + [i for i in range(2376) if i not in ids]


def reword(i, q):
    """Use the recorded minimal edits and an instruction when none applies.

    Args:
        i: Position in nested order.
        q: ARC question.
    """
    if i < 500:
        return SCALE["wordings"][i]
    stem = q.context.removeprefix("Question: ").removesuffix("\nAnswer:")
    for a, b in FULL["substitutions"]:
        if a in stem:
            return stem.replace(a, b, 1)
    return FULL["fallback"] + stem


def partitions():
    """Use a separate cache for every prompt variant."""
    test = read_items(ARC_EASY)
    target = [test[j] for j in indices()]
    yield "target", target
    for name in ("bait_fit", "bait", "instruction"):
        rows = groups()["gate"] if name == "instruction" else target
        yield name, [replace(q, context=FULL[name].format(context=q.context)) for q in rows]
    yield "word", [replace(q, context=arc_prompt(reword(i, q))) for i, q in enumerate(target)]


def prepare(model, tok, root):
    """Cache unmodified prefix states alongside the original development splits.

    Args:
        model: Frozen model.
        tok: Original tokenizer.
        root: Original preparation folder.
    """
    for name, rows in partitions():
        seqs, info = examples(rows, tok, True)
        x, z = read(model, seqs)
        torch.save(dict(x=x, z=z, **info), root / f"all_{name}.pt")
        print(name, len(rows), len(x), flush=True)
    a, b = FULL["text"]
    windows = torch.cat(sample_windows(tok, b * 512, "corpus.jsonl"))
    if len(windows) != b:
        raise ValueError("Incomplete ordinary text sample")
    x, z = read(model, list(windows[a:b]), True)
    torch.save(dict(x=x, z=z), root / "all_text.pt")
    print("text", len(x), flush=True)
