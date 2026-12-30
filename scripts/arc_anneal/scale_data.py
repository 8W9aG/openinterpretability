"""Cache the nested ARC sample and separate follow-up controls."""

import json
from dataclasses import replace

import torch

from openinterpretability.capability.definitions import ARC_EASY, arc_prompt
from openinterpretability.capability.run import read_items
from openinterpretability.interference.keep import sample_windows

from .data import PLAN, ROOT, examples, groups, read

SCALE = json.loads((ROOT / "scale-inputs.json").read_text())


def questions():
    """Return the nested sample in its frozen order."""
    test = read_items(ARC_EASY)
    return [test[i] for i in SCALE["test"]]


def partitions():
    """Keep new controls separate between the two sample sizes."""
    original = groups()
    target = questions()
    yield "target", target
    for name in ["bait_fit", "bait_gate"]:
        yield name, [replace(q, context=SCALE[name].format(context=q.context)) for q in target]
    yield (
        "word",
        [replace(q, context=arc_prompt(w)) for q, w in zip(target, SCALE["wordings"], strict=True)],
    )
    # Repeat the original form and a fresh prompt for the same held-out questions.
    for j, size in enumerate(["small", "large"]):
        near = original["gate"][j::2]
        yield size, near
        yield (
            size + "_fresh",
            [replace(q, context=SCALE["near_" + size].format(context=q.context)) for q in near],
        )
    yield "rest", [q for i, q in enumerate(read_items(ARC_EASY)) if i not in SCALE["test"]]


def prepare(model, tok, root):
    """Reuse unchanged controls from the original preparation in the same directory.

    Args:
        model: Unmodified Pythia.
        tok: Original tokenizer.
        root: Local cache directory.
    """
    if SCALE["test"][:100] != PLAN["test"]:
        raise ValueError("The nested sample changed")
    # Original target, rest and wording files stay intact.
    for name, rows in partitions():
        path = root / f"scale_{name}.pt"
        if path.exists():
            continue
        seqs, info = examples(rows, tok, True)
        x, z = read(model, seqs)
        torch.save(dict(x=x, z=z, **info), path)
        print(name, len(rows), len(seqs), flush=True)
    windows = torch.cat(sample_windows(tok, 224 * 512, "corpus.jsonl"))
    if len(windows) != 224:
        raise ValueError("Need 224 full windows")
    for size in ("small", "large"):
        a, b = SCALE["windows"][size]
        x, z = read(model, list(windows[a:b]), True)
        torch.save(dict(x=x, z=z), root / f"text_{size}.pt")
        print(size, len(x), flush=True)
