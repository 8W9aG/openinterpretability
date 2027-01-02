"""Replay the selected ARC repair and test transfer outside selection."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from openinterpretability.capability.definitions import arc_prompt

from .data import groups
from .full_data import partitions
from .full_export import reload_export
from .physics_testbed import fresh
from .priority import capture
from .score import apply_patch, marks, read_events, totals
from .transfer import normalized, questions

WORDS = Path(__file__).with_name("priority_run") / "paraphrases.txt"


def holdout(path):
    """Keep the previous exact-stem exclusion rule for Challenge.

    Args:
        path: Pinned Challenge test parquet.
    """
    seen = {normalized(q) for s in ("train", "validation", "test") for q in questions(s)}
    yield "challenge", [q for q in questions("test", path) if normalized(q) not in seen]
    yield "physics", fresh()
    rows = next(partitions())[1]
    stems = WORDS.read_text().splitlines()
    yield (
        "paraphrase",
        [replace(q, context=arc_prompt(s)) for q, s in zip(rows[500:524], stems, strict=True)],
    )
    yield "remaining", groups()["lambada"][1000:]
    yield "word", dict(partitions())["word"][500:]


def compare(data, values):
    """Count losses and preserve paired correctness in original order.

    Args:
        data: Unchanged predictions and labels.
        values: Token scores after editing.
    """
    before = data["base"].bool()
    hit, standard = marks(data, values)
    result = dict(
        n=len(hit),
        base=int(before.sum()),
        right=int(hit.sum()),
        gained=int((~before & hit.bool()).sum()),
        lost=int((before & ~hit.bool()).sum()),
        before="".join(map(str, before.int().tolist())),
        after="".join(map(str, hit.tolist())),
    )
    if standard is not None:
        result.update(standard=int(standard.sum()), standard_base=int(data["standard"].sum()))
        for key, terms in (("original", data["values"]), ("edited", values)):
            scores = totals(data, terms)
            # Each option is scored in isolation. Reversing affects tie-breaking only.
            winner = scores.size(1) - 1 - scores.flip(1).argmax(1)
            result[key + "_reversed"] = int((winner == data["right"]).sum())
    return result


def test_patch(model, data, patch):
    """Project changed residuals and leave the original state intact.

    Args:
        model: Base Pythia.
        data: Cached base states.
        patch: Selected detector and output weights.
    """
    delta, _ = apply_patch(data, patch, model)
    rows = delta.ne(0).any(1).nonzero().flatten()
    values = data["values"].clone()
    selected, prediction = read_events(model, data, data["z"] + delta, rows)
    values[selected] = prediction
    return dict(changed=len(rows), **compare(data, values))


def validate(runner, folder):
    """Replay from disk, remove the added layer and repeat all original prompts.

    Args:
        runner: Original Pythia and tokenizer.
        folder: Completed selection and pinned test file.
    """
    best = json.loads((folder / "selection.json").read_text())[0]
    if not best["seeds"]:
        raise ValueError("No edit selected")
    model, tokenizer = reload_export(folder / "checkpoint", runner.model.device)
    block = model.gpt_neox.layers[-1].mlp
    patch = dict(
        site="width",
        act=block.act,
        k=block.read.weight.cpu(),
        b=block.read.bias.cpu(),
        w=block.write.weight.T.contiguous().cpu(),
    )
    edited = SimpleNamespace(model=model, tokenizer=tokenizer)
    target = torch.load(folder / "target.pt", weights_only=True)
    result = {"target": test_patch(runner.model, target, patch)}
    # Replay every prefix using actual widened weights before removing them.
    rows = next(partitions())[1]
    replay = capture(edited, rows, True)
    result["export"] = compare(target, replay["values"])
    layer = model.gpt_neox.layers[-1]
    layer.mlp = layer.mlp.original
    restored = capture(edited, rows, True)
    result["rollback"] = torch.equal(target["values"], restored["values"])
    for name, questions_ in holdout(folder / "test.parquet"):
        data = capture(runner, questions_, name != "remaining")
        result[name] = test_patch(runner.model, data, patch)
        print(name, result[name]["right"], flush=True)
    (folder / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
