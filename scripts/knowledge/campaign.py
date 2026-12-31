"""Compare full, removed and cumulative weights on independently encoded facts."""

import json
import random

import torch
from safetensors.torch import load_file

from scripts.knowledge.baseline import logits
from scripts.knowledge.compare import prepare, subset
from scripts.knowledge.frontier import locked
from scripts.knowledge.local import response
from scripts.knowledge.methods import SEEDS
from scripts.knowledge.replicate import REPEATS
from scripts.knowledge.trials import causal, corrections, cumulative, features, predict, states


def original(d, rows, folder):
    """Trace the rejected first intervention by removing each active unit.

    Args:
        d: Model cache.
        rows: Canonical items.
        folder: Frozen directory.

    Raises:
        ValueError: Overlapping writes require explicit rescoring.
    """
    data, base, groups = prepare(d, rows, "final")
    results = []
    for p in locked(folder):
        h = response(p, data, p["threshold"])
        z = data["z"] + p["strength"] * (h @ p["w"])
        hit = logits(data, z).argmax(1) == data["y"]
        # A row with a single nonzero contribution returns to baseline on deletion.
        if int(h.ne(0).sum(1).max()) > 1:
            raise ValueError("Overlapping writes require explicit rescoring")
        lost = ((hit & ~base).float() @ h.ne(0).float()).int()
        fixed = ((~hit & base).float() @ h.ne(0).float()).int()
        shuffled = torch.randperm(len(lost), generator=torch.Generator().manual_seed(p["seed"]))
        results.append(
            dict(
                seed=p["seed"],
                lost=lost.tolist(),
                restored=fixed.tolist(),
                batches=prefixes(p, d),
                random10=int(lost[shuffled[:10]].sum()),
            )
        )
    (folder / "first_removals.json").write_text(json.dumps(results) + "\n")


def protected(p, d):
    """Check both kinds of nearby items, including during intermediate steps.

    Args:
        p: Composition branch.
        d: Original inputs.

    Returns:
        Counts before and after intervention by role.
    """
    a, b = features(p, d)
    y = d["y"]
    old = logits(d, d["z"]).argmax(1) == y
    new = predict(p, d, a, b) == y
    result = {}
    for j, key in enumerate(
        (
            "train",
            "practice",
            "direct",
            "wording",
            "reverse",
            "apply",
            "chain",
            "distractor",
            "near",
            "exception",
        )
    ):
        before, after = old[j::10], new[j::10]
        result[key] = [int(before.sum()), int(after.sum()), int((before & ~after).sum())]
    # If all activations are zero on the controls then every subset is also silent.
    result["control_activations"] = int(a.reshape(100, 10, -1)[:, 8:].ne(0).sum())
    return result


def experiment(p, data, d, seed):
    """Repeat causal, retention, order and replacement checks.

    Args:
        p: Fitted parameters.
        data: Destination questions.
        d: Original benchmark.
        seed: Fit identifier.

    Returns:
        Causal, cumulative and protection measurements.
    """
    tests = causal(p, data, seed)
    # A same-norm control reassigns every latent coordinate.
    shift = random.Random(seed).randint(1, 3)
    random_patch = dict(p, first=p["first"].roll(shift, 1))
    a, b = features(p, data)
    random_choice = predict(random_patch, data, a, b)
    tests["random_correct"] = int((random_choice == data["y"])[4:].sum())
    return dict(
        seed=seed,
        tests=tests,
        corrections=corrections(p, data, seed),
        cumulative=cumulative(p, data, seed),
        original=protected(p, d),
    )


def series(d, tok, emb, rows, folder, suites):
    """Load sealed parameters for both experiments.

    Args:
        d: Original cache with token embeddings.
        tok: Tokenizer.
        emb: Input matrix.
        rows: Original manifest.
        folder: Sealed directory.
        suites: The two sets of unedited residuals and their question lists.
    """
    original(d, rows, folder)
    for name, seeds in [("pair", SEEDS), ("strict", REPEATS)]:
        z, worlds = suites[name]
        results = []
        for seed, questions in zip(seeds, worlds, strict=True):
            p = load_file(str(folder / f"{name}-{seed}.safetensors"))
            data = states(d, tok, emb, questions, z)
            results.append(experiment(p, data, d, seed))
        (folder / f"{name}.json").write_text(json.dumps(results) + "\n")


def prefixes(p, d):
    """Stop on the first lost near or exception answer of the initial recipe.

    Args:
        p: Sealed initial candidate.
        d: Unedited cache in canonical order.

    Returns:
        Scores through the first failed prefix.
    """
    ix = [10 * i + j for i in range(100) for j in (2, 8, 9)]
    data = subset(d, ix)
    base = logits(data, data["z"]).argmax(1) == data["y"]
    order = list(range(100))
    random.Random(p["seed"]).shuffle(order)
    records = []
    for n in (1, 10, 100):
        patch = dict(p, k=p["k"][order[:n]], w=p["w"][order[:n]])
        h = response(patch, data, p["threshold"])
        pred = logits(data, data["z"] + p["strength"] * (h @ patch["w"])).argmax(1)
        hit = pred == data["y"]
        lost = int((base & ~hit).view(-1, 3)[:, 1:].sum())
        records.append(dict(n=n, lost=lost, direct=int(hit[::3][order[:n]].sum())))
        if lost:
            break
    return records


def direct(d, rows, folder):
    """Score fresh assignments on held-out direct wording and delete a single fact.

    Args:
        d: Model cache.
        rows: Original benchmark.
        folder: Frozen checkpoints.
    """
    from scripts.knowledge.replicate import fresh

    data = subset(d, [i for i, r in enumerate(rows) if r["kind"] == "direct"])
    base = logits(data, data["z"]).argmax(1)
    results = []
    for seed in REPEATS:
        p = load_file(str(folder / f"strict-{seed}.safetensors"))
        facts = [q for q in fresh(seed) if q["kind"] == "first"]
        y = torch.tensor([q["options"].index(q["answer"]) for q in facts])
        a, b = features(p, data)
        choices = predict(p, data, a, b)
        # Select a repaired answer to ensure the deletion is observable.
        j = int(torch.where((base != y) & (choices == y))[0][0])
        changed = p["first"].clone()
        changed[j].zero_()
        removed = predict(dict(p, first=changed), data, a, b)
        results.append(
            dict(
                seed=seed,
                base=int((base == y).sum()),
                edited=int((choices == y).sum()),
                deleted=j,
                restored=bool(removed[j] == base[j]),
                other=int((removed != choices).sum()) - int(removed[j] != choices[j]),
            )
        )
    (folder / "direct.json").write_text(json.dumps(results) + "\n")
