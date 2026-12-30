"""Use fitted questions and development controls only to choose the 500-question patch."""

import json

import torch
from torch.nn import functional as F

from .fit import detector, merge_groups, pack, train
from .pivotal import removals, subset
from .replay import frozen
from .run import internal
from .scale_data import SCALE
from .score import load


def summary(model, data, p):
    """Record the separate sharing tests and the development decisions.

    Args:
        model: Frozen model.
        data: Fit and development controls.
        p: Candidate weights.
    """
    check = internal(model, data, p)
    _, audit = removals(model, data["target"], p)
    private = sum(len(a["lost"]) < 2 for a in audit)
    failures = sum(
        [
            not check["safe"],
            check["right"] != len(data["target"]["right"]),
            private > 0,
            len(audit) > len(data["target"]["right"]) // 2,
        ]
    )
    return dict(check, units=len(audit), private=private, failures=failures, audit=audit)


def record(model, data, out, name, p, **extra):
    """Store one candidate without any external scores.

    Args:
        model: Frozen model.
        data: Fitting cache.
        out: Seed directory.
        name: Arm name.
        p: Width patch.
        **extra: Training and pruning metadata.
    """
    row = summary(model, data, p)
    print(out.name, name, {k: v for k, v in row.items() if k != "audit"}, flush=True)
    torch.save(dict(p=p, development=row, **extra), out / f"{name}.pt")
    return rank(row, p, name)


def rank(row, p, name):
    """Break ties using the frozen criteria.

    Args:
        row: Development results.
        p: Patch.
        name: Fit identifier.
    """
    return (
        row["failures"],
        -row["right"],
        row["private"],
        row["units"],
        p["act"] != "relu",
        "scratch" in name,
    )


def original(model, data, out, seed):
    """Sequentially prune the old fit and remeasure each surviving unit.

    Args:
        model: Frozen model.
        data: Original 100 questions and development controls.
        out: Local seed directory.
        seed: Original fit seed.
    """
    p = frozen(seed)
    record(model, data, out, "original", p)
    keep, steps = removals(model, data["target"], p, True)
    record(model, data, out, "pruned", subset(p, keep), keep=keep, steps=steps)


def balanced(info, initial, teacher, kept):
    """Anchor each neuron on two single-prefix questions before adding extra forks.

    Args:
        info: Candidate directions.
        initial: Separate units on originally missed questions.
        teacher: Fitted teacher patch.
        kept: Retained indices after sequential pruning.
    """
    selected = initial[:, kept]
    owners = info["owner"][selected.argmax(0)]
    single = owners.bincount()[owners] == 1
    writes = F.normalize(teacher["w"][kept])
    # Preserve compatible corrections. Each pair must have distinct owners.
    similarity = writes @ writes.T
    pool = single.nonzero().flatten().tolist()
    groups = []
    while len(pool) > 1:
        i = pool.pop(0)
        j = pool.pop(int(similarity[i, pool].argmax()))
        groups.append([i, j])
    # Spread the remaining forks, including an odd last question, across different pairs.
    available = list(range(len(groups)))
    for i in pool + (~single).nonzero().flatten().tolist():
        j = max(available, key=lambda j: float(similarity[i, groups[j]].sum()))
        groups[j].append(i)
        available.remove(j)
    return torch.stack([selected[:, indices].sum(1) for indices in groups], 1)


def tighten(p):
    """Narrow the active margin from 15% to 1% while fixing the unit response.

    Args:
        p: Fitted width candidate.
    """
    return dict(p, k=15 * p["k"], b=15 * p["b"] - 14)


def ridge_pack(info, g):
    """Minimise mean squared negative response plus a ridge under positive constraints.

    Args:
        info: Fit inputs and negative controls.
        g: Assignment matrix for balanced pairs.
    """
    neg = info["neg"].double()
    moment = neg.T @ neg / len(neg) + 0.1 * torch.eye(neg.size(1))
    inputs = info["x"][info["ix"]].double()
    dual = torch.linalg.solve(moment, inputs.T).T
    keys = torch.zeros_like(info["key"])
    # Supply one composite direction per group. Pack preserves the assigned responses.
    for column in g.T:
        ix = column.nonzero().flatten()
        gram = inputs[ix] @ dual[ix].T
        weights = torch.linalg.pinv(gram) @ torch.ones(len(ix), dtype=gram.dtype)
        keys[ix] = (weights[:, None] * dual[ix]).float()
    return pack(dict(info, key=keys), g)


def rate(info, p):
    """Count open training negatives with the folded input transform.

    Args:
        info: Negative training states.
        p: Fitted width weights.
    """
    x = info["neg"] * info["scale"] + info["mean"]
    return int(((x @ p["k"].T + p["b"]) > 0).any(1).sum())


def candidates(model, data, info, teacher, kept, groups, out):
    """Fit both activations with the same input directions and thresholds.

    Args:
        model: Frozen Pythia.
        data: Training and development sets.
        info: Normalised directions.
        teacher: Separate write vectors.
        kept: Surviving prefix indices.
        groups: Neurons assigned by question.
        out: Seed directory.
    """
    d = data["target"]
    ranks = {}
    for factor in [*SCALE["caps"], "balanced"]:
        if factor == "balanced":
            needed = d["base"][info["owner"]] == 0
            g = balanced(info, torch.eye(len(needed))[:, needed], teacher, kept)
        else:
            g = merge_groups(info, groups, groups.size(1) // factor)
        merged = pack(info, g)
        start = g[kept].T @ teacher["w"][kept]
        # Each arm begins at exactly the same opening rate on the same negatives.
        calibration = rate(info, merged)
        if factor == "balanced":
            ridge = ridge_pack(info, g)
        for act in ("relu", "jumprelu"):
            for mode in ("inherit", "scratch"):
                name = f"{factor}-{act}-{mode}"
                p = dict(merged, act=act)
                fit = (
                    train(model, d, p, start, soft=True)
                    if mode == "inherit"
                    else train(model, d, p)
                )
                ranks[name] = record(model, data, out, name, fit, calibration=calibration)
                if factor == "balanced":
                    tight = name.replace("balanced", "tight")
                    ranks[tight] = record(
                        model, data, out, tight, tighten(fit), calibration=calibration
                    )
                    variant = name.replace("balanced", "ridge")
                    new = dict(ridge, act=act, w=fit["w"])
                    ranks[variant] = record(
                        model, data, out, variant, new, calibration=rate(info, new)
                    )
    choice = min(ranks, key=ranks.get)
    (out / "choice.json").write_text(json.dumps(choice))
    print("selected", choice, flush=True)


def large(model, data, out, seed):
    """Prune before merging and assign all retained forks of a question together.

    Args:
        model: Frozen model.
        data: Training and development controls.
        out: Seed directory.
        seed: Key noise seed.
    """
    d = data["target"]
    info = detector(data, "width", seed, model)
    needed = d["base"][info["owner"]] == 0
    eye = torch.eye(len(needed))
    # Drop already correct questions before fitting separate neurons.
    initial = eye[:, needed]
    teacher = train(model, d, pack(info, initial))
    record(model, data, out, "teacher", teacher)
    kept, steps = removals(model, d, teacher, True)
    record(model, data, out, "reduced", subset(teacher, kept), keep=kept, steps=steps)
    owners = F.one_hot(info["owner"][needed][kept], num_classes=len(d["right"])).float()
    groups = initial[:, kept] @ owners[:, owners.any(0)]
    candidates(model, data, info, teacher, kept, groups, out)


def fit(model, root):
    """Keep the gate split out of the fit process.

    Args:
        model: Frozen Pythia.
        root: Original preparation plus scale caches.
    """
    data = load(model, root, ["dev", "text_fit", "train", "target"])
    text = data["text_fit"]
    data["internal"] = {k: v[-4096:] for k, v in text.items()}
    data["text_fit"] = {k: v[:-4096] for k, v in text.items()}
    for seed in [16262, 16263, 16264]:
        out = root / str(seed)
        out.mkdir(exist_ok=True)
        original(model, data, out, seed)
    data["target"] = load(model, root, ["scale_target"])["scale_target"]
    data["bait_fit"] = load(model, root, ["scale_bait_fit"])["scale_bait_fit"]
    for seed in SCALE["fits"]:
        out = root / str(seed)
        out.mkdir(exist_ok=True)
        large(model, data, out, seed)
