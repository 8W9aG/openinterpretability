"""Report the full ARC gates without using any reserved data for selection."""

from .pivotal import removals
from .score import corpus, evaluate, load


def controls(model, root):
    """Read the full set of evaluation inputs.

    Args:
        model: Base Pythia.
        root: Directory of frozen states.
    """
    names = dict(
        target="all_target",
        near="gate",
        fresh="all_instruction",
        word="all_word",
        bait="all_bait",
        lambada="lambada",
        text="all_text",
    )
    data = load(model, root, names.values())
    return {k: data[v] for k, v in names.items()}


def checks(scores, text, n, audit):
    """Apply all thresholds, counting losses separately from gains.

    Args:
        scores: Outcomes per question set.
        text: Ordinary text measurements.
        n: Number of additional units.
        audit: Independent removals.
    """
    lam = scores["lambada"]
    return dict(
        kl=text["kl"] <= 0.001,
        passthrough=text["opened"] <= 0.001 * text["n"] and text["leak"] == 0,
        lambada=lam["lost"] <= 0.001 * lam["base"] and lam["right"] >= lam["base"],
        neighbour=scores["near"]["lost"] <= 0.01 * scores["near"]["base"],
        instruction=scores["fresh"]["lost"] <= 0.01 * scores["fresh"]["base"],
        fit=scores["target"]["right"] == 2376,
        size=n <= 1188,
        scale=n * 500 < 149 * 2376,
        sharing=n > 0 and len(audit) == n and all(len(a["lost"]) >= 2 for a in audit),
    )


def measure(model, data, p, strict=True):
    """Read scores and ablate each selected neuron individually.

    Args:
        model: Frozen base.
        data: Loaded evaluation sets.
        p: Weight tensors.
        strict: Run individual removals for a candidate.
    """
    scores = {k: evaluate(model, d, p) for k, d in data.items() if k != "text"}
    text = corpus(model, data["text"], p)
    audit = removals(model, data["target"], p)[1] if strict else []
    n = len(p["w"])
    flags = checks(scores, text, n, audit)
    if not strict:
        flags["sharing"] = None
    # The last MLP output follows every native MLP activation in the network.
    flags["form"] = p["act"] in ("relu", "jumprelu")
    return dict(
        scores=scores,
        text=text,
        units=n,
        act=p["act"],
        audit=audit,
        flags=flags,
        passed=all(flags.values()),
        upstream_flips=0,
    )
