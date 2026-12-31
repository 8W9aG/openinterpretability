"""Separate routes from a premise into a downstream question."""

from contextlib import ExitStack

import torch

from scripts.knowledge import premise as p


def inputs(tok, rows, arm, form):
    """Locate the assertion without assuming constant lengths.

    Args:
        tok: Tokenizer.
        rows: Panel.
        arm: Context.
        form: Wording.

    Returns:
        Full inputs, answers, first stem token and last stem token.
    """
    ids, answers, end = p.prepare(tok, rows, arm, form)
    bare, _, _ = p.prepare(tok, rows, "bare", form)
    start = []
    for full, tail in zip(ids, bare, strict=True):
        if full[-len(tail) :] != tail:
            raise ValueError("Misaligned stem")
        start.append(len(full) - len(tail))
    return ids, answers, torch.tensor(start), end


def masks(start, end, width, device):
    """Restrict premise reads while preserving every other causal edge.

    Args:
        start: First stem indices.
        end: Final stem indices.
        width: Padded length.
        device: Model device.

    Returns:
        Additive masks by accessible query region.
    """
    q = torch.arange(width)[None, :, None]
    k = torch.arange(width)[None, None, :]
    a, b = start[:, None, None], end[:, None, None]
    cross = (q >= a) & (k < a)
    blocked = {
        "full": torch.zeros_like(cross),
        "none": cross,
        "stem": cross & (q > b),
        "question": cross & (q <= b),
    }
    return {
        name: torch.zeros(x.shape).masked_fill((k > q) | x, float("-inf"))[:, None].to(device)
        for name, x in blocked.items()
    }


def restrict(mask):
    """Build a temporary block hook.

    Args:
        mask: Explicit causal mask.

    Returns:
        Hook for the keyword argument.
    """

    def apply(_module, _args, kwargs):
        """Supply a per-block mask.

        Args:
            _module: Decoder block.
            _args: Positional inputs.
            kwargs: Mutable keyword arguments.
        """
        kwargs["attention_mask"] = mask

    return apply


def route(model, data, regions):
    """Run a per-layer access schedule.

    Args:
        model: Transformer.
        data: Prepared inputs and masks.
        regions: One region per block.

    Returns:
        Prediction triples.
    """
    tok, ids, answers, bank = data
    with ExitStack() as stack:
        for layer, region in zip(model.base_model.layers, regions, strict=True):
            stack.enter_context(
                layer.register_forward_pre_hook(restrict(bank[region]), with_kwargs=True)
            )
        flat = p.scores(model, tok, ids, answers)
    return [flat[i : i + 3] for i in range(0, len(flat), 3)]


def schedule(count, band):
    """Split depth into four contiguous bands.

    Args:
        count: Number of blocks.
        band: Zero-based quarter.

    Returns:
        Access schedule.
    """
    return ["full" if i * 4 // count == band else "none" for i in range(count)]


def conditions(model, tok, rows, form, choice):
    """Apply every schedule to matched prompts.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Panel.
        form: Wording.
        choice: Frozen quarter or None during selection.

    Returns:
        Predictions by intervention and arm.
    """
    n = len(model.base_model.layers)
    plans = {key: [key] * n for key in ("full", "none", "stem", "question")}
    # Selection never sees the validation cities.
    for i in range(4) if choice is None else [choice]:
        plans[f"only{i}"] = schedule(n, i)
        plans[f"omit{i}"] = ["full" if x == "none" else "none" for x in schedule(n, i)]
    results = {}
    for arm in ("swap", "true", "other"):
        ids, answers, start, end = inputs(tok, rows, arm, form)
        bank = masks(start, end, max(map(len, ids)), model.device)
        data = tok, ids, answers, bank
        results[arm] = {name: route(model, data, plan) for name, plan in plans.items()}
    return results


def joint(records):
    """Count replacement hits on both tasks.

    Args:
        records: Prediction triples.

    Returns:
        Joint count.
    """
    return sum(a["new"] and b["new"] for a, b, _ in records)


def select(results):
    """Rank development bands.

    Args:
        results: Development conditions.

    Returns:
        Best quarter, earliest on ties.
    """
    keys = [f"only{i}" for i in range(4)]
    return max(
        range(4),
        key=lambda i: (
            joint(results["swap"][keys[i]]),
            p.gain(results["true"][keys[i]], results["swap"][keys[i]]),
        ),
    )


def splice(start, region, changed):
    """Clamp prefix projections to a parallel clean or swapped run.

    Args:
        start: First stem positions.
        region: Subset to transfer.
        changed: Index of the differing country token.

    Returns:
        Projection hook.
    """

    def patch(_module, _args, out):
        """Change only the third batch partition.

        Args:
            _module: Key or value projection.
            _args: Inputs.
            out: Projection output.
        """
        clean, donor, target = out.chunk(3)
        # Fix the unselected prefix positions to the parallel truthful run.
        pos = torch.arange(out.size(1), device=out.device)[None, :]
        prefix = pos < start[:, None]
        country = pos == changed[:, None]
        use = {"full": prefix, "none": ~prefix, "country": country, "rest": ~country}[region]
        source = torch.where(use.to(out.device)[:, :, None], donor, clean)
        target.copy_(torch.where(prefix.to(out.device)[:, :, None], source, target))

    return patch


def differences(clean, donor):
    """Require exactly one differing token per aligned pair.

    Args:
        clean: True sequences.
        donor: Replacement sequences.

    Returns:
        Positions of changed labels.
    """
    indices = []
    for a, b in zip(clean, donor, strict=True):
        (index,) = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        indices.append(index)
    return torch.tensor(indices)


def transfer(model, tok, rows, form, plan, rotate=False):
    """Supply prefix keys and values without changing the recipient tokens.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Panel.
        form: Wording.
        plan: Layers using swapped projections.
        rotate: Ask about the next pair of cities.

    Returns:
        Recipient predictions.
    """
    clean, answers, start, _ = inputs(tok, rows, "true", form)
    donor, _, other, _ = inputs(tok, rows, "swap", form)
    if not torch.equal(start, other):
        raise ValueError("Unequal premise lengths")
    if rotate:
        tails, answers, _ = p.prepare(tok, rows[2:] + rows[:2], "bare", form)
        clean, donor = [
            [x[:i] + y for x, i, y in zip(seq, start.tolist(), tails, strict=True)]
            for seq in (clean, donor)
        ]
    changed = differences(clean, donor).to(model.device)
    start = start.to(model.device)
    # Clamp all remaining layers to truthful projections to prevent leakage through the prefix.
    with ExitStack() as stack:
        for layer, region in zip(model.base_model.layers, plan, strict=True):
            attn = layer.self_attn
            for proj in (attn.k_proj, attn.v_proj):
                stack.enter_context(proj.register_forward_hook(splice(start, region, changed)))
        flat = p.scores(model, tok, clean + donor + clean, answers * 3)[-len(clean) :]
    return [flat[i : i + 3] for i in range(0, len(flat), 3)]


@torch.inference_mode()
def study(name, choice=None):
    """Fit on Llama or replicate at frozen relative depth.

    Args:
        name: Pinned model name.
        choice: Development selection for replication.

    Returns:
        Selected band.
    """
    model, tok = p.load(name, p.PINS[name], "mps")
    n = len(model.base_model.layers)
    result = dict(model=name, revision=p.PINS[name], blocks=n, validation=[])
    if choice is None:
        development = conditions(model, tok, p.panel(0), 0, None)
        choice = select(development)
        p.write("routing-dev", development)
    result["choice"] = choice
    # The identical prompt run after hook removal checks rollback.
    rows = p.panel(1)
    for form in range(2):
        before = p.contexts(model, tok, rows, form)
        trial = conditions(model, tok, rows, form, choice)
        trial["original"] = before
        for key, plan in {
            "clean": ["none"] * n,
            "all": ["full"] * n,
            "band": schedule(n, choice),
        }.items():
            trial[key] = transfer(model, tok, rows, form, plan)
        trial["rollback"] = p.run(model, tok, rows, "swap", form)
        result["validation"].append(trial)
    p.write("routing-" + name.split("/")[-1], result)
    return choice


@torch.inference_mode()
def decompose(name):
    """Split prefix replay by the changed token.

    Args:
        name: Pinned model.
    """
    model, tok = p.load(name, p.PINS[name], "mps")
    n = len(model.base_model.layers)
    trials = [
        {key: transfer(model, tok, p.panel(1), form, [key] * n) for key in ("country", "rest")}
        for form in range(2)
    ]
    p.write("routing-split-" + name.split("/")[-1], trials)


@torch.inference_mode()
def spillover(name, choice):
    """Hold the premise fixed and rotate questions one pair.

    Args:
        name: Model key.
        choice: Frozen quarter.
    """
    model, tok = p.load(name, p.PINS[name], "mps")
    n = len(model.base_model.layers)
    plans = {
        "clean": ["none"] * n,
        "all": ["full"] * n,
        "band": schedule(n, choice),
        "country": ["country"] * n,
        "rest": ["rest"] * n,
    }
    trials = [
        {key: transfer(model, tok, p.panel(1), form, plan, True) for key, plan in plans.items()}
        for form in range(2)
    ]
    p.write("routing-away-" + name.split("/")[-1], trials)


def main():
    """Run both pinned models."""
    choice = study(p.L)
    study(p.Q, choice)
    decompose(p.L)
    decompose(p.Q)
    spillover(p.Q, choice)
    spillover(p.L, choice)


if __name__ == "__main__":  # pragma: no cover
    main()
