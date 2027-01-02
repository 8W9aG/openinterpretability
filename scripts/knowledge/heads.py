"""Choose query heads that convey a premise without changing other answers."""

import random
from contextlib import ExitStack

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import routing as r

CITIES = [
    "Toulouse",
    "Naples",
    "Seville",
    "Cologne",
    "Nagoya",
    "Guangzhou",
    "Vancouver",
    "Brisbane",
    "Vladivostok",
    "Heraklion",
    "Faro",
    "Limerick",
    "Innsbruck",
    "Aalborg",
    "Aswan",
    "Wroclaw",
    "Nonthaburi",
    "Uppsala",
    "Stavanger",
    "Espoo",
    "Ghent",
    "Pecs",
    "Bursa",
    "Utrecht",
]


def examples(tok, rows, form, away):
    """Pair truthful and swapped assertions with identical questions.

    Args:
        tok: Tokenizer.
        rows: Reciprocal pairs.
        form: Wording.
        away: Rotate the questions one pair.

    Returns:
        Both sequences, answer labels and prefix lengths.
    """
    clean, _, start, _ = r.inputs(tok, rows, "true", form)
    donor, _, other, _ = r.inputs(tok, rows, "swap", form)
    if not torch.equal(start, other):
        raise ValueError("Unaligned assertions")
    questions = rows[2:] + rows[:2] if away else rows
    tails, labels, _ = p.prepare(tok, questions, "bare", form)
    for seq in (clean, donor):
        for ids, i, tail in zip(seq, start.tolist(), tails, strict=True):
            ids[i:] = tail
    return clean, donor, labels, start


def query(_module, _args, out):
    """Use identical queries in the two recipient lanes.

    Args:
        _module: Projection.
        _args: Inputs.
        out: Queries.

    Returns:
        Queries with the last lane replaced.
    """
    a, b, c, _ = out.chunk(4)
    return torch.cat((a, b, c, c))


def memory(prefix, country):
    """Vary just one key or value between recipient lanes.

    Args:
        prefix: Premise mask.
        country: Changed token mask.

    Returns:
        Projection hook.
    """

    def splice(_module, _args, out):
        """Clamp prefix states and share all later states.

        Args:
            _module: Projection.
            _args: Inputs.
            out: Keys or values.

        Returns:
            Paired recipient memories beside untouched sources.
        """
        a, b, c, _ = out.chunk(4)
        base = torch.where(prefix, a, c)
        return torch.cat((a, b, base, torch.where(country, b, base)))

    return splice


def mix(weights):
    """Combine per-query outputs before the output projection.

    Args:
        weights: Head switches, shared or shaped (batch, 1, heads).

    Returns:
        Input hook.
    """

    def combine(_module, args):
        """Select the country read for each head.

        Args:
            _module: Output projection.
            args: Flattened attention outputs.

        Returns:
            New projection inputs.
        """
        a, b, c, d = args[0].chunk(4)
        w = weights.to(c.dtype).repeat_interleave(c.size(-1) // weights.size(-1), dim=-1)
        return (torch.cat((a, b, (1 - w) * c + w * d, d)),)

    return combine


def attach(stack, model, data, start, changed, gates):
    """Install temporary paired reads at each layer.

    Args:
        stack: Owns all hook handles.
        model: Decoder.
        data: Padded tokens.
        start: First question positions.
        changed: Country positions.
        gates: Layer by query head switches.
    """
    pos = torch.arange(data.size(1), device=data.device)[None, :, None]
    prefix = pos < start.to(data.device)[:, None, None]
    country = pos == changed.to(data.device)[:, None, None]
    for block, weights in zip(model.base_model.layers, gates, strict=True):
        attn = block.self_attn
        stack.enter_context(attn.q_proj.register_forward_hook(query))
        for proj in (attn.k_proj, attn.v_proj):
            stack.enter_context(proj.register_forward_hook(memory(prefix, country)))
        stack.enter_context(attn.o_proj.register_forward_pre_hook(mix(weights)))


def forward(model, batch, gates):
    """Compute last-token logits on the recipient only.

    Args:
        model: Frozen transformer.
        batch: Aligned inputs.
        gates: Per-head switches.

    Returns:
        Vocabulary scores.
    """
    clean, donor, _, start = batch
    data, end = p.batch(model, clean + donor + clean + clean)
    with ExitStack() as stack:
        attach(stack, model, data, start, r.differences(clean, donor), gates)
        hidden = model.base_model(data, use_cache=False).last_hidden_state[end].chunk(4)[2]
    return model.get_output_embeddings()(hidden).float()


def ids(tok, labels):
    """Validate both single-token answers.

    Args:
        tok: Tokenizer.
        labels: Answer pairs.

    Returns:
        Pairs of token IDs.
    """
    result = []
    for a, b in labels:
        (i,), (j,) = p.tokenize(tok, [" " + a, " " + b])
        result.append((i, j))
    return result


def rank(model, tok, batches):
    """Approximate selectivity by a midpoint derivative.

    Args:
        model: Frozen transformer.
        tok: Tokenizer.
        batches: Target and rotated inputs.

    Returns:
        Signed gradient matrix.
    """
    shape = (len(model.base_model.layers), model.config.num_attention_heads)
    gates = torch.full(shape, 0.5, device=model.device, requires_grad=True)
    total = torch.zeros_like(gates)
    # Differentiate short batches to bound the memory for gradients.
    for sign, batch in zip((1, -1), batches, strict=True):
        for i in range(0, len(batch[0]), 12):
            part = tuple(x[i : i + 12] for x in batch)
            logits = forward(model, part, gates)
            pairs = torch.tensor(ids(tok, part[2]), device=model.device)
            a, b = logits.gather(1, pairs).unbind(1)
            total += sign * torch.autograd.grad((b - a).sum(), gates)[0]
    if not total.isfinite().all():
        raise ValueError("Nonfinite gradients")
    return total.cpu()


@torch.inference_mode()
def evaluate(model, tok, batches, gates):
    """Measure exact binary switches on both question panels.

    Args:
        model: Decoder.
        tok: Tokenizer.
        batches: Own and rotated questions.
        gates: Binary switches.

    Returns:
        Country, capital and spelling triples with winners and logit contrasts.
    """
    trial = {}
    for key, batch in zip(("own", "away"), batches, strict=True):
        # Limit the four parallel attention lanes to 24 questions each on Metal.
        parts = (tuple(x[i : i + 24] for x in batch) for i in range(0, len(batch[0]), 24))
        logits = torch.cat([forward(model, part, gates.to(model.device)).cpu() for part in parts])
        if not logits.isfinite().all():
            raise ValueError("Nonfinite logits")
        flat = []
        for v, (i, j) in zip(logits, ids(tok, batch[2]), strict=True):
            top = int(v.argmax())
            flat.append(dict(top=top, old=top == i, new=top == j, gap=float(v[j] - v[i])))
        trial[key] = [flat[i : i + 3] for i in range(0, len(flat), 3)]
    return trial


def counts(base, trial):
    """Count joint successes and gross regressions.

    Args:
        base: Empty selection.
        trial: Candidate selection.

    Returns:
        Joint wins, losses by task and spelling winner changes.
    """
    joint = sum(a["new"] and b["new"] for a, b, _ in trial["own"])
    pairs = list(zip(base["away"], trial["away"], strict=True))
    lost = [sum(a[i]["old"] and not b[i]["old"] for a, b in pairs) for i in (0, 1)]
    drift = sum(
        a[2]["top"] != b[2]["top"]
        for key in base
        for a, b in zip(base[key], trial[key], strict=True)
    )
    return joint, *lost, drift


def choose(trials):
    """Reject any losses before comparing transfer.

    Args:
        trials: Development predictions by size.

    Returns:
        Smallest safe maximizer.
    """
    metrics = {n: counts(trials[0], trial) for n, trial in trials.items()}
    return max(
        (n for n, (_, a, b, _) in metrics.items() if not a + b), key=lambda n: (metrics[n][0], -n)
    )


def select(scores, n):
    """Make a stable binary mask.

    Args:
        scores: Layer by head ranking.
        n: Number selected.

    Returns:
        Mask with the same shape.
    """
    mask = torch.zeros_like(scores)
    mask.view(-1)[scores.flatten().argsort(descending=True, stable=True)[:n]] = 1
    return mask


def develop(model, tok, scores):
    """Freeze the size before reading fresh cases.

    Args:
        model: Decoder.
        tok: Tokenizer.
        scores: Development derivatives.

    Returns:
        Selected binary matrix.
    """
    batches = [examples(tok, p.panel(0), 1, away) for away in (False, True)]
    trials = {}
    for n in (0, 1, 2, 4, 8, 16, 32, 64, 128):
        trials[n] = evaluate(model, tok, batches, select(scores, n))
        print(n, counts(trials[0], trials[n]), flush=True)
    size = choose(trials)
    p.write("heads-dev", dict(size=size, trials=trials))
    return refine(model, tok, scores, trials[0])


def prune(scores, measure):
    """Try intermediate sizes and remove individual heads from the top sixteen.

    Args:
        scores: Ranking matrix.
        measure: Return losses, negative joint wins and spelling drift for a mask.

    Returns:
        Best safe positive mask or the diagnostic top sixteen and a qualification flag.
    """
    start = select(scores, 16)
    current = start
    tested = []
    for size in range(9, 16):
        mask = select(scores, size)
        tested.append((measure(mask), size, mask))
    # Walk one path through the subsets. Stop after the first productive safe round.
    while current.sum() > 8:
        options = []
        for layer, head in current.nonzero().tolist():
            mask = current.clone()
            mask[layer, head] = 0
            options.append((measure(mask), int(mask.sum()), mask))
        tested.extend(options)
        (loss, negative, _), _, current = min(options, key=lambda x: x[0])
        if loss == 0 and negative < 0:
            break
    safe = [
        (value[1], n, value[2], mask) for value, n, mask in tested if value[0] == 0 and value[1] < 0
    ]
    if not safe:
        return start, False
    return min(safe, key=lambda x: x[:3])[3], True


def refine(model, tok, scores, baseline):
    """Run exploratory pruning using only the original development set.

    Args:
        model: Decoder.
        tok: Tokenizer.
        scores: Gradient ranking.
        baseline: Empty-mask trial.

    Returns:
        Selection or diagnostic mask.
    """
    batches = [examples(tok, p.panel(0), 1, away) for away in (False, True)]
    records = []

    def measure(mask):
        """Record each intervention.

        Args:
            mask: Head selection.

        Returns:
            Ordering criteria for pruning.
        """
        trial = evaluate(model, tok, batches, mask)
        joint, direct, capital, drift = counts(baseline, trial)
        records.append(dict(heads=mask.nonzero().tolist(), trial=trial))
        print(len(records), int(mask.sum()), joint, direct, capital, drift, flush=True)
        return direct + capital, -joint, drift

    # Keep the diagnostic mask distinct from a passing development result.
    selected, qualified = prune(scores, measure)
    p.write(
        "heads-search",
        dict(records=records, qualified=qualified, selected=selected.nonzero().tolist()),
    )
    return selected


def controls(mask):
    """Match depth and size without using evaluation answers.

    Args:
        mask: Selected heads.

    Returns:
        Named masks including five shuffles.
    """
    plans = dict(none=mask * 0, chosen=mask, all=torch.ones_like(mask), complement=1 - mask)
    rng = random.Random(16400)
    for i in range(5):
        plans[f"random{i}"] = torch.tensor([rng.sample(row, len(row)) for row in mask.tolist()])
    return plans


@torch.inference_mode()
def validate(model, tok, mask):
    """Evaluate frozen selections and check that hooks leave no changes.

    Args:
        model: Decoder.
        tok: Tokenizer.
        mask: Selected heads.

    Returns:
        Fresh predictions and controls.
    """
    rows = [(city, *row[1:]) for city, row in zip(CITIES, p.panel(0), strict=True)]
    plans = controls(mask)
    results = []
    for form in (0, 1):
        batches = [examples(tok, rows, form, away) for away in (False, True)]
        before = p.run(model, tok, rows, "true", form)
        trials = {}
        # Tiny models can produce identical shuffled sets. Evaluate each mask once.
        cache = {}
        for key, plan in plans.items():
            index = tuple(plan.flatten().tolist())
            if index not in cache:
                cache[index] = evaluate(model, tok, batches, plan)
            trials[key] = cache[index]
            print(form, key, counts(trials["none"], trials[key]), flush=True)
        after = p.run(model, tok, rows, "true", form)
        reference = r.transfer(model, tok, rows, form, ["country"] * len(mask))
        results.append(dict(trials=trials, before=before, after=after, reference=reference))
    return dict(
        rows=rows, plans={k: v.nonzero().tolist() for k, v in plans.items()}, results=results
    )


def main():
    """Run the frozen Llama study from development to fresh cities."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    model.requires_grad_(False)
    batches = [examples(tok, p.panel(0), 1, away) for away in (False, True)]
    scores = rank(model, tok, batches)
    p.write("heads-rank", scores.tolist())
    mask = develop(model, tok, scores)
    p.write("heads-fresh", validate(model, tok, mask))


if __name__ == "__main__":  # pragma: no cover
    main()
