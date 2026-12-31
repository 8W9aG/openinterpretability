"""Test whether a single city state can transfer a premise."""

import json
import random
from pathlib import Path

import torch

from scripts.knowledge.portable import MODELS, load, tokenize

ROOT = Path(__file__).parent / "run"
L = "meta-llama/Llama-3.2-1B"
Q = "Qwen/Qwen2.5-3B"
PINS = {L: "4e20de362430cd3b72f300e6b0f18e50e7166e08", Q: MODELS[Q]}
PAIRS = """
France Paris Lyon Marseille Italy Rome Milan Venice
Spain Madrid Barcelona Valencia Germany Berlin Munich Hamburg
Japan Tokyo Osaka Kyoto China Beijing Shanghai Shenzhen
Canada Ottawa Toronto Montreal Australia Canberra Sydney Melbourne
Russia Moscow Kazan Novosibirsk Greece Athens Thessaloniki Patras
Portugal Lisbon Porto Braga Ireland Dublin Cork Galway
Austria Vienna Salzburg Graz Denmark Copenhagen Aarhus Odense
Egypt Cairo Alexandria Luxor Poland Warsaw Krakow Gdansk
Thailand Bangkok Phuket Pattaya Sweden Stockholm Gothenburg Malmo
Norway Oslo Bergen Trondheim Finland Helsinki Tampere Turku
Belgium Brussels Antwerp Bruges Hungary Budapest Debrecen Szeged
Turkey Ankara Istanbul Izmir Netherlands Amsterdam Rotterdam Eindhoven
"""
QUESTIONS = [
    ("City: {}", "\nCountry:", "\nThe capital of its country is"),
    ("The city of {}", " is located in the country of", " is in a country whose capital is"),
]


def panel(split):
    """Make adjacent reciprocal swaps.

    Args:
        split: Zero for development or one for validation.

    Returns:
        Rows ordered by pair and direction.
    """
    rows = []
    for line in PAIRS.strip().splitlines():
        words = line.split()
        for a, b in ((0, 4), (4, 0)):
            rows.append((words[a + 2 + split], *words[a : a + 2], *words[b : b + 2]))
    return rows


def stem(row, arm, form):
    """End at the final city token.

    Args:
        row: City record.
        arm: Context condition.
        form: Wording index.

    Returns:
        Shared prefix.
    """
    city, old, _, new, _ = row
    contexts = {
        "bare": "",
        "true": f"Assume that {city} is in {old}.\n",
        "swap": f"Assume that {city} is in {new}.\n",
        "other": f"Assume that Zurich is in {new}.\n",
    }
    return contexts[arm] + QUESTIONS[form][0].format(city)


def batch(model, ids):
    """Right pad under causal attention.

    Args:
        model: Transformer.
        ids: Token lists.

    Returns:
        Input and real end indices.
    """
    data = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids], batch_first=True)
    return data.to(model.device), (torch.arange(len(ids)), torch.tensor([len(x) - 1 for x in ids]))


def scores(model, tok, ids, answers):
    """Save unconstrained winners and both logits.

    Args:
        model: Transformer.
        tok: Tokenizer.
        ids: Token lists.
        answers: Answer pairs.

    Returns:
        Per-question evidence.
    """
    data, end = batch(model, ids)
    hidden = model.base_model(data, use_cache=False).last_hidden_state[end]
    logits = model.get_output_embeddings()(hidden).float().cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite score")
    out = []
    for v, (a, b) in zip(logits, answers, strict=True):
        (i,), (j,) = tokenize(tok, [" " + a, " " + b])
        top = int(v.argmax())
        out.append(
            dict(top=tok.decode([top]), old=top == i, new=top == j, a=float(v[i]), b=float(v[j]))
        )
    return out


def prepare(tok, rows, arm, form):
    """Verify prefix boundaries.

    Args:
        tok: Tokenizer.
        rows: Panel.
        arm: Context.
        form: Wording index.

    Returns:
        Inputs, answers and positions.
    """
    _, direct, hop = QUESTIONS[form]
    jobs = []
    for row in rows:
        city, old, cap, new, target = row
        prefix = stem(row, arm, form)
        jobs.extend(
            [
                (prefix, direct, old, new),
                (prefix, hop, cap, target),
                (prefix, "\nThe first letter of the city name is", city[0], city[0]),
            ]
        )
    prefixes = tokenize(tok, [p for p, *_ in jobs])
    ids = tokenize(tok, [p + q for p, q, *_ in jobs])
    if any(x[: len(p)] != p or len(x) <= len(p) for x, p in zip(ids, prefixes, strict=True)):
        raise ValueError("Invalid city boundary")
    return ids, [(a, b) for _, _, a, b in jobs], torch.tensor([len(p) - 1 for p in prefixes])


def residual(out):
    """Read the block output.

    Args:
        out: Tensor or tuple.

    Returns:
        Residual tensor.
    """
    return out[0] if isinstance(out, tuple) else out


def capture(model, tok, rows, arm, form):
    """Record block outputs before final normalization.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Panel.
        arm: Context.
        form: Wording index.

    Returns:
        Donors in block order.
    """
    data, end = batch(model, tokenize(tok, [stem(r, arm, form) for r in rows]))
    # Capture each block directly because final normalization changes the last state.
    states = []

    def save(_module, _args, out):
        """Collect the last real token.

        Args:
            _module: Hooked block.
            _args: Block inputs.
            out: Block output.
        """
        states.append(residual(out)[end])

    hooks = [layer.register_forward_hook(save) for layer in model.base_model.layers]
    try:
        model.base_model(data, use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
    return states


def run(model, tok, rows, arm="bare", form=0, patch=None):
    """Evaluate three questions per city.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Panel.
        arm: Recipient context.
        form: Wording index.
        patch: Block and donor states.

    Returns:
        Prediction triples.
    """
    ids, answers, pos = prepare(tok, rows, arm, form)
    # Scope the intervention to one forward pass so the next control stays clean.
    hook = None
    if patch is not None:
        index, vectors = patch

        def replace(_module, _args, out):
            """Replace the city state in each task.

            Args:
                _module: Hooked block.
                _args: Block inputs.
                out: Block output.
            """
            residual(out)[torch.arange(len(pos)), pos] = vectors.repeat_interleave(3, dim=0)

        hook = model.base_model.layers[index].register_forward_hook(replace)
    try:
        flat = scores(model, tok, ids, answers)
        return [flat[i : i + 3] for i in range(0, len(flat), 3)]
    finally:
        if hook is not None:
            hook.remove()


def gain(base, trial):
    """Measure capital margin gain.

    Args:
        base: Reference.
        trial: Intervention.

    Returns:
        Mean paired gain.
    """
    return sum(
        y["b"] - y["a"] - x["b"] + x["a"] for (_, x, _), (_, y, _) in zip(base, trial, strict=True)
    ) / len(base)


def paired(base, trial):
    """Bootstrap reciprocal pairs together.

    Args:
        base: Reference.
        trial: Intervention.

    Returns:
        Mean and central 95% interval.
    """
    pairs = [gain(base[i : i + 2], trial[i : i + 2]) for i in range(0, len(base), 2)]
    rng = random.Random(16378)
    n = len(pairs)
    samples = sorted(sum(rng.choices(pairs, k=n)) / n for _ in range(10000))
    return gain(base, trial), samples[250], samples[9749]


def losses(base, trial):
    """Count correct answers lost.

    Args:
        base: Reference.
        trial: Intervention.

    Returns:
        Regression count.
    """
    return sum(
        a["old"] and not b["old"]
        for orig, test in zip(base, trial, strict=True)
        for a, b in zip(orig, test, strict=True)
    )


def sweep(model, tok, rows, base):
    """Minimize control losses before maximizing margin gain.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Development panel.
        base: Natural predictions.

    Returns:
        Full curve and selected block.
    """
    donors = [capture(model, tok, rows, arm, 0) for arm in ("true", "swap")]
    curve = []
    for i, pair in enumerate(zip(*donors, strict=True)):
        control, swap = [run(model, tok, rows, patch=(i, v)) for v in pair]
        cost = losses(base, control) + losses([x[2:] for x in base], [x[2:] for x in swap])
        curve.append(dict(block=i, cost=cost, gain=gain(control, swap), true=control, swap=swap))
    return curve, min(curve, key=lambda r: (r["cost"], -r["gain"]))["block"]


def contexts(model, tok, rows, form):
    """Measure intact prompts.

    Args:
        model: Transformer.
        tok: Tokenizer.
        rows: Panel.
        form: Wording index.

    Returns:
        Three conditions.
    """
    return {arm: run(model, tok, rows, arm, form) for arm in ("bare", "true", "swap")}


def validate(model, tok, index, form):
    """Run a frozen block on unseen cities.

    Args:
        model: Transformer.
        tok: Tokenizer.
        index: Zero-based block.
        form: Wording index.

    Returns:
        All controls and interventions.
    """
    rows = panel(1)
    result = contexts(model, tok, rows, form)
    for arm in ("bare", "true", "swap", "other"):
        donor = capture(model, tok, rows, arm, form)[index]
        result["patch_" + arm] = run(model, tok, rows, "bare", form, (index, donor))
        if arm == "true":
            result["reverse"] = run(model, tok, rows, "swap", form, (index, donor))
    result["rollback"] = run(model, tok, rows, "bare", form)
    return result


def write(name, result):
    """Archive the evidence.

    Args:
        name: File stem.
        result: JSON data.
    """
    (ROOT / f"premise-{name}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


@torch.inference_mode()
def evaluate(name, device, depth=None):
    """Fit once or replicate at matched depth.

    Args:
        name: Model key.
        device: Torch device.
        depth: Frozen fraction.

    Returns:
        Relative depth.
    """
    model, tok = load(name, PINS[name], device)
    count = len(model.base_model.layers)
    rows = panel(0)
    ids = tokenize(tok, [f"The capital of {r[1]} is" for r in rows])
    links = scores(model, tok, ids, [(r[2], r[4]) for r in rows])
    result = dict(model=name, revision=PINS[name], blocks=count, links=links)
    if depth is None:
        result["dev"] = contexts(model, tok, rows, 0)
        curve, index = sweep(model, tok, rows, result["dev"]["bare"])
        write("curve", curve)
    else:
        index = max(1, round(count * depth)) - 1
    result["block"] = index
    result["validation"] = [validate(model, tok, index, i) for i in range(2)]
    write(name.split("/")[-1], result)
    return (index + 1) / count


def main():
    """Run both checkpoints."""
    depth = evaluate(L, "mps")
    evaluate(Q, "mps", depth)


if __name__ == "__main__":  # pragma: no cover
    main()
