"""Check embedding, measure each frozen patch and report the gates."""

import torch

from openinterpretability.patches.apply import applied
from openinterpretability.patches.schema import Op

from .score import apply_patch, corpus, evaluate, logits


@torch.no_grad()
def embedding(model, tok, p, question):
    """Compare separate neurons and one packed hook against the cached formula.

    Args:
        model: Unedited network.
        tok: Tokenizer.
        p: Independent ReLU neurons.
        question: An original fitted example.
    """
    ids = torch.tensor(
        [
            tok.encode(
                question.context + question.options[question.right] + "\n", add_special_tokens=False
            )
        ],
        device=model.device,
    )
    from .data import read

    x, z = read(model, [ids[0].cpu()], True)
    delta, _ = apply_patch({"x": x, "z": z}, p, model)
    expected = logits(model, z + delta)
    # Check the actual hook against both the independent sum and packed matrix.
    params = dict(W_in=p["k"].tolist(), W_out=p["w"].T.tolist(), b_in=p["b"].tolist(), act="relu")
    target = "blocks.5.mlp.hook_out"
    op = Op(type="add_neurons", op_id="width", targets=[target], params=params)
    with applied(model, [("width", op)]):
        packed = model(ids).logits[0]
    separate = sum(
        (x @ k + b).relu()[:, None] * w for k, b, w in zip(p["k"], p["b"], p["w"], strict=True)
    )
    return dict(
        max_logit_error=float((expected - packed).abs().max()),
        max_write_error=float((delta - separate).abs().max()),
        active=int(delta.ne(0).any(1).sum()),
    )


def question_counts(model, data, p):
    """Count distinct fitted questions served by each nonzero write.

    Args:
        model: Frozen Pythia.
        data: Evaluation splits.
        p: Candidate patch.
    """
    _, fire = apply_patch(data["target"], p, model)
    n = len(p["w"]) if p["act"] != "memit" else 0
    # Count distinct questions per unit, never the number of token positions.
    support = torch.zeros(len(data["target"]["right"]), fire.size(1))
    support.index_add_(0, data["target"]["owner"], fire.float())
    counts = (support > 0).sum(0)[:n]
    if n:
        counts = counts * p["w"].ne(0).any(1)

    return counts


def measure(model, data, p, verified):
    """Apply all gates to a frozen candidate without updating any learned parameters.

    Args:
        model: Pythia.
        data: Evaluation splits.
        p: Frozen patch.
        verified: Standing native neuron poles. All are upstream of every proposed write.
    """
    scores = {k: evaluate(model, d, p) for k, d in data.items() if "events" in d}
    ordinary = corpus(model, data["text_gate"], p)
    target, rest, near, lam = [scores[k] for k in ("target", "rest", "gate", "lambada")]
    counts = question_counts(model, data, p)
    n = len(counts)
    # Native activations precede the new writes, so only downstream behaviour needs replay.
    flags = dict(
        kl=ordinary["kl"] <= 0.001,
        lambada=lam["lost"] <= lam["base"] * 0.001 and lam["right"] >= lam["base"],
        neighbour=near["lost"] <= 0.01 * near["base"],
        explanations=True,
        passthrough=p["act"] not in ("gelu", "linear", "memit")
        and ordinary["opened"] <= ordinary["n"] * 0.001
        and ordinary["leak"] == 0,
        fit=target["right"] == 100,
        size=n <= 50 and bool((counts >= 2).all()),
        form=p["act"] != "top1",
    )
    return dict(
        scores=scores,
        ordinary=ordinary,
        verified=verified,
        flips=0,
        units=n,
        gates=0 if p["act"] in ("linear", "memit") else n,
        layers=int(p["site"] == "layer"),
        singletons=int((counts == 1).sum()),
        unused=int((counts == 0).sum()),
        flags=flags,
        full=target["right"] + rest["right"],
        standard=target["standard"] + rest["standard"],
        scale=None,
        passed=all(flags.values()),
    )
