"""Compare pooled embedding routing against lexical gates on the probe split."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.probe_relations import scores
from scripts.knowledge.relation import (
    FORMS,
    MODEL,
    REVISION,
    AutoModelForCausalLM,
    AutoTokenizer,
    features,
    prompts,
)


def pool(embedding, seqs):
    """Sum frozen input activations without positional or token matching.

    Args:
        embedding: Frozen embedding layer.
        seqs: List of token sequences.

    Returns:
        Pooled activations per request.
    """
    return torch.stack([embedding(torch.tensor(s)).sum(0) for s in seqs])


def neural(x):
    """Infer identity and relation from pooled vectors alone.

    Args:
        x: Training prompts, neutral enrollment and evaluation activations in order.

    Returns:
        Subject, relation and score for the enrolled relation.
    """
    labels = torch.eye(4).repeat(96, 1)
    pred, sim = scores(x, labels, x[384:416])
    who = sim[416:].argmax(1)
    rel = pred[416:]
    match = rel.gather(1, (who % 4)[:, None]).flatten()
    return who, rel.argmax(1), match


def lexical(text, cases):
    """Evaluate three text baselines using enrollment and training forms.

    Args:
        text: Evaluation prompts.
        cases: Ordered edit set.

    Returns:
        Identity and one activation mask per baseline.
    """
    names = [case[1] for case in cases]
    who = [
        max((i for i, n in enumerate(names) if n in p), key=lambda i: len(names[i])) for p in text
    ]
    exact = []
    gated = []
    for i, p in zip(who, text, strict=True):
        exact.append(p == FORMS[0][i % 4].format(names[i]))
        gated.append(any(p.endswith(names[i] + form[i % 4].split("{}")[1]) for form in FORMS[:2]))
    return torch.tensor(who), dict(
        exact=torch.tensor(exact),
        name=torch.ones(len(text), dtype=torch.bool),
        suffix=torch.tensor(gated),
    )


def measure(logits, edited, who, mask, targets):
    """Score the direct and held-out prompts and wrong-relation drift.

    Args:
        logits: Base logits.
        edited: Candidate logits.
        who: Retrieved subject per row.
        mask: Whether to write at each row.
        targets: New token per enrolled subject.

    Returns:
        Counts on the balanced evaluation grid.
    """
    idx = torch.arange(len(mask))
    actual = idx // 4 % len(targets)
    positive = actual % 4 == idx % 4
    base = logits.argmax(1)
    top = torch.where(mask, edited.argmax(1), base)
    hit = positive & (top == targets[actual])
    return dict(
        writes=int(mask.sum()),
        identity=int((who == actual).sum()),
        direct=int(hit[: len(targets) * 4].sum()),
        transfer=int(hit[len(targets) * 4 :].sum()),
        changed=int(((top != base) & ~positive).sum()),
        false_writes=int((mask & ~positive).sum()),
    )


def write(model, hidden, targets):
    """Compute candidate logits before masking.

    Args:
        model: Frozen checkpoint.
        hidden: Final residuals.
        targets: Routed token IDs.

    Returns:
        Full vocabulary logits.
    """
    head = model.get_output_embeddings().weight
    norm = model.base_model.final_layer_norm
    v = head[targets] * norm.weight
    return norm(hidden + 80 * normalize(v - v.mean(1, keepdim=True))) @ head.T


def compare(model, hidden, targets, routes):
    """Compare native firing rates and the same 32-write cap.

    Args:
        model: Frozen model.
        hidden: Final residuals.
        targets: Edited token IDs.
        routes: Identities, masks and rankings by method.

    Returns:
        Scores at native and matched firing rates.
    """
    logits = model.base_model.final_layer_norm(hidden) @ model.get_output_embeddings().weight.T
    result = {}
    # Randomize tied scores independently of the prompt order.
    order = torch.randperm(len(hidden), generator=torch.Generator().manual_seed(16342))
    for name, (who, mask, rank) in routes.items():
        candidate = write(model, hidden, targets[who])
        chosen = order[rank[order].argsort(descending=True, stable=True)[:32]]
        fixed = torch.zeros_like(mask)
        fixed[chosen] = True
        result[name] = dict(
            native=measure(logits, candidate, who, mask, targets),
            matched=measure(logits, candidate, who, fixed, targets),
        )
    result["base"] = measure(logits, logits, who, torch.zeros_like(mask), targets)
    del result["base"]["identity"]
    return result


@torch.inference_mode()
def study(model, tok, c):
    """Score a fresh direct form and both held-out forms.

    Args:
        model: Frozen model.
        tok: Pythia tokenizer.
        c: Relation cache.

    Returns:
        Baselines and neural results.
    """
    cases = c["cases"][64:]
    direct = [template.format(name) for _, name, _, _ in cases for template in FORMS[0]]
    seqs = [tok.encode(p, add_special_tokens=False) for p in direct]
    # Only the last 32 names are active edits. Enrollment was independent of wording.
    x = pool(
        model.get_input_embeddings(), c["seqs"][:384] + c["seqs"][-32:] + seqs + c["seqs"][448:704]
    )
    who, rel, rank = neural(x)
    names, masks = lexical(direct + prompts(c["cases"])[448:704], cases)
    routes = {k: (names, v, v.float()) for k, v in masks.items()}
    routes["neural"] = (who, rel == who % 4, rank)
    hidden = torch.cat([features(model.base_model, seqs)[-1], c["hidden"][-1, 448:704]])
    result = compare(model, hidden, torch.tensor([r[2] for r in cases]), routes)
    result["confusion"] = (
        torch.bincount(torch.arange(len(rel)) % 4 * 4 + rel, minlength=16).reshape(4, 4).tolist()
    )
    return result


def run(source, output):
    """Load the frozen model and record decisions.

    Args:
        source: Local probe cache.
        output: JSON results.
    """
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION).float().eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    result = study(model, tok, torch.load(source, weights_only=True))
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
