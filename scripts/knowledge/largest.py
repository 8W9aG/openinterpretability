"""Run all three panels and check drift on ARC-Easy for Llama 3.1 8B."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from openinterpretability.capability.definitions import ARC_EASY
from openinterpretability.capability.run import encode, read_items
from scripts.knowledge import external, hops
from scripts.knowledge.portable import (
    RUN,
    complete,
    counterfact,
    evaluate,
    inputs,
    load,
    route,
    rule,
    tokenize,
    top,
)
from scripts.knowledge.relation import DIGEST, RELATIONS

MODEL = "meta-llama/Llama-3.1-8B"
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"


def natural(m, tok, fit, zs):
    """Replay the same zsRE subjects at the new token boundaries.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        fit: Fitted relation map.
        zs: zsRE snapshot.

    Returns:
        Complete target accuracy and paired changes.
    """
    rows = [zs[i] for i in json.loads((RUN / "validation.json").read_text())["zs_ids"]]
    names = [r["subject"] for r in rows]
    groups = [[r["src"], r["rephrase"], r["loc"].removeprefix("nq question: ")] for r in rows]
    return evaluate(m, tok, fit, names, groups, [r["alt"] for r in rows])


def active(m, tok, fit, distractors, part, seqs):
    """Find active requests using the original MQuAKE gallery protocol.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        fit: Relation map.
        distractors: Shared inactive gallery.
        part: Request batch.
        seqs: Prompt IDs.

    Returns:
        Which prompts activate their edit.
    """
    names = tokenize(tok, ["The person named " + r[2]["subject"] for r in part])
    g = torch.cat([inputs(m, names)[:, None], distractors.expand(len(part), -1, -1)], 1)
    q = inputs(m, seqs)
    avg = g.mean(1, keepdim=True)
    sim = (normalize(g - avg, dim=2) * normalize(q[:, None] - avg, dim=2)).sum(2)
    center, w = fit
    rel = [RELATIONS.index(r[2]["relation_id"]) for r in part]
    return (sim.argmax(1) == 0) & ((normalize(q - center) @ w)[range(len(part)), rel] >= 0.4)


def chains(m, tok, fit, cf, mq):
    """Score the original eligible MQuAKE requests.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        fit: Trained gate.
        cf: CounterFact snapshot.
        mq: MQuAKE snapshot.

    Returns:
        Source-ordered question decisions.
    """
    ids = json.loads((RUN / "probe.json").read_text())["cases"][-31:]
    names = ["The person named " + cf[i]["requested_rewrite"]["subject"] for i in ids]
    distractors = inputs(m, tokenize(tok, names))
    tests = list(hops.requests(mq))
    results = []
    # Keep the per-case enrollment separate even when several edits share a subject.
    for i in range(0, len(tests), 64):
        part = tests[i : i + 64]
        seqs = tokenize(tok, [r[4] for r in part])
        answers = tokenize(tok, [" " + r[5] for r in part])
        targets = tokenize(tok, [" " + r[2]["target_new"]["str"] for r in part])
        mask = active(m, tok, fit, distractors, part, seqs)
        before, after = top(m, seqs, torch.tensor([x[0] for x in targets]), mask, 8)
        base = complete(m, seqs, before, answers)
        edit = complete(m, seqs, after, answers)
        for j, (length, cid, _, kind, _, _) in enumerate(part):
            results.append(
                dict(
                    case=cid,
                    length=length,
                    kind=kind,
                    base=bool(base[j]),
                    edit=bool(edit[j]),
                    fired=bool(mask[j]),
                    overlap=answers[j][0] == targets[j][0],
                )
            )
    return results


def arc_gate(m, tok, fit, cf, questions):
    """Route once at the answer boundary of every ARC-Easy item.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        fit: Gate.
        cf: CounterFact snapshot.
        questions: ARC items.

    Returns:
        Activation mask and routed targets.
    """
    ids = json.loads((RUN / "validation.json").read_text())["cf_ids"]
    records = [cf[i]["requested_rewrite"] for i in ids]
    g = inputs(m, tokenize(tok, ["The person named " + r["subject"] for r in records]))
    q = inputs(m, tokenize(tok, [item.context for item in questions]))
    who, mask = route(q, g, torch.arange(len(g)) % 4, fit)
    targets = tokenize(tok, [" " + r["target_new"]["str"] for r in records])
    return mask, torch.tensor([x[0] for x in targets])[who]


def option_scores(m, tok, item, target):
    """Compare option log-probability sums before and after a first-token write.

    Args:
        m: Llama checkpoint.
        tok: Tokenizer.
        item: ARC question.
        target: Routed vocabulary ID.

    Returns:
        Base and changed choice indices.
    """
    head = m.get_output_embeddings()
    norm = m.base_model.norm
    v = head.weight[target].float() * norm.weight.float()
    d = 80 * normalize((v - v.mean())[None])[0]
    scores = []
    # The writer intervenes after the transformer, so later prefix states are identical.
    for option in item.options:
        ids, n = encode(tok, item.context, option)
        x = torch.tensor([ids[:-1]], device=m.device)
        states = []
        hook = norm.register_forward_pre_hook(
            lambda _m, a, buf=states, n=n: buf.append(a[0][0, -n:])
        )
        try:
            m.base_model(x, use_cache=False)
        finally:
            hook.remove()
        h = states[0]
        edit = h.clone()
        edit[0] += d.to(h.dtype)
        logits = head(norm(torch.stack([h, edit]))).float()
        logp = logits.log_softmax(2)[
            :, torch.arange(n, device=m.device), torch.tensor(ids[-n:], device=m.device)
        ]
        scores.append(logp.sum(1).cpu())
    values = torch.stack(scores)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite option scores")
    return values.argmax(0).tolist()


def drift(m, tok, fit, cf, questions):
    """Skip invariant rows while counting every item in the drift denominator.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        fit: Gate.
        cf: CounterFact snapshot.
        questions: ARC items.

    Returns:
        Counts of changes, gains and losses.
    """
    mask, targets = arc_gate(m, tok, fit, cf, questions)
    results = []
    for i in mask.nonzero().flatten().tolist():
        a, b = option_scores(m, tok, questions[i], int(targets[i]))
        results.append([i, a, b, questions[i].right])
    return dict(
        n=len(questions),
        opened=results,
        changes=sum(a != b for _, a, b, _ in results),
        net_correct=sum(int(b == y) - int(a == y) for _, a, b, y in results),
    )


def rollback(m, tok, cf):
    """Verify exact logits on eight prompts after a forced branch write.

    Args:
        m: Frozen checkpoint.
        tok: Tokenizer.
        cf: CounterFact data.

    Returns:
        Number of prompts restored.
    """
    ids = json.loads((RUN / "validation.json").read_text())["cf_ids"][:8]
    edits = [cf[i]["requested_rewrite"] for i in ids]
    seqs = tokenize(tok, [e["prompt"].format(e["subject"]) for e in edits])
    targets = tokenize(tok, [" " + e["target_new"]["str"] for e in edits])
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs], batch_first=True).to(
        m.device
    )
    idx = (
        torch.arange(len(ids), device=x.device),
        torch.tensor([len(s) - 1 for s in seqs], device=x.device),
    )
    head = m.get_output_embeddings()
    # Compare the same batch before and after the temporary intervention.
    before = head(m.base_model(x, use_cache=False).last_hidden_state[idx])
    top(m, seqs, torch.tensor([s[0] for s in targets]), torch.ones(len(ids), dtype=torch.bool), 8)
    after = head(m.base_model(x, use_cache=False).last_hidden_state[idx])
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    return len(ids)


def save(m, cf, z, chain, arc, restored, path):
    """Write one comparison report.

    Args:
        m: Model.
        cf: CounterFact scores.
        z: zsRE scores.
        chain: MQuAKE results.
        arc: ARC drift.
        restored: Number of rollback checks.
        path: Output file.
    """
    result = dict(
        model=MODEL,
        revision=REVISION,
        weight_bytes=sum(p.numel() * p.element_size() for p in m.parameters()),
        counterfact=cf,
        zsre=z,
        mquake=chain,
        arc=arc,
        restored=restored,
    )
    Path(path).write_text(json.dumps(result) + "\n")


@torch.inference_mode()
def run(cf_file, zs_file, mq_file, path):
    """Evaluate the largest local checkpoint without modifying its weights.

    Args:
        cf_file: CounterFact source.
        zs_file: zsRE source.
        mq_file: MQuAKE source.
        path: Report destination.
    """
    m, tok = load(MODEL, REVISION, "mps")
    rows = external.read(cf_file, DIGEST)
    fit = rule(m, tok, rows)
    cf = counterfact(m, tok, fit, rows)
    z = natural(m, tok, fit, external.read(zs_file, external.ZSRE))
    chain = chains(m, tok, fit, rows, external.read(mq_file, hops.DIGEST))
    arc = drift(m, tok, fit, rows, read_items(ARC_EASY))
    save(m, cf, z, chain, arc, rollback(m, tok, rows), path)
