"""Test the frozen gate on MQuAKE cases whose edits are supported."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.evaluate_gate import delta, forward, greedy
from scripts.knowledge.external import read
from scripts.knowledge.gate import pool
from scripts.knowledge.protect import TRAIN, train
from scripts.knowledge.relation import RELATIONS, features

DIGEST = "ce27a39c39f2983512b9b5578fadea5fbe352e5368f49d64f38d37ce304edc80"


def requests(rows):
    """Keep every chain whose single required edit has a supported relation.

    Args:
        rows: MQuAKE source records.

    Yields:
        Chain length, case ID, rewrite, prompt type, text and answer.
    """
    for row in rows:
        edits = row["requested_rewrite"]
        if len(edits) != 1 or edits[0]["relation_id"] not in RELATIONS:
            continue
        edit = edits[0]
        hops = row["new_single_hops"]
        key = len(hops), row["case_id"], edit
        for question in row["questions"]:
            yield (*key, "final", question, row["new_answer"])
        for hop in hops:
            kind = "edited" if hop["question"] == edit["question"] else "other"
            yield (*key, kind, hop["question"], hop["answer"])


def decisions(model, tok, c, part, seqs):
    """Enroll each separate edit with the same 31 inactive distractors.

    Args:
        model: Frozen Pythia.
        tok: Tokenizer.
        c: Feature cache.
        part: Batch of requests.
        seqs: Tokenized prompts.

    Returns:
        Activation mask for the single active edit.
    """
    emb = model.get_input_embeddings()
    other = [tok.encode(t.format(name)) for _, name, _, _ in c["cases"][:48] for t in TRAIN]
    center, w = train(pool(emb, c["seqs"][:384]), pool(emb, other), 0, 1)
    # Keep the first slot active and the other prototypes as identity controls.
    names = [tok.encode("The person named " + r[2]["subject"]) for r in part]
    queries = pool(emb, seqs)
    distractors = pool(emb, c["seqs"][-31:])
    g = torch.cat([pool(emb, names)[:, None], distractors.expand(len(part), -1, -1)], 1)
    avg = g.mean(1, keepdim=True)
    sim = (normalize(g - avg, dim=2) * normalize(queries[:, None] - avg, dim=2)).sum(2)
    rel = [RELATIONS.index(r[2]["relation_id"]) for r in part]
    scores = (normalize(queries - center) @ w)[range(len(rel)), rel]
    return (sim.argmax(1) == 0) & (scores >= 0.4)


def batch(model, tok, c, part):
    """Compare greedy answers with the edit on and removed.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Training cache.
        part: Evaluation requests.

    Yields:
        Per-question base and edited successes.
    """
    # The answer is used only to score the greedy continuation.
    seqs = [tok.encode(r[4]) for r in part]
    answers = [tok.encode(" " + r[5]) for r in part]
    mask = decisions(model, tok, c, part, seqs)
    targets = [tok.encode(" " + r[2]["target_new"]["str"])[0] for r in part]
    h = features(model.base_model, seqs)[-1] + delta(model, torch.tensor(targets)) * mask[:, None]
    edit = model.get_output_embeddings()(model.base_model.final_layer_norm(h))
    before = greedy(model, seqs, forward(model, seqs).argmax(1), answers)
    after = greedy(model, seqs, edit.argmax(1), answers)
    for i, (length, cid, _, kind, _, _) in enumerate(part):
        yield dict(
            length=length,
            case=cid,
            kind=kind,
            fired=bool(mask[i]),
            base=bool(before[i]),
            edit=bool(after[i]),
        )


@torch.inference_mode()
def run(model, tok, c, source, path):
    """Evaluate eligible chains and save per-question outcomes.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Training cache.
        source: Pinned snapshot.
        path: Output JSON.
    """
    rows = read(source, DIGEST)
    tests = list(requests(rows))
    outcomes = []
    for start in range(0, len(tests), 64):
        outcomes.extend(batch(model, tok, c, tests[start : start + 64]))
    Path(path).write_text(json.dumps(dict(total=len(rows), rows=outcomes)) + "\n")
