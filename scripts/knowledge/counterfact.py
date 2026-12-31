"""Reproduce the CounterFact lexical routing pilot and matched controls."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
DIGEST = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"


# Use two distinct relations per subject category. Keep the common final cue.
CONTROLS = {}
for relations, left, right in [
    (
        "P19 P20 P101 P103 P106 P1303 P140 P1412 P27 P39 P413 P641 P937",
        "The year of birth of {} is",
        "The surname of {} is",
    ),
    (
        "P136",
        "The first letter of the name of {} is",
        "The number of recordings by {} is",
    ),
    ("P131 P17 P138 P190 P276 P37", "The population of {} is", "The latitude of {} is"),
    ("P159 P463 P740", "The founding year of {} is", "The number of members of {} is"),
    (
        "P176 P178 P364 P407 P449 P495",
        "The release year of {} is",
        "The first letter of the name of {} is",
    ),
]:
    for relation in relations.split():
        CONTROLS[relation] = [left, right]


def suffixes(rows, cases):
    """Learn suffixes on the final records, excluding all edited subjects.

    Args:
        rows: CounterFact source.
        cases: Edited subjects.

    Returns:
        Suffix sets indexed by relation.
    """
    templates = defaultdict(set)
    for row in rows[-5000:]:
        r = row["requested_rewrite"]
        s = r["subject"]
        if s in cases:
            continue
        for p in row["paraphrase_prompts"]:
            if s in p:
                left, right = p.rsplit(s, 1)
                if right.strip():
                    templates[r["relation_id"]].add(("{}" + right).strip())
                else:
                    templates[r["relation_id"]].add((" ".join(left.split()[-3:]) + " {}").strip())
    return templates


def split(rows, encode):
    """Build the pilot split, using only other subjects to learn suffixes.

    Args:
        rows: Ordered CounterFact records.
        encode: Token encoder without special tokens.

    Returns:
        Keys, suffixes, and evaluation rows.
    """
    cases = {}
    for row in rows:
        r = row["requested_rewrite"]
        s = r["subject"]
        a, b = [encode(" " + r[k]["str"]) for k in ["target_new", "target_true"]]
        if len(a) == len(b) == 1 and a != b and s not in cases:
            cases[s] = (row, r, a[0], b[0])
        if len(cases) == 100:
            break
    templates = suffixes(rows, cases)
    tests = []
    keys = []
    for s, (row, r, a, b) in cases.items():
        direct = r["prompt"].format(s)
        keys.append((s, direct, r["relation_id"]))
        for kind, ps in [
            ("direct", [direct]),
            ("paraphrase", row["paraphrase_prompts"]),
            ("neighbor", row["neighborhood_prompts"]),
            (
                "unrelated",
                [
                    s + " was mentioned in the book titled",
                    "The number of letters in the name " + s + " is",
                ],
            ),
        ]:
            for p in ps:
                tests.append((row["case_id"], kind, p, a, b))

    # Append to preserve the original batch boundaries for the pilot.
    for s, (row, r, a, b) in cases.items():
        for template in CONTROLS[r["relation_id"]]:
            tests.append((row["case_id"], "wrong_relation", template.format(s), a, b))
    return keys, templates, tests


def route(p, keys, templates):
    """Find exact, subject and template routes. The last delta row is zero.

    Args:
        p: Prompt.
        keys: Ordered edit keys.
        templates: Relation suffixes.

    Returns:
        Three edit indices, with -1 for no change.
    """
    hits = [
        i for i, (s, _, _) in enumerate(keys) if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", p)
    ]
    if not hits:
        return [-1] * 3
    i = max(hits, key=lambda j: len(keys[j][0]))
    s, direct, rel = keys[i]
    exact = p == direct
    gated = exact or any(p.endswith(t.replace("{}", s)) for t in templates[rel])
    return [i if exact else -1, i, i if gated else -1]


def residual(net, norm, x, seqs):
    """Capture the last real token of each padded input before final normalization.

    Args:
        net: Pythia transformer.
        norm: Final layer norm.
        x: Padded token IDs.
        seqs: Unpadded sequences.

    Returns:
        Normalized and unnormalized final states.
    """
    index = range(len(seqs)), [len(t) - 1 for t in seqs]
    saved = []
    hook = norm.register_forward_pre_hook(lambda _module, args: saved.append(args[0][index]))
    try:
        base = net(x, use_cache=False).last_hidden_state[index]
    finally:
        hook.remove()
    torch.testing.assert_close(base, norm(saved[0]))
    return base, saved[0]


@torch.inference_mode()
def replay(m, encode, keys, templates, tests):
    """Evaluate all routes on the same final residual.

    Args:
        m: Pythia checkpoint.
        encode: Token encoder.
        keys: Edit keys.
        templates: Relation suffixes.
        tests: Evaluation rows.

    Returns:
        Token choices and pairwise wins in input order.
    """
    net = m.base_model
    norm = net.final_layer_norm
    head = m.get_output_embeddings().weight
    # Center the output direction because the final layer norm removes its mean.
    basis = head[[a for _, kind, _, a, _ in tests if kind == "direct"]] * norm.weight
    basis -= basis.mean(1, keepdim=True)
    delta = torch.nn.functional.normalize(basis, dim=1) * 80
    delta = torch.cat([delta, torch.zeros_like(delta[:1])])
    records = []
    for start in range(0, len(tests), 32):
        part = tests[start : start + 32]
        seqs = [torch.tensor(encode(p)) for _, _, p, _, _ in part]
        x = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        routes = torch.tensor([route(p, keys, templates) for _, _, p, _, _ in part])
        base, hidden = residual(net, norm, x, seqs)
        states = torch.cat([base[:, None], norm(hidden[:, None] + delta[routes])], 1)
        logits = states @ head.T
        top = logits.argmax(-1)
        for j, (cid, kind, _, a, b) in enumerate(part):
            records.append(
                dict(
                    case=cid,
                    kind=kind,
                    routes=routes[j].tolist(),
                    new_wins=(logits[j, :, a] > logits[j, :, b]).tolist(),
                    top=top[j].tolist(),
                    new=a,
                )
            )
    return records


def main():
    """Write the raw decisions for the pinned benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # The first 100 eligible edits depend on the exact source order.
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected CounterFact snapshot")
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION).eval()

    def encode(s):
        """Tokenize without special tokens.

        Args:
            s: Input string.

        Returns:
            Vocabulary indices.
        """
        return tok.encode(s, add_special_tokens=False)

    records = replay(m, encode, *split(json.loads(data), encode))
    args.output.write_text(json.dumps(dict(hash=DIGEST, revision=REVISION, records=records)) + "\n")


if __name__ == "__main__":
    main()
