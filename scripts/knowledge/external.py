"""Independent subject panels for the frozen four-relation detector."""

import hashlib
import json
import re
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.gate import pool
from scripts.knowledge.protect import TRAIN, train
from scripts.knowledge.relation import DIGEST, FORMS, RELATIONS

ZSRE = "8a371d512f8a6ab175db4ef672181d5c0e52da23298cb51e5a2eeea2f89aa9cd"
PATTERNS = (
    "birthplace|city .*born|where was .*born",
    "nationality|citizen of",
    "native language|mother tongue|first language",
    "occupation|profession",
)


def read(path, digest):
    """Load the exact dataset used in the report.

    Args:
        path: Input path.
        digest: SHA-256.

    Returns:
        Parsed records.
    """
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected benchmark snapshot")
    return json.loads(data)


def form(text, name):
    """Normalize punctuation, subject and case for template exclusion.

    Args:
        text: Prompt.
        name: Subject string.

    Returns:
        Word sequence.
    """
    return " ".join(re.findall(r"\w+", text.replace(name, " SUBJECT ").lower()))


def cf_rows(rows, tok):
    """Retain original CounterFact prompts and both distinct paraphrases.

    Args:
        rows: CounterFact dataset.
        tok: Pythia tokenizer.

    Yields:
        Eligible source records with the new and true tokens.
    """
    seen = {form(t, "{}") for group in FORMS for t in group}
    for r in rows[126:-5000]:
        edit = r["requested_rewrite"]
        name = edit["subject"]
        if edit["relation_id"] not in RELATIONS:
            continue
        a, b = [tok.encode(" " + edit[k]["str"]) for k in ("target_new", "target_true")]
        if len(a) != 1 or len(b) != 1 or a == b:
            continue
        tests = [edit["prompt"].format(name), *r["paraphrase_prompts"]]
        # Remove unrelated prefix material when checking suffix templates.
        forms = {form(text, name) for text in tests}
        tails = {form(name + text.rsplit(name, 1)[-1], name) for text in tests}
        if len(forms) == 3 and not (forms | tails) & seen:
            yield (
                RELATIONS.index(edit["relation_id"]),
                name,
                r["case_id"],
                a,
                b,
                tests,
                ["The height of " + name + " is"],
            )


def zs_rows(rows, tok):
    """Assign a relation from the source template only.

    Args:
        rows: zsRE records.
        tok: Tokenizer.

    Yields:
        Candidate edits including multi-token answers.
    """
    # Exclude ambiguous sources before reading the rephrase.
    for i, r in enumerate(rows):
        name = r["subject"]
        template = r["src"].replace(name, "{}").lower()
        matches = [j for j, pat in enumerate(PATTERNS) if re.search(pat, template)]
        if len(matches) == 1 and "{}" in template and r["alt"] and r["alt"] not in r["answers"]:
            yield (
                matches[0],
                name,
                i,
                tok.encode(" " + r["alt"]),
                [],
                [r["src"], r["rephrase"]],
                [r["loc"].removeprefix("nq question: ")],
            )


def balance(stream, excluded, n):
    """Freeze equal-sized interleaved galleries.

    Args:
        stream: Candidate records.
        excluded: Names in previous studies.
        n: Subjects per relation.

    Returns:
        Selected records and candidate counts before balancing.
    """
    groups = [[] for _ in RELATIONS]
    used = set(excluded)
    for row in stream:
        if row[1] not in used:
            groups[row[0]].append(row)
            used.add(row[1])
    if min(map(len, groups)) < n:
        raise ValueError("Insufficient distinct subjects")
    return [r for group in zip(*(g[:n] for g in groups), strict=True) for r in group], list(
        map(len, groups)
    )


def frozen(model, tok, c, rows, seqs):
    """Apply the development-selected rule with a new enrollment gallery.

    Args:
        model: Frozen Pythia.
        tok: Tokenizer.
        c: Probe cache.
        rows: Balanced enrollment.
        seqs: Query tokens.

    Returns:
        Identity indices and write mask.
    """
    emb = model.get_input_embeddings()
    other = [tok.encode(t.format(name)) for _, name, _, _ in c["cases"][:48] for t in TRAIN]
    center, w = train(pool(emb, c["seqs"][:384]), pool(emb, other), 0, 1)
    g = pool(emb, [tok.encode("The person named " + r[1]) for r in rows])
    q = pool(emb, seqs)
    who = (normalize(q - g.mean(0)) @ normalize(g - g.mean(0)).T).argmax(1)
    score = (normalize(q - center) @ w).gather(1, (who % 4)[:, None]).flatten()
    return who, score >= 0.4


def interval(values):
    """Resample subjects with their repeated prompts together.

    Args:
        values: Subject by prompt indicators.

    Returns:
        Numerator, denominator and percentile interval for the mean.
    """
    n = len(values)
    idx = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(16345))
    means = values.float().view(n, -1).mean(1)[idx].mean(1)
    return [
        int(values.sum()),
        values.numel(),
        *torch.quantile(means, torch.tensor([0.025, 0.975])).tolist(),
    ]


def panels(tok, c, cf_file, zs_file):
    """Construct disjoint enrollment panels for both benchmarks.

    Args:
        tok: Tokenizer.
        c: Probe cache.
        cf_file: CounterFact snapshot.
        zs_file: zsRE snapshot.

    Returns:
        Balanced rows and eligible counts.
    """
    raw = read(cf_file, DIGEST)
    used = {r["requested_rewrite"]["subject"] for r in raw[:126] + raw[-5000:]} | {
        r[1] for r in c["cases"]
    }
    cf, cts = balance(cf_rows(raw, tok), used, 8)
    z, zt = balance(zs_rows(read(zs_file, ZSRE), tok), used | {r[1] for r in cf}, 8)
    return cf, cts, z, zt
