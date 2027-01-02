"""Generate names greedily while measuring interference across four relations."""

import json
import re

import torch

from scripts.knowledge import atomic_eval as a
from scripts.knowledge import name_read as n
from scripts.knowledge import relations as r

NAMES = {
    "book": (
        ("Jane Austen",),
        ("Stephen King",),
        ("Isaac Asimov",),
        ("Homer",),
        ("Dan Brown",),
        ("Emma Donoghue",),
        ("Carl Sagan",),
        ("Virginia Woolf",),
    ),
    "company": (
        ("Jeff Bezos",),
        ("Michael Dell",),
        ("Frederick Smith", "Frederick W. Smith", "Frederick Wallace Smith", "Fred Smith"),
        ("Henry Ford",),
        ("Sam Walton",),
        ("William Boeing", "William E. Boeing", "William Edward Boeing"),
        ("Conrad Hilton",),
        ("Pierre Omidyar",),
    ),
}
ROLE = re.compile(r"\b(author|founder)\b", re.I)
ENTITY = re.compile(r"\b(book|company)\b", re.I)


def mixed(tok, i):
    """Append name requests to a paired geography and element batch.

    Args:
        tok: Tokenizer.
        i: Selection index.

    Returns:
        Requests, model inputs, direct probes and accepted names.
    """
    records, batch = a.mixed(tok, r.PAIRS["element"], r.PAIRS["country"], i)
    probes, answers = [], []
    for kind in NAMES:
        group = r.panel(kind, requests=n.forms(kind))[2 * i : 2 * i + 2]
        records.extend(group)
        x, y, labels, start = r.encode(tok, kind, group)
        # Keep full-name scoring separate from the earlier one-token scorer.
        for k, (_, tail) in enumerate(n.forms(kind)):
            labels[2 * k + 1] = None
            probes.append(f"{kind.capitalize()}: {group[0][3]}" + tail)
            answers.append(NAMES[kind][i ^ 1])
        batch = (batch[0] + x, batch[1] + y, batch[2] + labels, torch.cat((batch[3], start)))
    return records, batch, probes, answers


def route(records, geo, atomic, book, company):
    """Extend the previous policy by matching the words in each request.

    Args:
        records: Mixed requests.
        geo: Capital gains.
        atomic: Element gains.
        book: Author gains.
        company: Founder gains.

    Returns:
        Routes, overrides and per-request gains.
    """
    routes, override, gains = a.policy(records, geo, atomic)
    tails = [tail for row in records for tail, _, _ in row[-1]]
    roles = [ROLE.search(tail) for tail in tails]
    fact = torch.tensor([bool(m) for m in roles])
    founder = torch.tensor([bool(m and m[0].lower() == "founder") for m in roles])
    routes[1] |= fact
    override[0] |= fact | torch.tensor([bool(ENTITY.search(q)) for q in tails])
    values = torch.where(
        founder[None, :, None, None], company[:, None, None, :], book[:, None, None, :]
    )
    return routes, override, torch.where(fact[None, :, None, None], values, gains)


def measure(tok, ids, answers):
    """Require a complete leading name with a boundary after the surname.

    Args:
        tok: Tokenizer.
        ids: Generated token sequences.
        answers: Accepted variants per request.

    Returns:
        First-token and complete-name matches with raw output.
    """
    results = []
    for seq, names in zip(ids, answers, strict=True):
        text = tok.decode(seq)
        first = {row[0] for row in r.p.tokenize(tok, [" " + name for name in names])}
        hit = any(re.match(re.escape(name) + r"\b", text.lstrip()) for name in names)
        results.append(dict(ids=seq, text=text, first=seq[0] in first, hit=hit))
    return results


def ordinary(model, tok, inputs, answers):
    """Generate eight unrestricted tokens directly from the base model.

    Args:
        model: Decoder.
        tok: Tokenizer.
        inputs: Prompt tokens.
        answers: Labels used only after decoding.

    Returns:
        Name scores.
    """
    ids = [[] for _ in inputs]
    for _ in range(8):
        data, end = r.p.batch(model, [x + y for x, y in zip(inputs, ids, strict=True)])
        hidden = model.base_model(data, use_cache=False).last_hidden_state[end]
        tokens = model.get_output_embeddings()(hidden).argmax(1).tolist()
        for seq, token in zip(ids, tokens, strict=True):
            seq.append(token)
    return measure(tok, ids, answers)


def generate(model, tok, batch, mask, policy, fitted, answers):
    """Run the mixed prefill and continue the name requests without gold prefixes.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        batch: Mixed inputs.
        mask: Entity heads.
        policy: Routes, overrides and per-row gains.
        fitted: Reference bank and classifier.
        answers: Labels used only for scoring.

    Returns:
        All first predictions and the six generated names.
    """
    routes, override, gains = policy
    _, logits, _, active = r.e.forward(model, batch, routes, fitted, mask, gains, override)
    out = dict(rows=r.score(tok, logits, batch[2]), active=active.tolist())
    # Only the six own-subject name requests need more tokens.
    idx = [21, 23, 25, 31, 33, 35]
    ids = logits[idx].argmax(1, keepdim=True).tolist()
    starts = torch.tensor([len(batch[0][i]) - 1 for i in idx])
    for _ in range(7):
        x, y = (
            [lane[i] + suffix for i, suffix in zip(idx, ids, strict=True)] for lane in batch[:2]
        )
        weights = n.weights(x, mask, gains[:, idx], starts) * active[idx][None, :, None, None]
        part = x, y, None, batch[3][idx]
        tokens = r.e.s.h.forward(model, part, weights.to(model.device)).argmax(1).tolist()
        for seq, token in zip(ids, tokens, strict=True):
            seq.append(token)
    out["names"] = measure(tok, ids, answers)
    return out


def compare(model, tok, i, mask, fitted, values, builder=mixed):
    """Compare joint routing with the previous two relations on identical inputs.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        i: Subject index.
        mask: Previously selected heads.
        fitted: Classifier and reference bank.
        values: Four frozen matrices.
        builder: Construct the aligned panel for this subject.

    Returns:
        Evidence for one subject.
    """
    records, batch, probes, answers = builder(tok, i)
    out = dict(records=records, answers=answers, probes=probes)
    out["clean"] = r.plain(model, tok, batch[0], batch[2])
    out["literal"] = r.plain(model, tok, batch[1], batch[2])
    out["direct"] = ordinary(model, tok, r.p.tokenize(tok, probes), answers)
    for key, lane in (("original", batch[0]), ("replacement", batch[1])):
        out[key] = ordinary(model, tok, [lane[k] for k in (21, 23, 25, 31, 33, 35)], answers)
    # Use the same batch shape for the earlier routing policy and its extension.
    geo, atomic, book, company = values
    routes, override, gains = a.policy(records, geo, atomic)
    _, logits, _, _ = r.e.forward(model, batch, routes, fitted, mask, gains, override)
    out["prior"] = r.score(tok, logits, batch[2])
    for key, b, c in (("shared", 3 * mask, 3 * mask), ("separate", book, company)):
        policy = route(records, geo, atomic, b, c)
        out[key] = generate(model, tok, batch, mask, policy, fitted, answers)
    out["rollback"] = r.plain(model, tok, batch[0], batch[2])
    return out


@torch.inference_mode()
def evaluate(builder=mixed):
    """Run the frozen four-way comparison without changing the decoder.

    Args:
        builder: Request and pairing function.

    Returns:
        One set of predictions per subject.
    """
    model, tok = r.p.load(r.p.L, r.p.PINS[r.p.L], "mps")
    mask, rule = r.e.w.frozen(model)
    banks = r.e.g.samples(model, tok, r.p.panel(0)[:12], r.e.g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    values = [
        torch.tensor(json.loads((r.p.ROOT / f"premise-{key}.json").read_text())["gains"])
        for key in ("varied-fit", "atomic-fit", "name-book", "name-company")
    ]
    results = []
    for i in range(len(r.PEOPLE)):
        result = compare(model, tok, i, mask, fitted, values, builder)
        results.append(result)
        print(i, [x["text"] for x in result["separate"]["names"]], flush=True)
    return results


def main():
    """Save the original adjacent-pair comparison."""
    r.p.write("name-eval", evaluate())


if __name__ == "__main__":  # pragma: no cover
    main()
