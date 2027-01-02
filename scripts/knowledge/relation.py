"""Extract a balanced subject-by-relation probe from CounterFact."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.knowledge.counterfact import DIGEST, MODEL, REVISION

RELATIONS = ("P19", "P27", "P103", "P106")
FORMS = (
    (
        "The birthplace of {} is",
        "The citizenship of {} is",
        "The mother tongue of {} is",
        "The occupation of {} is",
    ),
    ("{} was born in", "{} is a citizen of", "{} grew up speaking", "{} works as"),
    (
        "{} has a place of birth in",
        "{} holds a passport from",
        "{} has a native language of",
        "{} has a job as",
    ),
    (
        "The city where {} was born is",
        "The nation of which {} is a citizen is",
        "The first language spoken by {} is",
        "The profession pursued by {} is",
    ),
    (
        "{} comes from the birth city of",
        "{} has nationality in",
        "{} originally spoke",
        "{} earns a living as",
    ),
)


def subjects(rows, encode):
    """Take 24 different subjects per relation outside the original pilot.

    Args:
        rows: CounterFact records in original order.
        encode: Token encoder without special tokens.

    Returns:
        Ordered tuples of case, subject, new token and old token.
    """
    # Exclude the entire prefix from the earlier lexical pilot.
    used = {r["requested_rewrite"]["subject"] for r in rows[:126]}
    groups = {k: [] for k in RELATIONS}
    for row in rows[126:]:
        r = row["requested_rewrite"]
        key, name = r["relation_id"], r["subject"]
        if key not in groups or name in used or len(groups[key]) >= 24:
            continue
        a, b = [encode(" " + r[k]["str"]) for k in ("target_new", "target_true")]
        if len(a) == len(b) == 1 and a != b:
            used.add(name)
            groups[key].append((row["case_id"], name, a[0], b[0]))
    return [r for group in zip(*groups.values(), strict=True) for r in group]


def prompts(cases):
    """Use two training forms, one development form and two held-out forms.

    Args:
        cases: Interleaved fact records.

    Returns:
        Flat prompts ending with one neutral enrollment per subject.
    """
    results = []
    for i, form in enumerate(FORMS):
        group = cases[:48] if i < 2 else cases[48:64] if i == 2 else cases[64:]
        results.extend(t.format(name) for _, name, _, _ in group for t in form)
    return results + ["The person named " + name for _, name, _, _ in cases]


@torch.inference_mode()
def features(model, seqs):
    """Extract only the last real token after each block and before final norm.

    Args:
        model: Pythia backbone.
        seqs: Token sequences.

    Returns:
        Layer-by-prompt-by-hidden tensor, starting at the embedding.
    """
    outputs = []
    # Capture the unnormalized residual for later edits.
    for i in range(0, len(seqs), 32):
        batch = [torch.tensor(x) for x in seqs[i : i + 32]]
        index = range(len(batch)), [len(x) - 1 for x in batch]
        x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        saved = []
        h = model.final_layer_norm.register_forward_pre_hook(
            lambda _m, a, buf=saved, idx=index: buf.append(a[0][idx])
        )
        try:
            out = model(x, use_cache=False, output_hidden_states=True)
        finally:
            h.remove()
        outputs.append(torch.stack([v[index] for v in out.hidden_states[:-1]] + saved))
    return torch.cat(outputs, 1)


def extract(source, output):
    """Cache the model features and source identifiers.

    Args:
        source: CounterFact path.
        output: Local torch cache.
    """
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected CounterFact snapshot")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION).float().eval()
    cases = subjects(json.loads(data), tok.encode)
    if len(cases) != 96:
        raise ValueError("Need 96 subjects")
    seqs = [tok.encode(p, add_special_tokens=False) for p in prompts(cases)]
    hidden = features(model.base_model, seqs)
    torch.save(dict(cases=cases, hidden=hidden, seqs=seqs), output)
