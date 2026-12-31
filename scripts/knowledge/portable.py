"""Replay the frozen pooled gate across checkpoints with different tokenizers."""

import json
import time
from pathlib import Path

import torch
from torch.nn.functional import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.knowledge.external import interval, read
from scripts.knowledge.protect import TRAIN, train
from scripts.knowledge.relation import DIGEST, FORMS

RUN = Path(__file__).parent / "run"
MODELS = {
    "EleutherAI/pythia-70m": "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
    "EleutherAI/pythia-160m": "50f5173d932e8e61f858120bcb800b97af589f46",
    "EleutherAI/pythia-410m": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
}


def load(name, revision, device):
    """Use half precision for the transformer and float32 for gate fitting.

    Args:
        name: Model identifier.
        revision: Pinned commit.
        device: Execution device.

    Returns:
        Frozen model and tokenizer.
    """
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    m = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
    )
    return m.eval().to(device), tok


def tokenize(tok, texts):
    """Keep the raw prompt convention across model families.

    Args:
        tok: Tokenizer.
        texts: Prompt strings.

    Returns:
        Token sequences without special tokens.
    """
    return tok(list(texts), add_special_tokens=False)["input_ids"]


def inputs(model, seqs):
    """Sum real token embeddings in float32.

    Args:
        model: Frozen model.
        seqs: Ragged IDs.

    Returns:
        CPU gate features.
    """
    parts = []
    for i in range(0, len(seqs), 128):
        batch = [torch.tensor(x) for x in seqs[i : i + 128]]
        x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=-1).to(
            model.device
        )
        emb = model.get_input_embeddings()(x.clamp_min(0)).float()
        parts.append((emb * (x >= 0).unsqueeze(-1)).sum(1).cpu())
    return torch.cat(parts)


def rule(model, tok, rows):
    """Fit the frozen rule on the same 48 people for every model.

    Args:
        model: Frozen model.
        tok: Tokenizer.
        rows: CounterFact records.

    Returns:
        Center and relation matrix.
    """
    ids = json.loads((RUN / "probe.json").read_text())["cases"][:48]
    names = [rows[i]["requested_rewrite"]["subject"] for i in ids]
    texts = [t.format(n) for group in FORMS[:2] for n in names for t in group]
    other = [t.format(n) for n in names for t in TRAIN]
    return train(inputs(model, tokenize(tok, texts)), inputs(model, tokenize(tok, other)), 0, 1)


def route(q, g, relations, fit):
    """Use the same cutoff with explicit relation metadata.

    Args:
        q: Query features.
        g: Name features.
        relations: Enrolled relation per person.
        fit: Trained detector.

    Returns:
        Retrieved indices and write mask.
    """
    center, w = fit
    mean = g.mean(0)
    keys = normalize(g - mean)
    who = torch.cat([(normalize(batch - mean) @ keys.T).argmax(1) for batch in q.split(256)])
    score = (normalize(q - center) @ w).gather(1, relations[who, None]).flatten()
    return who, score >= 0.4


def residual(model, norm, seqs):
    """Capture the last real pre-norm activation of each prompt.

    Args:
        model: Frozen model.
        norm: Final norm.
        seqs: Batch of IDs.

    Returns:
        Residuals on the device.
    """
    batch = [torch.tensor(s) for s in seqs]
    x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).to(model.device)
    idx = (
        torch.arange(len(batch), device=x.device),
        torch.tensor([len(s) - 1 for s in batch], device=x.device),
    )
    saved = []
    # The adapter needs the residual before the frozen normalization.
    hook = norm.register_forward_pre_hook(lambda _m, a: saved.append(a[0][idx]))
    try:
        model.base_model(x, use_cache=False)
    finally:
        hook.remove()
    if not torch.isfinite(saved[0]).all():
        raise ValueError("Nonfinite residual")
    return saved[0]


def top(model, seqs, targets, mask, batch_size):
    """Return both next tokens with a common final readout.

    Args:
        model: Frozen checkpoint.
        seqs: Prompts.
        targets: Routed token IDs.
        mask: Write mask.
        batch_size: Prompts per batch.

    Returns:
        Base and intervention top tokens.
    """
    net = model.base_model
    norm = net.final_layer_norm if hasattr(net, "final_layer_norm") else net.norm
    head = model.get_output_embeddings()
    results = []
    # Apply the identical centered direction even on RMS-normalized models.
    for i in range(0, len(seqs), batch_size):
        part = slice(i, i + batch_size)
        h = residual(model, norm, seqs[part])
        v = head.weight[targets[part].to(model.device)].float() * norm.weight.float()
        delta = 80 * normalize(v - v.mean(1, keepdim=True))
        edit = h + delta.to(h.dtype) * mask[part, None].to(model.device)
        logits = head(norm(torch.stack([h, edit])))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        results.append(logits.argmax(2).cpu())
    return torch.cat(results, 1)


def complete(model, seqs, first, answers):
    """Greedily extend exact prefixes for multi-token evaluation.

    Args:
        model: Frozen checkpoint.
        seqs: Queries.
        first: First tokens.
        answers: Target tokens per prompt.

    Returns:
        Full answer prefix indicators.
    """
    good = first == torch.tensor([a[0] for a in answers])
    for j in range(1, max(map(len, answers))):
        live = [i for i, a in enumerate(answers) if len(a) > j and good[i]]
        if not live:
            break
        zero = torch.zeros(len(live), dtype=torch.long)
        pred = top(model, [seqs[i] + answers[i][:j] for i in live], zero, zero.bool(), 8)[0]
        good[live] = pred == torch.tensor([answers[i][j] for i in live])
    return good


def evaluate(model, tok, fit, names, groups, answers):
    """Score each group of questions with one trailing protected prompt.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        fit: Frozen rule.
        names: Enrolled subjects.
        groups: Prompt sets per subject.
        answers: Alternate answer strings.

    Returns:
        Accuracy, locality, retrieval and resource counts.
    """
    gallery = inputs(model, tokenize(tok, ["The person named " + n for n in names]))
    seqs = tokenize(tok, [p for group in groups for p in group])
    who, mask = route(inputs(model, seqs), gallery, torch.arange(len(names)) % 4, fit)
    ids = tokenize(tok, [" " + a for a in answers])
    base, edit = top(model, seqs, torch.tensor([a[0] for a in ids])[who], mask, 8)
    width = len(groups[0])
    keep = [i for i in range(len(seqs)) if (i + 1) % width]
    # Remove the final control before comparing complete continuations.
    out = dict(
        multi=sum(len(a) > 1 for a in ids),
        gallery_bytes=gallery.numel() * 4,
        identity=int((who == torch.arange(len(seqs)) // width).sum()),
        changed=interval(base[width - 1 :: width] != edit[width - 1 :: width]),
    )
    for label, pred in [("base", base), ("edit", edit)]:
        hits = complete(
            model, [seqs[i] for i in keep], pred[keep], [ids[i // width] for i in keep]
        ).view(len(names), -1)
        out[label] = [interval(hits[:, 0]), interval(hits[:, 1:])]
    return out


def counterfact(model, tok, fit, rows):
    """Recover exactly the preselected 32 subjects and prompts.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        fit: Trained gate.
        rows: CounterFact records.

    Returns:
        Scores.
    """
    ids = json.loads((RUN / "validation.json").read_text())["cf_ids"]
    edits = [rows[i]["requested_rewrite"] for i in ids]
    names = [e["subject"] for e in edits]
    groups = [
        [e["prompt"].format(n), *rows[i]["paraphrase_prompts"], "The height of " + n + " is"]
        for i, e, n in zip(ids, edits, names, strict=True)
    ]
    return evaluate(model, tok, fit, names, groups, [e["target_new"]["str"] for e in edits])


@torch.inference_mode()
def run(name, device, source, path):
    """Write one measured cross-model result.

    Args:
        name: Model identifier.
        device: Torch device.
        source: CounterFact file.
        path: JSON destination.
    """
    start = time.monotonic()
    model, tok = load(name, MODELS[name], device)
    rows = read(source, DIGEST)
    # Refit only the relation map because the embedding basis is model specific.
    result = counterfact(model, tok, rule(model, tok, rows), rows)
    result.update(
        model=name,
        revision=MODELS[name],
        device=device,
        seconds=time.monotonic() - start,
        weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
    )
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
