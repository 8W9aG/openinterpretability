"""Measure greedy continuation and compare the branch to a reloaded native edit."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import normalize

from scripts.knowledge.external import frozen, interval, panels
from scripts.knowledge.relation import FORMS, features


def delta(model, targets):
    """Get the frozen residual write.

    Args:
        model: Pythia.
        targets: One token per request.

    Returns:
        Pre-normalization addition.
    """
    v = model.get_output_embeddings().weight[targets] * model.base_model.final_layer_norm.weight
    return 80 * normalize(v - v.mean(1, keepdim=True))


def forward(model, seqs):
    """Evaluate the backbone without any interventions.

    Args:
        model: Pythia.
        seqs: Token sequences.

    Returns:
        Final logits at the last real position.
    """
    layers = []
    for i in range(0, len(seqs), 16):
        batch = [torch.tensor(s) for s in seqs[i : i + 16]]
        x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        h = model.base_model(x, use_cache=False).last_hidden_state
        layers.append(h[range(len(batch)), [len(s) - 1 for s in batch]])
    return model.get_output_embeddings()(torch.cat(layers))


def teacher(model, tok, c, rows, seqs):
    """Write once using the query alone.

    Args:
        model: Frozen model.
        tok: Tokenizer.
        c: Probe cache.
        rows: Enrollment panel.
        seqs: Token sequences.

    Returns:
        Logits after one optional write.
    """
    who, mask = frozen(model, tok, c, rows, seqs)
    ids = torch.tensor([r[3][0] for r in rows])[who]
    h = features(model.base_model, seqs)[-1] + delta(model, ids) * mask[:, None]
    return model.get_output_embeddings()(model.base_model.final_layer_norm(h))


def greedy(model, seqs, first, answers):
    """Count complete target prefixes under greedy continuation.

    Args:
        model: Frozen model.
        seqs: Query tokens.
        first: First-token predictions.
        answers: Gold sequences.

    Returns:
        Exact prefix matches.
    """
    # Once a token differs, a full match is impossible.
    match = [int(a) == b[0] for a, b in zip(first, answers, strict=True)]
    for i in range(1, max(map(len, answers))):
        live = [j for j, b in enumerate(answers) if match[j] and len(b) > i]
        if not live:
            break
        logits = forward(model, [seqs[j] + answers[j][:i] for j in live])
        for j, pred in zip(live, logits.argmax(1), strict=True):
            match[j] = int(pred) == answers[j][i]
    return torch.tensor(match)


def natural(model, tok, c, rows):
    """Evaluate full zsRE answers and paired locality.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Probe cache.
        rows: zsRE panel.

    Returns:
        Jointly resampled scores.
    """
    seqs = [tok.encode(p) for row in rows for p in row[5] + row[6]]
    answers = [row[3] for row in rows for _ in range(2)]
    base = forward(model, seqs).argmax(1)
    edited = teacher(model, tok, c, rows, seqs).argmax(1)
    keep = [i for i in range(len(seqs)) if i % 3 != 2]
    # Locality compares unedited and edited predictions on the third prompt.
    out = dict(multi=sum(len(r[3]) > 1 for r in rows), changed=interval(base[2::3] != edited[2::3]))
    for name, top in [("base", base), ("edit", edited)]:
        good = greedy(model, [seqs[i] for i in keep], top[keep], answers)
        out[name] = [interval(good[i::2]) for i in range(2)]
        multi = torch.tensor([len(row[3]) > 1 for row in rows])
        out[name + "_multi_hits"] = [int(good[i::2][multi].sum()) for i in range(2)]
    return out


def projection(model):
    """Return the final MLP output layer.

    Args:
        model: Pythia.

    Returns:
        Linear projection.
    """
    return model.base_model.layers[-1].mlp.dense_4h_to_h


def fitting(model, tok, c, rows):
    """Collect design and teacher targets only on known training templates.

    Args:
        model: Frozen model.
        tok: Tokenizer.
        c: Probe cache.
        rows: CounterFact panel.

    Returns:
        Post-GELU values and desired additions.
    """
    seqs = [tok.encode(t.format(r[1])) for r in rows for form in FORMS[:2] for t in form]
    who, mask = frozen(model, tok, c, rows, seqs)
    y = delta(model, torch.tensor([r[3][0] for r in rows])[who]) * mask[:, None]
    # The hook is removed before any native evaluation.
    states = []
    for i in range(0, len(seqs), 16):
        part = seqs[i : i + 16]
        index = range(len(part)), [len(s) - 1 for s in part]
        h = projection(model).register_forward_pre_hook(
            lambda _m, a, idx=index: states.append(a[0][idx])
        )
        try:
            forward(model, part)
        finally:
            h.remove()
    return torch.cat(states), y


def ridge(x, y):
    """Fit a minimum-norm regularized weight change.

    Args:
        x: Design matrix.
        y: Residual targets.

    Returns:
        Dense output-by-neuron update.
    """
    gram = x @ x.T
    return (x.T @ torch.linalg.solve(gram + 0.001 * gram.diag().mean() * torch.eye(len(x)), y)).T


def evaluate(rows, base, logits):
    """Score CounterFact in subject blocks.

    Args:
        rows: Enrollment panel.
        base: Unmodified logits.
        logits: Candidate logits.

    Returns:
        Accuracy, pairwise preference, control changes and KL.
    """
    # Keep prompts for one subject together in the bootstrap.
    top = logits.argmax(1).view(-1, 4)
    new = torch.tensor([r[3][0] for r in rows])
    old = torch.tensor([r[4][0] for r in rows])
    idx = torch.arange(len(rows))
    pair = logits.view(len(rows), 4, -1)
    wins = pair[idx, :, new] > pair[idx, :, old]
    hit = top == new[:, None]
    kl = (base.softmax(1) * (base.log_softmax(1) - logits.log_softmax(1))).sum(1)
    return dict(
        direct=interval(hit[:, 0]),
        transfer=interval(hit[:, 1:3]),
        pair=interval(wins[:, 0]),
        pair_transfer=interval(wins[:, 1:3]),
        changes=interval(top[:, 3] != base.argmax(1)[3::4]),
        control_kl=float(kl[3::4].mean()),
    )


def native(model, rows, seqs, base, change):
    """Edit a temporary checkpoint, reload and verify exact rollback.

    Args:
        model: Frozen checkpoint.
        rows: Evaluation panel.
        seqs: Evaluation sequences.
        base: Unedited logits.
        change: Output weight update.

    Returns:
        Native scores and changed scalar count.
    """
    # Roll back even when checkpoint loading fails.
    weight = projection(model).weight
    original = weight.clone()
    try:
        weight.add_(change)
        count = int((original != weight).sum())
        with TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            loaded = type(model).from_pretrained(folder, local_files_only=True).eval()
            torch.testing.assert_close(projection(loaded).weight, weight, atol=0, rtol=0)
            logits = forward(loaded, seqs)
    finally:
        weight.copy_(original)
    torch.testing.assert_close(forward(model, seqs), base, atol=0, rtol=0)
    return dict(changed_scalars=count, rollback=True, **evaluate(rows, base, logits))


@torch.inference_mode()
def run(model, tok, c, cf_file, zs_file, path):
    """Save all three validation results.

    Args:
        model: Frozen Pythia.
        tok: Tokenizer.
        c: Probe cache.
        cf_file: CounterFact snapshot.
        zs_file: zsRE snapshot.
        path: Output JSON.
    """
    # Fit solely on enrollment forms, then reload for the native comparison.
    cf, cts, z, zt = panels(tok, c, cf_file, zs_file)
    seqs = [tok.encode(p) for row in cf for p in row[5] + row[6]]
    base = forward(model, seqs)
    branch = teacher(model, tok, c, cf, seqs)
    x, y = fitting(model, tok, c, cf)
    result = dict(
        cf_ids=[r[2] for r in cf],
        zs_ids=[r[2] for r in z],
        cf_counts=cts,
        zs_counts=zt,
        base=evaluate(cf, base, base),
        teacher=evaluate(cf, base, branch),
        fit_writes=int((y.norm(dim=1) > 0).sum()),
        native=native(model, cf, seqs, base, ridge(x, y)),
        zsre=natural(model, tok, c, z),
    )
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
