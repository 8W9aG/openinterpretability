"""Read complete answers from cached last-block states."""

import torch
from torch.nn import functional as F


def inputs(d, site):
    """Return the existing MLP input or the new layer's normalized residual.

    Args:
        d: State batch.
        site: Width or layer.
    """
    return d["x"] if site == "width" else F.layer_norm(d["z"], (512,))


def gates(pre, act, x, key):
    """Use the same positive half-space for each thresholded activation.

    Args:
        pre: Centered gate input in units of the training margin.
        act: Activation name.
        x: Model states.
        key: Learned gate rows.
    """
    h = pre.relu()
    if act == "jumprelu":
        return (pre + 1) * (pre > 0)
    if act == "jump":
        return (pre > 0).float()
    if act == "square":
        return h.square()
    if act == "glu":
        return h * (x @ key.T)
    if act == "top1":
        return h * (h == h.amax(1, keepdim=True))
    if act == "gelu":
        return F.gelu(pre * 3) / 3
    if act == "linear":
        return x @ key.T
    return h


def apply_patch(d, p, model):
    """Read the patch on the complete batch, without owner or answer metadata.

    Args:
        d: Input states.
        p: Frozen tensors.
        model: Pythia model.
    """
    x = inputs(d, p["site"])
    if p["act"] == "linear":
        return (x @ p["k"].T) @ p["w"], torch.ones(len(x), len(p["w"]), dtype=torch.bool)
    if p["act"] == "memit":
        mlp = model.gpt_neox.layers[-1].mlp
        delta = torch.cat(
            [
                (mlp.act(mlp.dense_h_to_4h(a.to(model.device))) @ p["w"].to(model.device)).cpu()
                for a in x.split(1024)
            ]
        )
        return delta, torch.ones(len(x), 1, dtype=torch.bool)
    pre = x @ p["k"].T + p["b"]
    return gates(pre, p["act"], x, p["k"]) @ p["w"], pre > 0


def logits(model, z):
    """Read the model's actual last normalization and vocabulary matrix.

    Args:
        model: Frozen model.
        z: Post-block residuals.
    """
    return model.get_output_embeddings()(
        model.gpt_neox.final_layer_norm(z.to(model.device))
    ).float()


def totals(d, values, standard=False):
    """Sum per-token log probabilities or count greedy errors per LAMBADA answer.

    Args:
        d: Event table.
        values: One number per score term.
        standard: Omit the last newline.
    """
    _, _, q, k, last = d["events"]
    out = values.new_full((len(d["right"]), int(k.max()) + 1), -torch.inf)
    out[q, k] = 0
    out.index_put_((q, k), values * (1 - last if standard else 1), accumulate=True)
    return out


def read_events(model, d, z, index):
    """Return total-score contributions for the requested states only.

    Args:
        model: Pythia.
        d: Event table.
        z: Residuals in original order.
        index: Rows to recompute.
    """
    row, tok, *_ = d["events"]
    selected = torch.isin(row, index)
    mapping = torch.empty(len(z), dtype=torch.long)
    mapping[index] = torch.arange(len(index))
    local = mapping[row[selected]]
    out = torch.empty(len(local))
    for offset in range(0, len(index), 512):
        part = (local >= offset) & (local < offset + 512)
        log = logits(model, z[index[offset : offset + 512]])
        where = (local[part] - offset).to(model.device)
        target = tok[selected][part].to(model.device)
        if d["greedy"]:
            value = (log.argmax(1)[where] != target).float()
        else:
            value = log.log_softmax(1)[where, target]
        out[part] = value.cpu()
    return selected, out


def marks(d, values):
    """Read correctness in prompt order, including the standard ARC control.

    Args:
        d: Event table.
        values: Token contributions.
    """
    if d["greedy"]:
        return (totals(d, values)[:, 0] == 0).int(), None
    return tuple((totals(d, values, mode).argmax(1) == d["right"]).int() for mode in (False, True))


def base(model, d):
    """Cache the base contributions once per evaluation set.

    Args:
        model: Pythia.
        d: State batch.
    """
    _, d["values"] = read_events(model, d, d["z"], torch.arange(len(d["z"])))
    d["base"], d["standard"] = marks(d, d["values"])


def evaluate(model, d, p):
    """Score the patch, rerunning the vocabulary projection wherever output changed.

    Args:
        model: Frozen model.
        d: One split.
        p: Patch.
    """
    delta, opened = apply_patch(d, p, model)
    # A smooth activation can change a logit even with a closed gate.
    changed = delta.ne(0).any(1)
    rows = changed.nonzero().flatten()
    values = d["values"].clone()
    selected, v = read_events(model, d, d["z"] + delta, rows)
    values[selected] = v
    hit, std = marks(d, values)
    old = d["base"]
    count = int(old.sum())
    fired = opened.any(1)
    return dict(
        n=len(hit),
        base=count,
        right=int(hit.sum()),
        kept=int((old * hit).sum()),
        gained=int(((1 - old) * hit).sum()),
        lost=int((old * (1 - hit)).sum()),
        standard=int(std.sum()) if std is not None else None,
        open=int(fired.sum()),
        states=len(fired),
        changed=len(rows),
        touched=len(d["owner"][fired].unique()),
        leak=int((changed & ~fired).sum()),
    )


def corpus(model, d, p):
    """Measure forward KL and exact pass-through on all corpus tokens.

    Args:
        model: Frozen model.
        d: Corpus states.
        p: One patch.
    """
    delta, opened = apply_patch(d, p, model)
    changed = delta.ne(0).any(1)
    rows = changed.nonzero().flatten()
    total = 0.0
    for ix in rows.split(512):
        if len(ix):
            a = logits(model, d["z"][ix]).log_softmax(1)
            b = logits(model, d["z"][ix] + delta[ix]).log_softmax(1)
            total += float((a.exp() * (a - b)).sum())
    fired = opened.any(1)
    return dict(
        n=len(changed),
        opened=int(fired.sum()),
        changed=len(rows),
        leak=int((changed & ~fired).sum()),
        kl=total / len(changed),
    )


def load(model, path, names):
    """Read only the requested partitions. Keep outcome data out of the fitting pass.

    Args:
        model: Pythia.
        path: Run folder.
        names: Split names.
    """
    data = {}
    for name in names:
        d = data[name] = torch.load(path / f"{name}.pt", weights_only=True)
        if "events" in d:
            d["greedy"] = name == "lambada"
            base(model, d)
    return data
