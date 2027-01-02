"""Evaluate capital gains and the clean request gate in one decoder traversal."""

import json
from contextlib import ExitStack

import torch

from scripts.knowledge import copy_read as c
from scripts.knowledge import final_read as f
from scripts.knowledge import premise as p
from scripts.knowledge import request_gate as g
from scripts.knowledge import single_read as fit
from scripts.knowledge import subject as s
from scripts.knowledge import transfer_read as t
from scripts.knowledge import wording as w

FRESH = (
    "\nName the capital city of its nation:",
    "\nWhich city serves as the capital of the country this city belongs to? Answer:",
)


def metadata(records):
    """Route from the two marked subjects and the request text alone.

    Args:
        records: Evaluation prompts.

    Returns:
        Subject matches and capital indicators in prompt order.
    """
    pairs = [
        (a.casefold() == b.casefold(), "capital" in tail.casefold().split())
        for a, b, *_, tasks in records
        for tail, _, _ in tasks
    ]
    return torch.tensor(pairs).T


def forward(model, batch, routes, fitted, mask, gains, override=None):
    """Read gate features from the first lane and select the result after the pass.

    Args:
        model: Frozen transformer.
        batch: Aligned prompt tokens and assertion boundaries.
        routes: Subject and request indicators.
        fitted: Gate threshold and reference vectors.
        mask: Original head selection.
        gains: Fact multipliers shared by the batch or supplied per request.
        override: Optional request openings and vetoes, still subject to subject matching.

    Returns:
        Unedited logits, selected logits, gate scores and decisions.
    """
    clean, donor, _, start = batch
    subject, fact = routes
    final = torch.where(
        fact[None, :, None, None],
        gains[:, None, None, :] if gains.ndim == 2 else gains,
        3 * mask[:, None, None, :],
    )
    weights = fit.coefficients(clean, mask, final)
    data, end = p.batch(model, clean + donor + clean + clean)
    with ExitStack() as stack:
        s.h.attach(
            stack, model, data, start, s.h.r.differences(clean, donor), weights.to(model.device)
        )
        output = model.base_model(data, use_cache=False, output_hidden_states=True)
    # The source lane has no intervention, including before the classifier layer.
    rule, banks = fitted
    state = output.hidden_states[rule["layer"] + 1][end].chunk(4)[0]
    features = torch.nn.functional.normalize(state.float().cpu(), dim=-1)
    scores = g.margin(features[None], banks).flatten()
    active = subject & torch.isfinite(scores) & (scores > rule["cutoff"])
    if override is not None:
        allow, veto = override
        active = subject & torch.isfinite(scores) & (active | allow) & ~veto
    a, _, b, _ = output.last_hidden_state[end].chunk(4)
    base, edited = model.get_output_embeddings()(torch.cat((a, b))).float().cpu().chunk(2)
    return base, torch.where(active[:, None], edited, base), scores, active


def evaluate(model, tok, records, fitted, mask, gains):
    """Archive single-pass predictions followed by a separate rollback check.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        records: Full prompt panel.
        fitted: Request rule.
        mask: Earlier heads.
        gains: Final capital gains.

    Returns:
        Raw observations in question order.
    """
    _, _, batch = s.encode(tok, records)
    routes = metadata(records)
    result = dict(records=records, clean=[], single=[], scores=[], active=[])
    for i in range(0, len(batch[0]), 24):
        part = tuple(x[i : i + 24] for x in batch)
        base, edited, scores, active = forward(
            model, part, routes[:, i : i + 24], fitted, mask, gains
        )
        result["clean"].extend(w.winners(tok, base, part[2]))
        result["single"].extend(w.winners(tok, edited, part[2]))
        result["scores"].extend(scores.tolist())
        result["active"].extend(active.tolist())
    result["rollback"] = f.clean(model, tok, batch)
    return result


@torch.inference_mode()
def main(varied=False):
    """Freeze the saved gains before opening replay and fresh panels.

    Args:
        varied: Evaluate the exploratory fit and measure standalone clean scores first.
    """
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = w.frozen(model)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    key = "varied" if varied else "single"
    record = json.loads((p.ROOT / f"premise-{key}-fit.json").read_text())
    gains = torch.tensor(record["gains"])
    for j, tail in enumerate(c.HELD + FRESH):
        records = t.panel(True, (t.FORMS["labels"][0], tail))
        if varied:
            _, _, batch = s.encode(tok, records)
            before = f.clean(model, tok, batch)
        result = evaluate(model, tok, records, fitted, mask, gains)
        if varied:
            result["before"] = before
        p.write(f"{key}-{j}", result)
        print(j, len(f.hits(result["single"], 8)), flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
