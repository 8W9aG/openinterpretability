"""Does a gate read from the copy mechanism make a better fix than a text probe (#5240, exp. 6)?

Arm I of the fix plan (#5220) puts a corrector after Pythia-70m's last block, behind a
gate. The gate is a linear probe on the residual stream, fitted with no explanation
(#5233's ``logistic_corpus`` probe). Experiment 6 of #5240 asks whether a gate keyed on
the mechanism that the explanation names does better. That gate reads the attention of
the copy heads to the first clause's unit, and the subjects' cosine after layer 2.

This script fits **one** corrector with the gate held open, with the plan's settings for
arm I. Then it puts each gate in front of that corrector:

- **mechanism:** a logistic regression on the copy heads' attention and the subject cosine.
- **attention_only:** the same, on the attention alone. It is the part of the mechanism
  gate that corpus text can give. On corpus text it reads each copy head's strongest
  attention to an earlier token (the proxy of #5233).
- **text:** arm I's own gate, :func:`openinterpretability.fix.gated.fit_gate`.
- **random:** :data:`RANDOM_DIRECTIONS` random directions on the same residual states, each
  signed and thresholded on the fitted data with the text gate's rule. This is the null.
- **open:** no gate.

The corrector acts after the last block, so it changes the logits only at the position
where it acts. A gate in front of it is therefore exact per position: the base logits
where the gate is shut, the corrected logits where it opens. So one fit serves every gate,
and the comparison measures the gate alone.

    uv run python scripts/mechanism_gate_fix.py --out docs/analyses/mechanism-gate-fix.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import click
import torch

_SPEC = importlib.util.spec_from_file_location(
    "copy_gate", Path(__file__).with_name("copy_gate.py")
)
copy_gate = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("copy_gate", copy_gate)
_SPEC.loader.exec_module(copy_gate)

RANDOM_DIRECTIONS = 200  # random gates in the null, as in #5233
BOOTSTRAP = 1000  # resamples of each interval
SEED = 5240
MU = 1.0  # the gentle term's weight, as in the plan's ``I-mu1`` setting
CORPUS_DOCS_TOKENS = 2000  # characters of each corpus document that copy_gate reads


def share_interval(hits: list[bool], seed: int = SEED,
                   resamples: int = BOOTSTRAP) -> tuple[float, float]:  # fmt: skip
    """A 95% bootstrap interval of the share of ``hits`` that are True.

    Args:
        hits: One value per item.
        seed: The seed of the resamples.
        resamples: How many resamples.

    Returns:
        The low and high ends of the interval.

    Examples:
        >>> share_interval([True] * 10)
        (1.0, 1.0)
    """
    rng = random.Random(seed)
    n = len(hits)
    values = sorted(sum(rng.choices(hits, k=n)) / n for _ in range(resamples))
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def paired_difference(a: list[bool], b: list[bool], seed: int = SEED,
                      resamples: int = BOOTSTRAP) -> tuple[float, float, float]:  # fmt: skip
    """The difference of two shares on the same items, with a paired 95% bootstrap interval.

    Args:
        a: The first gate's hits, one per item.
        b: The second gate's hits, on the same items.
        seed: The seed of the resamples.
        resamples: How many resamples.

    Returns:
        The share of ``a`` minus the share of ``b``, and the interval's two ends.

    Examples:
        >>> paired_difference([True, True], [False, False])
        (1.0, 1.0, 1.0)
    """
    rng = random.Random(seed)
    n = len(a)
    diff = [float(x) - float(y) for x, y in zip(a, b, strict=True)]
    values = sorted(sum(rng.choices(diff, k=n)) / n for _ in range(resamples))
    return sum(diff) / n, values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def gate_row(name: str, wrong_open: torch.Tensor, fixed: torch.Tensor, right_open: torch.Tensor,
             broken: torch.Tensor, corpus_open: torch.Tensor | None,
             corpus_kl: torch.Tensor) -> dict:  # fmt: skip
    """One gate's measures in front of the corrector.

    A held-out wrong copy is fixed when the gate opens on it and the corrector makes it
    right. A right copy is broken when the gate opens on it and the corrector makes it wrong.
    The corpus KL is the mean over all the tokens. It is the corrector's KL where the gate
    opens, and zero where the gate is shut.

    Args:
        name: The gate's name.
        wrong_open: True where the gate opens, one per held-out wrong copy.
        fixed: True where the corrector makes the wrong copy right.
        right_open: True where the gate opens, one per held-out right copy.
        broken: True where the corrector makes the right copy wrong.
        corpus_open: True where the gate opens, one per corpus test token, or None when the
            gate cannot be read on corpus text.
        corpus_kl: The corrector's KL(base ‖ corrected) at each corpus test token.

    Returns:
        The row.

    Examples:
        >>> t = torch.tensor
        >>> r = gate_row("g", t([True, False]), t([True, True]), t([True]), t([False]),
        ...              t([True, False]), t([0.2, 0.4]))
        >>> r["fixed"], r["broken"], r["corpus_open"], r["corpus_kl"]
        (0.5, 0.0, 0.5, 0.1)
        >>> gate_row("g", t([True]), t([True]), t([True]), t([True]), None, t([1.0]))["corpus_kl"]
    """
    hits = (wrong_open & fixed).tolist()
    low, high = share_interval(hits)
    row = {"table": "gate", "gate": name,
           "opens_wrong": round(float(wrong_open.float().mean()), 4),
           "fixed": round(sum(hits) / len(hits), 4), "fixed_low": round(low, 4),
           "fixed_high": round(high, 4),
           "opens_right": round(float(right_open.float().mean()), 4),
           "broken": round(float((right_open & broken).float().mean()), 4),
           "corpus_open": None, "corpus_kl": None}  # fmt: skip
    if corpus_open is not None:
        row["corpus_open"] = round(float(corpus_open.float().mean()), 4)
        row["corpus_kl"] = round(float((corpus_kl * corpus_open.float()).mean()), 6)
    return row


def random_gates(fit_x: torch.Tensor, n_pos: int, n_right: int, scored: list[torch.Tensor],
                 count: int = RANDOM_DIRECTIONS, seed: int = SEED,
                 share: float = 0.05) -> list[list[torch.Tensor]]:  # fmt: skip
    """Random-direction gates, fitted with the text gate's rule, and where each opens.

    ``fit_x`` holds the fitted states in the text gate's order: wrong copies, right copies,
    then corpus tokens. Each direction is signed so that the fitted wrong copies score
    higher than the rest on average. Its threshold is the higher of two cuts, as in
    :func:`openinterpretability.fix.gated.fit_gate`. One cut lets through at most ``share``
    of the fitted right copies. The other lets through at most ``share`` of the fitted
    corpus tokens.

    Args:
        fit_x: The fitted states, ``[n_pos + n_right + c, hidden]``.
        n_pos: How many fitted wrong copies lead ``fit_x``.
        n_right: How many fitted right copies follow them.
        scored: Sets of states to gate, each ``[k, hidden]``.
        count: How many directions.
        seed: The seed of the directions.
        share: The most of each fitted negative group that may open.

    Returns:
        For each direction, one open mask per set in ``scored``.

    Examples:
        >>> x = torch.tensor([[3.0], [2.0], [-1.0], [-2.0], [-3.0]])
        >>> [m.tolist() for m in random_gates(x, 2, 1, [torch.tensor([[5.0], [-5.0]])], 1)[0]]
        [[True, False]]
    """
    from openinterpretability.fix.gated import cut

    rng = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        r = torch.randn(fit_x.shape[1], generator=rng)
        s = fit_x @ r
        sign = 1.0 if s[:n_pos].mean() >= s[n_pos:].mean() else -1.0
        s = sign * s
        t = max(cut(s[n_pos : n_pos + n_right], share), cut(s[n_pos + n_right :], share))
        out.append([(sign * (x @ r)) > t for x in scored])
    return out


def null_row(rows: list[dict]) -> dict:
    """The null's summary: the median and the 95th percentile of each measure over its gates.

    Args:
        rows: One :func:`gate_row` for each random gate.

    Returns:
        The summary row.

    Examples:
        >>> rows = [{"fixed": v, "broken": 0.0, "corpus_open": v, "corpus_kl": v}
        ...         for v in (0.1, 0.2, 0.3)]
        >>> null_row(rows)["fixed_median"], null_row(rows)["fixed_95"]
        (0.2, 0.3)
    """
    out = {"table": "null", "gate": "random", "directions": len(rows)}
    for key in ("fixed", "broken", "corpus_open", "corpus_kl"):
        values = sorted(r[key] for r in rows)
        out[f"{key}_median"] = values[len(values) // 2]
        out[f"{key}_95"] = values[min(len(values) - 1, int(0.95 * len(values)))]
    return out


def mechanism_gate(fit: list[dict], cols: int) -> tuple:
    """Fit the mechanism gate on the fitted prompts' measures, as #5233 does.

    Args:
        fit: The fitted prompts' measures from ``copy_gate.measure``, with ``wrong`` set.
        cols: 4 for the attention and the subject cosine, 3 for the attention alone.

    Returns:
        The scaler, the weights, the bias and the threshold.
    """
    x = torch.tensor([[*m["attention"], m["cosine"]][:cols] for m in fit])
    y = torch.tensor([float(m["wrong"]) for m in fit])
    oof = copy_gate._out_of_fold("logistic", x, y)
    threshold = copy_gate.threshold(oof[y == 0].tolist())
    scale = copy_gate.Scaler(x)
    w, b = copy_gate.logistic(scale(x), y)
    return scale, w, b, threshold


def mechanism_opens(gate: tuple, measures: list[dict], cols: int) -> torch.Tensor:
    """Where the mechanism gate opens on prompts.

    Args:
        gate: The gate, from :func:`mechanism_gate`.
        measures: The prompts' measures.
        cols: The gate's feature count.

    Returns:
        True where it opens, one per prompt.
    """
    scale, w, b, threshold = gate
    x = torch.tensor([[*m["attention"], m["cosine"]][:cols] for m in measures])
    return (scale(x) @ w + b) > threshold


@torch.no_grad()
def _corpus(runner, corrector, texts: list[str], hook: str, tokens: int):  # pragma: no cover
    """Per corpus token: the gate's states, the copy heads' proxy and the corrector's KL.

    It needs a loaded model, so no unit test reaches it. The tokens are those that
    ``copy_gate.corpus_states`` reads, past each text's first.

    Args:
        runner: The base model's runner.
        corrector: The fitted corrector, not hooked in.
        texts: Corpus documents.
        hook: The hook point that the text gate reads.
        tokens: How many tokens to read.

    Returns:
        The states, the attention proxy and the KL, one row per token.
    """
    from openinterpretability.patches.graph import Graph, hook_point

    seen: list[torch.Tensor] = []
    handle = hook_point(Graph(runner.model), hook,
                        lambda x: seen.append(x.detach().float()) or None)  # fmt: skip
    states, attn, kls, have = [], [], [], 0
    try:
        for text in texts:
            enc = runner.encode(text[:CORPUS_DOCS_TOKENS])
            if enc["input_ids"].shape[1] < 3:
                continue
            out = runner.model(**enc, output_attentions=True)
            state = seen.pop()[0, 1:]
            base = torch.log_softmax(out.logits[0, 1:].float(), -1)
            with corrector:
                fixed = torch.log_softmax(runner.model(**enc).logits[0, 1:].float(), -1)
            seen.pop()
            kls.append((base.exp() * (base - fixed)).sum(-1))
            heads = [out.attentions[la][0, h, 1:, 1:] for la, h in copy_gate.COPY_HEADS]
            attn.append(torch.stack([a.max(dim=-1).values for a in heads], dim=1).float())
            states.append(state)
            have += state.shape[0]
            if have >= tokens:
                break
    finally:
        handle.remove()
    return torch.cat(states)[:tokens], torch.cat(attn)[:tokens], torch.cat(kls)[:tokens]


@torch.no_grad()
def _answers(runner, corrector, items) -> tuple:  # pragma: no cover - loads a model
    """Whether each prompt answers right, without and with the corrector.

    Args:
        runner: The base model's runner.
        corrector: The fitted corrector, not hooked in.
        items: The family's items.

    Returns:
        Two masks, base and corrected: True where the top token is the right unit.
    """
    from openinterpretability.fix.family import token, top_tokens

    prompts = [i.prompt for i in items]
    right = torch.tensor([token(runner.tokenizer, i.right) for i in items])
    base = torch.tensor(top_tokens(runner.model, runner.tokenizer, prompts)) == right
    with corrector:
        fixed = torch.tensor(top_tokens(runner.model, runner.tokenizer, prompts)) == right
    return base, fixed


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/mechanism-gate-fix.jsonl"))  # fmt: skip
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--steps", default=200, show_default=True, help="The corrector's most steps.")
def main(out: Path, corpus: Path, steps: int) -> None:  # long-function: one run; pragma: no cover
    """Fit the corrector, put each gate in front of it, and write the rows.

    Args:
        out: Where to write the rows.
        corpus: The corpus of the gentle term and of the corpus measures.
        steps: The corrector's most optimiser steps.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.arms import Gentle, train
    from openinterpretability.fix.family import FAMILY, MODEL, read_family
    from openinterpretability.fix.gated import (
        CORPUS_NEGATIVES,
        Gate,
        GatedLayer,
        fit_gate,
        last_states,
        window_states,
    )
    from openinterpretability.fix.layer import LAYER_LR, STOP_SHARE
    from openinterpretability.fix.plan import LAMBDA
    from openinterpretability.fix.wordings import train_windows
    from openinterpretability.patches.graph import Graph
    from openinterpretability.scans.evidence import read_corpus

    torch.manual_seed(SEED)
    runner = _load_runner(MODEL, "cpu", "float32", attn_implementation="eager")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    model, tok = runner.model, runner.tokenizer
    fam = read_family(FAMILY)
    windows = train_windows(tok, corpus, "cpu")
    graph = Graph(model)
    layer = len(graph.layers) - 1
    hook = f"blocks.{layer}.hook_resid_post"

    # The text gate: arm I's own, fitted as fit_gated fits it.
    pos = last_states(model, tok, [i.prompt for i in fam.train], hook)
    right = last_states(model, tok, [i.prompt for i in fam.retain], hook)
    corpus_fit = window_states(model, windows, hook, CORPUS_NEGATIVES)
    text = fit_gate(pos, right, corpus_fit, hook)
    click.echo(f"text gate fitted on {len(pos)} wrong, {len(right)} right, "
               f"{len(corpus_fit)} corpus states")  # fmt: skip

    # One corrector, fitted with the gate held open.
    w_out = graph.weight(f"blocks.{layer}.mlp.W_out")
    hidden = int(w_out.shape[0])
    always = Gate(hook, torch.zeros(hidden), 1.0, 0.0)
    corrector = GatedLayer(graph, layer, int(w_out.shape[1]), hidden, always)
    click.echo(f"fitting the corrector: up to {steps} steps")
    losses = train(runner, corrector, fam, LAMBDA, steps, gentle=Gentle(MU, windows),
                   lr=LAYER_LR, stop=STOP_SHARE)  # fmt: skip
    click.echo(f"fitted in {len(losses)} steps, last loss {losses[-1]:.4f}")

    # The held-out prompts: answers, and each gate's features.
    wrong_base, wrong_fixed = _answers(runner, corrector, fam.heldout)
    right_base, right_fixed = _answers(runner, corrector, fam.right_heldout)
    fixed = ~wrong_base & wrong_fixed
    broken = right_base & ~right_fixed
    rows = {r["prompt"]: r for r in copy_gate.family()}
    fit_rows = [rows[i.prompt] for i in fam.train + fam.retain]
    test_rows = [rows[i.prompt] for i in fam.heldout + fam.right_heldout]
    measured = []
    for n, r in enumerate(fit_rows + test_rows, 1):
        measured.append({**copy_gate.measure(runner, r), "wrong": r["kind"] == "wrong_copy"})
        if n % 200 == 0:
            click.echo(f"measured {n}/{len(fit_rows) + len(test_rows)} prompts")
    fit_m, test_m = measured[: len(fit_rows)], measured[len(fit_rows) :]
    n_wrong = len(fam.heldout)
    held_x = last_states(model, tok, [i.prompt for i in fam.heldout + fam.right_heldout], hook)

    texts = read_corpus(corpus)[0]
    c_states, c_attn, c_kl = _corpus(runner, corrector, texts, hook, copy_gate.CORPUS_TOKENS)
    c_states, c_attn, c_kl = (t[copy_gate.CORPUS_FIT :] for t in (c_states, c_attn, c_kl))
    click.echo(f"read {len(c_kl)} corpus test tokens")

    def row(name, held_open, corpus_open):
        """One gate's row from where it opens on held-out prompts and corpus tokens.

        Args:
            name: The gate's name.
            held_open: True where it opens: the held-out wrong copies, then the right copies.
            corpus_open: True where it opens on each corpus test token, or None.
        """
        return gate_row(name, held_open[:n_wrong], fixed, held_open[n_wrong:], broken,
                        corpus_open, c_kl)  # fmt: skip

    mech = mechanism_gate(fit_m, 4)
    att = mechanism_gate(fit_m, 3)
    scale, w, b, t = att
    opens = {"open": torch.ones(len(test_m), dtype=torch.bool),
             "text": text.opens(held_x).bool(),
             "mechanism": mechanism_opens(mech, test_m, 4),
             "attention_only": mechanism_opens(att, test_m, 3)}  # fmt: skip
    out_rows = [
        row("open", opens["open"], torch.ones(len(c_kl), dtype=torch.bool)),
        row("text", opens["text"], text.opens(c_states).bool()),
        row("mechanism", opens["mechanism"], None),
        row("attention_only", opens["attention_only"], (scale(c_attn) @ w + b) > t),
    ]
    fit_x = torch.cat([pos, right, corpus_fit])
    null = [row("random", h, c) for h, c in random_gates(fit_x, len(pos), len(right),
                                                         [held_x, c_states])]  # fmt: skip
    hits = {k: (v[:n_wrong] & fixed).tolist() for k, v in opens.items()}
    diffs = []
    for a, b2 in (("mechanism", "text"), ("attention_only", "text")):
        d, lo, hi = paired_difference(hits[a], hits[b2])
        diffs.append(
            {
                "table": "difference",
                "a": a,
                "b": b2,
                "measure": "fixed",
                "difference": round(d, 4),
                "low": round(lo, 4),
                "high": round(hi, 4),
            }
        )
    meta = {"table": "metadata", "issue": 5240, "experiment": 6, "model": MODEL,
            "family": str(FAMILY), "train": len(fam.train), "retain": len(fam.retain),
            "heldout_wrong": n_wrong, "heldout_right": len(fam.right_heldout),
            "corpus_test_tokens": len(c_kl), "steps": len(losses), "lambda": LAMBDA, "mu": MU,
            "corrector_fixes": int(fixed.sum()), "corrector_breaks": int(broken.sum()),
            "random_directions": RANDOM_DIRECTIONS, "bootstrap": BOOTSTRAP, "seed": SEED,
            "text_threshold": text.threshold,
            "mechanism_weights": [round(float(v), 4) for v in mech[1]]}  # fmt: skip
    all_rows = [meta, *out_rows, null_row(null), *diffs]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in all_rows[1:]:
        click.echo(json.dumps(r))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
