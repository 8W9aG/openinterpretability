"""Does a more generic key generalise better at equal interference (#5240, exp. 5)?

A key says where a fix acts. Experiment 5 of #5240 compares keys of four kinds of
genericity, each in front of the **same** corrector:

- **exact:** the prompt is one of the fitted prompts (no explanation).
- **template:** the prompt has the original wording's form,
  ``A <X> has <n> <unit> and a <Y> has <m>`` (no explanation).
- **fact:** the second subject is in the table of fitted facts (subject → unit), and the
  first clause's unit is not that subject's unit. The explanation says that the error is a
  fact outvoted by a copy, so this key reads the fact and the copy (explanation-guided).
- **mechanism:** experiment 6's gate on the copy heads' attention and the subject cosine
  (explanation-guided). Here it reads every wording: the positions come from the prompt's
  character offsets.
- **probe:** arm I's linear probe on the last block's output, as the learned reference.
- **open:** no key.

The corrector is experiment 6's: one residual MLP block after the last block, fitted on the
155 train prompts with the gate held open. It changes the logits only at the position where
it acts, so a key in front of it is exact per prompt. One fit serves every key.

The test sets come from ``docs/analyses/copy-family-wordings.jsonl``. The direct test of a
key's genericity is the train facts in the 13 other wordings: the same facts in new text.

    uv run python scripts/key_genericity.py --out docs/analyses/key-genericity.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import click
import torch


def _load(name: str):
    """Load a sibling script as a module.

    Args:
        name: The script's file name, with no suffix.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return sys.modules[name]


mgf = _load("mechanism_gate_fix")
copy_gate = sys.modules["copy_gate"]

WORDINGS = Path("docs/analyses/copy-family-wordings.jsonl")
_W = r"[\w-]+"
_N = rf"{_W}(?: {_W})?"  # a number of one or two words, such as "a hundred"
TEMPLATE = re.compile(rf"An? ({_W}) has ({_N}) ({_W}) and an? ({_W}) has ({_N})")
CORPUS_TAIL = 200  # characters of the text before a corpus token that the text keys read
TAIL_TOKENS = 60  # tokens decoded for that text: more than CORPUS_TAIL characters in practice
FACT_WORDS = 10  # words before a corpus token in which the fact key looks for a subject
SETS = ("heldout", "train_facts_reworded", "new_facts_reworded")  # the wrong-copy test sets
PAIRS = (("fact", "template"), ("fact", "exact"), ("mechanism", "template"), ("fact", "probe"))


def fact_table(rows: list[dict]) -> dict[str, str]:
    """The fitted facts: each train prompt's second subject and its right unit.

    Args:
        rows: The train prompts' rows, with ``second`` and ``right``.

    Returns:
        The unit of each subject.

    Raises:
        ValueError: Two train prompts give one subject two units.

    Examples:
        >>> fact_table([{"second": "car", "right": " wheels"}])
        {'car': ' wheels'}
    """
    table: dict[str, str] = {}
    for r in rows:
        if table.setdefault(r["second"], r["right"]) != r["right"]:
            raise ValueError(f"{r['second']!r} has two units in the train facts")
    return table


def exact_opens(prompts: list[str], fitted: set[str]) -> torch.Tensor:
    """The exact-text key: open where the prompt is a fitted prompt.

    Args:
        prompts: The prompts.
        fitted: The fitted prompts.

    Returns:
        True where the key opens, one per prompt.

    Examples:
        >>> exact_opens(["a", "b"], {"a"}).tolist()
        [True, False]
    """
    return torch.tensor([p in fitted for p in prompts], dtype=torch.bool)


def template_opens(prompts: list[str]) -> torch.Tensor:
    """The template key: open where the prompt has the original wording's form.

    Args:
        prompts: The prompts.

    Returns:
        True where the key opens, one per prompt.

    Examples:
        >>> template_opens(["A spider has eight legs and a car has four",
        ...                 "A spider has eight legs, but a car has four"]).tolist()
        [True, False]
    """
    return torch.tensor([bool(TEMPLATE.fullmatch(p)) for p in prompts], dtype=torch.bool)


def fact_opens(rows: list[dict], table: dict[str, str]) -> torch.Tensor:
    """The fact key: open where the second subject's fitted unit is not the first clause's.

    Args:
        rows: The prompts' rows, with ``second`` and ``copied`` (the first clause's unit).
        table: The fitted facts, from :func:`fact_table`.

    Returns:
        True where the key opens, one per prompt.

    Examples:
        >>> t = {"car": " wheels"}
        >>> fact_opens([{"second": "car", "copied": " legs"},
        ...             {"second": "car", "copied": " wheels"},
        ...             {"second": "ant", "copied": " legs"}], t).tolist()
        [True, False, False]
    """
    return torch.tensor([r["second"] in table and table[r["second"]] != r["copied"]
                         for r in rows], dtype=torch.bool)  # fmt: skip


def text_key_opens(tail: str, fitted: set[str], subjects: set[str]) -> dict[str, bool]:
    """Where the text keys open at a corpus token, from the text up to and with the token.

    On corpus text there is no parse. So the fact key opens when one of the fitted subjects
    is in the last :data:`FACT_WORDS` words. Corpus text has no first clause's unit, so the
    unit check cannot shut it. That makes this an upper bound on its false opens.

    Args:
        tail: The last characters of the text, up to and with the token.
        fitted: The fitted prompts.
        subjects: The fitted facts' subjects.

    Returns:
        Whether the exact, template and fact keys open.

    Examples:
        >>> text_key_opens("I said a car has four", {"x"}, {"car"})
        {'exact': False, 'template': False, 'fact': True}
        >>> text_key_opens("Then: A spider has eight legs and a car has four", set(), set())
        {'exact': False, 'template': True, 'fact': False}
    """
    words = re.findall(_W, tail)[-FACT_WORDS:]
    return {"exact": any(tail.endswith(p) for p in fitted),
            "template": bool(re.search(rf"(?:^|\W){TEMPLATE.pattern}$", tail)),
            "fact": any(w in subjects for w in words)}  # fmt: skip


def word_token(offsets: list[tuple[int, int]], text: str, word: str, last: bool) -> int:
    """The position of the token that holds a whole word's last character.

    Args:
        offsets: Each token's character span.
        text: The prompt.
        word: The word, with or without a leading space.
        last: Find the last whole-word match, else the first.

    Returns:
        The token's position.

    Raises:
        ValueError: The word is not in the text.

    Examples:
        >>> word_token([(0, 1), (1, 8), (8, 12)], "A spider has", "spider", False)
        1
        >>> word_token([(0, 2), (2, 4)], "a b", " c", True)
        Traceback (most recent call last):
        ValueError: 'c' is not in 'a b'
    """
    w = word.strip()
    found = list(re.finditer(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text))
    if not found:
        raise ValueError(f"{w!r} is not in {text!r}")
    end = (found[-1] if last else found[0]).end() - 1
    return next(i for i, (a, b) in enumerate(offsets) if a <= end < b)


def pooled_right(opens: torch.Tensor, broken: torch.Tensor, original: torch.Tensor) -> dict:
    """A key's interference on right copies, in the original wording and in the others.

    Args:
        opens: True where the key opens, one per right copy.
        broken: True where the corrector makes the right copy wrong.
        original: True where the right copy is in the original wording.

    Returns:
        The shares opened and broken, in each group.

    Examples:
        >>> t = torch.tensor
        >>> pooled_right(t([True, True]), t([True, False]), t([True, False]))
        {'right_open_original': 1.0, 'right_broken_original': 1.0, \
'right_open_reworded': 1.0, 'right_broken_reworded': 0.0}
    """
    out = {}
    for name, mask in (("original", original), ("reworded", ~original)):
        o, b = opens[mask], (opens & broken)[mask]
        out[f"right_open_{name}"] = round(float(o.float().mean()), 4) if len(o) else None
        out[f"right_broken_{name}"] = round(float(b.float().mean()), 4) if len(b) else None
    return out


def key_row(name: str, wrong: dict[str, tuple[torch.Tensor, torch.Tensor]], right: dict,
            corpus_open: torch.Tensor | None, corpus_kl: torch.Tensor) -> dict:  # fmt: skip
    """One key's measures in front of the corrector.

    Args:
        name: The key's name.
        wrong: For each wrong-copy test set: where the key opens, and where the corrector
            makes the wrong copy right.
        right: The key's :func:`pooled_right` measures.
        corpus_open: True where the key opens on each corpus test token, or None when it
            cannot be read on corpus text.
        corpus_kl: The corrector's KL(base ‖ corrected) at each corpus test token.

    Returns:
        The row.

    Examples:
        >>> t = torch.tensor
        >>> r = key_row("k", {"heldout": (t([True, False]), t([True, True]))}, {}, None, t([1.0]))
        >>> r["heldout_open"], r["heldout_fixed"], r["corpus_kl"]
        (0.5, 0.5, None)
    """
    row: dict = {"table": "key", "key": name}
    for s, (opens, fixed) in wrong.items():
        hits = (opens & fixed).tolist()
        low, high = mgf.share_interval(hits)
        row |= {f"{s}_n": len(hits), f"{s}_open": round(float(opens.float().mean()), 4),
                f"{s}_fixed": round(sum(hits) / len(hits), 4), f"{s}_low": round(low, 4),
                f"{s}_high": round(high, 4)}  # fmt: skip
    row |= right
    row["corpus_open"] = row["corpus_kl"] = None
    if corpus_open is not None:
        row["corpus_open"] = round(float(corpus_open.float().mean()), 4)
        row["corpus_kl"] = round(float((corpus_kl * corpus_open.float()).mean()), 6)
    return row


@torch.no_grad()
def _measure(runner, row: dict) -> dict:  # pragma: no cover - loads a model
    """The mechanism gate's features of one prompt, in any wording.

    It needs a loaded model, so no unit test reaches it. The features are those of
    ``copy_gate.measure``. The first subject's last token is its first whole-word match, and
    the second subject's is its last match.

    Args:
        runner: The loaded model.
        row: The prompt's row.

    Returns:
        The copy heads' attention to the first clause's unit, and the subject cosine.
    """
    enc = runner.tokenizer(row["prompt"], return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    ids = torch.tensor([enc["input_ids"]])
    out = runner.model(input_ids=ids, output_hidden_states=True, output_attentions=True)
    unit = word_token(offsets, row["prompt"], row["copied"], last=False)
    x_end = word_token(offsets, row["prompt"], row["first"], last=False)
    y_end = word_token(offsets, row["prompt"], row["second"], last=True)
    mid = out.hidden_states[copy_gate.MISMATCH_LAYER + 1][0]
    cosine = float(torch.nn.functional.cosine_similarity(mid[x_end], mid[y_end], dim=0))
    attention = [float(out.attentions[la][0, h, -1, unit]) for la, h in copy_gate.COPY_HEADS]
    return {"attention": attention, "cosine": cosine}


@torch.no_grad()
def _corpus(runner, corrector, texts: list[str], hook: str, tokens: int,
            fitted: set[str], subjects: set[str]):  # fmt: skip  # pragma: no cover
    """Per corpus token: the probe's states, the text keys' opens and the corrector's KL.

    It needs a loaded model, so no unit test reaches it. The tokens are those that
    ``copy_gate.corpus_states`` reads, past each text's first.

    Args:
        runner: The base model's runner.
        corrector: The fitted corrector, not hooked in.
        texts: Corpus documents.
        hook: The hook point that the probe reads.
        tokens: How many tokens to read.
        fitted: The fitted prompts.
        subjects: The fitted facts' subjects.

    Returns:
        The states, the opens of each text key, and the KL, one row per token.
    """
    from openinterpretability.patches.graph import Graph, hook_point

    seen: list[torch.Tensor] = []
    handle = hook_point(Graph(runner.model), hook,
                        lambda x: seen.append(x.detach().float()) or None)  # fmt: skip
    states, kls, keys, have = [], [], {"exact": [], "template": [], "fact": []}, 0
    try:
        for text in texts:
            enc = runner.encode(text[: mgf.CORPUS_DOCS_TOKENS])
            ids = enc["input_ids"][0].tolist()
            if len(ids) < 3:
                continue
            out = runner.model(**enc)
            state = seen.pop()[0, 1:]
            base = torch.log_softmax(out.logits[0, 1:].float(), -1)
            with corrector:
                fixed = torch.log_softmax(runner.model(**enc).logits[0, 1:].float(), -1)
            seen.pop()
            kls.append((base.exp() * (base - fixed)).sum(-1))
            states.append(state)
            for i in range(1, len(ids)):
                tail = runner.tokenizer.decode(ids[max(0, i + 1 - TAIL_TOKENS) : i + 1])
                tail = tail[-CORPUS_TAIL:]
                for k, v in text_key_opens(tail, fitted, subjects).items():
                    keys[k].append(v)
            have += state.shape[0]
            if have >= tokens:
                break
    finally:
        handle.remove()
    opens = {k: torch.tensor(v[:tokens], dtype=torch.bool) for k, v in keys.items()}
    return torch.cat(states)[:tokens], opens, torch.cat(kls)[:tokens]


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/key-genericity.jsonl"))  # fmt: skip
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--steps", default=200, show_default=True, help="The corrector's most steps.")
def main(out: Path, corpus: Path, steps: int) -> None:  # long-function: one run; pragma: no cover
    """Fit the corrector, put each key in front of it, and write the rows.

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
    from openinterpretability.fix.wordings import item, pair, read_wordings, train_windows, unseen
    from openinterpretability.patches.graph import Graph
    from openinterpretability.scans.evidence import read_corpus

    torch.manual_seed(mgf.SEED)
    runner = _load_runner(MODEL, "cpu", "float32", attn_implementation="eager")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    model, tok = runner.model, runner.tokenizer
    fam = read_family(FAMILY)
    words = read_wordings(FAMILY, WORDINGS)
    windows = train_windows(tok, corpus, "cpu")
    graph = Graph(model)
    layer = len(graph.layers) - 1
    hook = f"blocks.{layer}.hook_resid_post"

    # The probe: arm I's own gate, fitted as experiment 6 fits it.
    pos = last_states(model, tok, [i.prompt for i in fam.train], hook)
    right = last_states(model, tok, [i.prompt for i in fam.retain], hook)
    probe = fit_gate(pos, right, window_states(model, windows, hook, CORPUS_NEGATIVES), hook)

    # One corrector, fitted with the gate held open: experiment 6's fit.
    w_out = graph.weight(f"blocks.{layer}.mlp.W_out")
    hidden = int(w_out.shape[0])
    always = Gate(hook, torch.zeros(hidden), 1.0, 0.0)
    corrector = GatedLayer(graph, layer, int(w_out.shape[1]), hidden, always)
    click.echo(f"fitting the corrector: up to {steps} steps")
    losses = train(runner, corrector, fam, LAMBDA, steps, gentle=Gentle(mgf.MU, windows),
                   lr=LAYER_LR, stop=STOP_SHARE)  # fmt: skip
    click.echo(f"fitted in {len(losses)} steps, last loss {losses[-1]:.4f}")

    # The test sets.
    other = [n for n in words.wrong if n != "original"]
    held_wrong, _ = unseen(words, ["original"])
    new_wrong, _ = unseen(words, other)
    _, right_rows = unseen(words, list(words.wrong))
    sets = {"heldout": held_wrong,
            "train_facts_reworded": [r for n in other for r in words.wrong[n]
                                     if pair(r) in words.train_pairs],
            "new_facts_reworded": new_wrong}  # fmt: skip
    right_original = torch.tensor([r["wording"] == "original" for r in right_rows])
    click.echo(", ".join(f"{k}: {len(v)}" for k, v in sets.items())
               + f", right copies: {len(right_rows)}")  # fmt: skip

    fixed_by = {}
    for k, rows in sets.items():
        base, fixed = mgf._answers(runner, corrector, [item(r) for r in rows])
        fixed_by[k] = ~base & fixed
        click.echo(f"{k}: base right {float(base.float().mean()):.3f}, "
                   f"corrector fixes {float(fixed_by[k].float().mean()):.3f}")  # fmt: skip
    r_base, r_fixed = mgf._answers(runner, corrector, [item(r) for r in right_rows])
    broken = r_base & ~r_fixed

    # The keys' opens.
    fam_rows = {r["prompt"]: r for r in copy_gate.family()}
    train_rows = [fam_rows[i.prompt] for i in fam.train]
    fitted = {r["prompt"] for r in train_rows}
    table = fact_table(train_rows)
    everything = [r for k in SETS for r in sets[k]] + right_rows
    started, measured = time.monotonic(), []
    fit_rows = train_rows + [fam_rows[i.prompt] for i in fam.retain]
    for n, r in enumerate(fit_rows + everything, 1):
        measured.append({**_measure(runner, r), "wrong": r["kind"] == "wrong_copy"})
        if n % 500 == 0:
            total = len(fit_rows) + len(everything)
            eta = (time.monotonic() - started) / n * (total - n)
            click.echo(f"measured {n}/{total} prompts, ETA {eta / 60:.1f} min")
    fit_m, test_m = measured[: len(fit_rows)], measured[len(fit_rows) :]
    mech = mgf.mechanism_gate(fit_m, 4)
    states = last_states(model, tok, [r["prompt"] for r in everything], hook)
    prompts = [r["prompt"] for r in everything]
    opens = {"open": torch.ones(len(everything), dtype=torch.bool),
             "exact": exact_opens(prompts, fitted), "template": template_opens(prompts),
             "fact": fact_opens(everything, table),
             "mechanism": mgf.mechanism_opens(mech, test_m, 4),
             "probe": probe.opens(states).bool()}  # fmt: skip

    texts = read_corpus(corpus)[0]
    c_states, c_keys, c_kl = _corpus(runner, corrector, texts, hook, copy_gate.CORPUS_TOKENS,
                                     fitted, set(table))  # fmt: skip
    cut = copy_gate.CORPUS_FIT
    c_states, c_kl = c_states[cut:], c_kl[cut:]
    c_open = {k: v[cut:] for k, v in c_keys.items()}
    c_open |= {"open": torch.ones(len(c_kl), dtype=torch.bool), "mechanism": None,
               "probe": probe.opens(c_states).bool()}  # fmt: skip
    click.echo(f"read {len(c_kl)} corpus test tokens")

    rows, hits, start, bounds = [], {}, 0, {}
    for k in SETS:
        bounds[k] = (start, start + len(sets[k]))
        start += len(sets[k])
    for name, o in opens.items():
        wrong = {k: (o[a:b], fixed_by[k]) for k, (a, b) in bounds.items()}
        hits[name] = {k: (w & f).tolist() for k, (w, f) in wrong.items()}
        right_m = pooled_right(o[start:], broken, right_original)
        rows.append(key_row(name, wrong, right_m, c_open[name], c_kl))
    diffs = []
    for a, b in PAIRS:
        for k in SETS:
            d, lo, hi = mgf.paired_difference(hits[a][k], hits[b][k])
            diffs.append({"table": "difference", "a": a, "b": b, "set": k,
                          "difference": round(d, 4), "low": round(lo, 4),
                          "high": round(hi, 4)})  # fmt: skip
    meta = {"table": "metadata", "issue": 5240, "experiment": 5, "model": MODEL,
            "family": str(FAMILY), "wordings": str(WORDINGS), "other_wordings": len(other),
            "train": len(fam.train), "fact_subjects": len(table),
            **{f"{k}_n": len(v) for k, v in sets.items()}, "right_n": len(right_rows),
            "right_original_n": int(right_original.sum()),
            "corpus_test_tokens": len(c_kl), "steps": len(losses), "lambda": LAMBDA, "mu": mgf.MU,
            "right_broken_by_corrector": round(float(broken.float().mean()), 4),
            "bootstrap": mgf.BOOTSTRAP, "seed": mgf.SEED,
            "mechanism_weights": [round(float(v), 4) for v in mech[1]]}  # fmt: skip
    all_rows = [meta, *rows, *diffs]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in all_rows[1:]:
        click.echo(json.dumps(r))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
