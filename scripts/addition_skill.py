"""A compiled skill beside Pythia-70m: single-digit addition (#13748, #5220 phase 5 (b)).

Pythia-70m gets almost no single-digit sum right: "Two plus two equals" gives " the". So
the right answer has no route in the model (the "absent" kind of #5220 section 5), and a fix
must add capacity. This script adds a ``compiled`` patch operation in three parts:

- **The read adapter.** One linear probe for each operand. Each probe reads the residual
  states of :data:`INPUTS` at a position and gives a softmax over the values 0 to 9.
- **The core.** The table of ``a + b``, written by hand. It is right for all 100 operand
  pairs by construction.
- **The write adapter.** One vector for each sum 0 to 18. It is the sum of the unembedding
  rows of the digit token and the word token, at unit norm, times a scale.

A ``linear_probe`` gate opens the op only at the answer slot of an addition prompt.

The probes, the gate and the write scale are fitted on :data:`TRAIN` (16 phrasings × 100
pairs). The gate's negatives are :data:`HARD_TRAIN` and corpus text. They are measured on
:data:`HELDOUT` (8 phrasings that the fit never saw) and :data:`HARD_HELDOUT`, which holds
#5220's "two plus two people". Each part is measured on its own:

- ``core``: the table on all 100 pairs, with one-hot operands.
- ``write``: the write adapter with an oracle read (the right sum's vector, at the last
  position).
- ``read``: each probe's accuracy, and both right.
- ``gate``: its open rate at the answer slot, at every position of the hard negatives, and
  on held-out corpus tokens.
- ``whole``: the patch, the patch with its gate forced open, the base model and two nulls.
  The nulls are a shuffled core table, and random write vectors of the same norm.
- ``kl``: the token KL(base ‖ patched) on held-out corpus windows.
- ``units``: the read adapter after the VERIFIED number units are ablated, against as many
  random units from the same layers.

A prompt is right when its top token is the sum in the prompt's own form (digits or words).

    uv run python scripts/addition_skill.py units --out docs/analyses/addition-number-units.json
    uv run python scripts/addition_skill.py run --units docs/analyses/addition-number-units.json \\
        --out docs/analyses/addition-skill.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import click
from addition_skill_parts import (
    CORPUS_TOKENS,
    GATE_LAYERS,
    GATE_OPEN_RATE,
    HARD_HELDOUT,
    HARD_TRAIN,
    HELDOUT,
    INPUTS,
    MODEL,
    NULL_SEEDS,
    NUMBER_SPAN,
    NUMBER_WORDS,
    OPERANDS,
    SCALES,
    SEED,
    SPLITS,
    TARGET,
    TRAIN,
    WORDS,
    addition_table,
    answer_ids,
    batches,
    compiled_op,
    fit_probe,
    gate_op,
    gate_scores,
    interval,
    key,
    number_units,
    paper_rows,
    prompts,
    refs,
    right,
    threshold,
)

# The rest needs the model. Its parts are measured by the run, not unit-tested.


def _states(model, tokenizer, texts: list[str], points: tuple,
            last: bool = True):  # pragma: no cover  # fmt: skip
    """The states at ``points``, at each text's last position or at all of them.

    Args:
        model: The model.
        tokenizer: Its tokenizer.
        texts: The texts.
        points: The hook points.
        last: Keep only the last position of each text.

    Returns:
        One ``[n, d]`` tensor for each point: one row for each text, or for each position.
    """
    import torch

    from openinterpretability.patches.graph import Graph, hook_point

    # The hooks see one batch at a time; ``batch`` holds the batch's places in ``texts``.
    seen: dict[str, list] = {p: [None] * len(texts) for p in points}
    batch: list[int] = []

    def keep(x, p):
        """Keep each text's states at ``p``, at its place in ``texts``.

        Args:
            x: The batch's states, ``[n, len, d]``.
            p: The hook point.
        """
        for row, i in enumerate(batch):
            seen[p][i] = x[row, -1:] if last else x[row]

    graph = Graph(model)
    handles = [hook_point(graph, p, lambda x, p=p: keep(x.detach().float(), p)) for p in points]
    try:
        with torch.no_grad():
            for indices, ids in batches(tokenizer, texts):
                batch[:] = indices
                model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    return [torch.cat(seen[p]) for p in points]


def _tops(model, tokenizer, rows: list[dict], ops=(),
          vectors=None) -> list[int]:  # pragma: no cover  # fmt: skip
    """The top token of each prompt, with ``ops`` applied, or with an oracle vector added.

    Args:
        model: The model.
        tokenizer: Its tokenizer.
        rows: The prompts' rows.
        ops: ``(ref, op)`` pairs to apply.
        vectors: One vector for each row, added at :data:`TARGET` at the last position.

    Returns:
        One token id for each row.
    """
    import torch

    from openinterpretability.patches.apply import applied
    from openinterpretability.patches.graph import Graph, hook_point

    # The oracle hook sees one batch at a time; ``batch`` holds the batch's places in ``rows``.
    out = [0] * len(rows)
    graph = Graph(model)
    batch: list[int] = []

    def add(x):
        """Add each row's oracle vector at its last position.

        Args:
            x: The batch's states at TARGET.
        """
        x = x.clone()
        x[:, -1] += torch.stack([vectors[i] for i in batch]).to(x.dtype)
        return x

    handle = hook_point(graph, TARGET, add) if vectors is not None else None
    try:
        with torch.no_grad(), applied(model, list(ops)):
            for indices, ids in batches(tokenizer, [r["prompt"] for r in rows]):
                batch[:] = indices
                tops = model(input_ids=ids).logits[:, -1].argmax(-1)
                for i, top in zip(indices, tops, strict=True):
                    out[i] = int(top)
    finally:
        if handle is not None:
            handle.remove()
    return out


@click.group()
def cli() -> None:
    """Fit and measure the compiled addition skill."""


@cli.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--wiki-dir", default=Path("wiki"), type=click.Path(path_type=Path))
def units(out: Path, wiki_dir: Path) -> None:  # pragma: no cover
    """Write the VERIFIED number units of Pythia-70m (:func:`number_units`) to ``out``.

    Args:
        out: The JSON file.
        wiki_dir: The registry.
    """
    from openinterpretability.coverage_simulation import verified_explanations

    found = verified_explanations(MODEL, wiki_dir)
    rows = number_units(found)
    meta = {"issue": 13748, "model": MODEL, "verified_poles": len(found),
            "pattern": NUMBER_WORDS.pattern, "span": NUMBER_SPAN, "units": rows}  # fmt: skip
    head = json.dumps({k: v for k, v in meta.items() if k != "units"}, indent=1)[:-2]
    body = ",\n".join(f"  {json.dumps(u)}" for u in rows)
    out.write_text(f'{head},\n "units": [\n{body}\n ]\n}}\n', encoding="utf-8")
    click.echo(f"{len(rows)} number poles of {len(found)} VERIFIED")


@cli.command()
@click.option("--units", "units_file", type=click.Path(exists=True, path_type=Path),
              required=True)  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", default=Path("corpus.jsonl"), type=click.Path(path_type=Path))
def run(units_file: Path, out: Path, corpus: Path) -> None:  # long-function: one ordered pass
    """Fit the skill on the train split and measure each part on both splits.

    Args:
        units_file: The output of ``units``.
        out: The JSONL results file.
        corpus: The corpus of the gate's negatives and of the token KL.
    """
    import torch

    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.gated import window_states
    from openinterpretability.fix.measures import text_change
    from openinterpretability.interference.keep import sample_windows
    from openinterpretability.patches.readers import compiled_term
    from openinterpretability.patches.schema import Op

    runner = _load_runner(MODEL, "cpu", "float32")
    model, tok = runner.model, runner.tokenizer
    answers = answer_ids(tok)
    rows = {s: prompts(SPLITS[s][0]) for s in SPLITS}
    hard = {s: prompts(SPLITS[s][1]) for s in SPLITS}
    out_rows: list[dict] = []
    out.write_text("", encoding="utf-8")  # each row lands as it comes; the end rewrites it

    def emit(table: str, **fields) -> None:
        """Keep one result row, append it to ``out`` and echo it.

        Args:
            table: The row's table.
            **fields: The row's fields.
        """
        out_rows.append({"table": table, **fields})
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out_rows[-1], ensure_ascii=False) + "\n")
        click.echo(json.dumps({"table": table, **fields})[:220])

    # The read adapter.
    states = {s: torch.cat(_states(model, tok, [r["prompt"] for r in rows[s]], INPUTS), -1)
              for s in SPLITS}  # fmt: skip
    labels = {s: {k: torch.tensor([r[k] for r in rows[s]]) for k in ("a", "b")} for s in SPLITS}
    read = [fit_probe(states["train"], labels["train"][k], OPERANDS) for k in ("a", "b")]

    def read_rows(s: str, x, arm: str) -> None:
        """Emit the read adapter's accuracy on one split.

        Args:
            s: The split.
            x: The concatenated states of the split's prompts.
            arm: ``probe``, or the name of an ablation arm.
        """
        hits = [
            (x @ p["W"].t() + p["b"]).argmax(-1) == labels[s][k]
            for p, k in zip(read, ("a", "b"), strict=True)
        ]
        for k, h in (("a", hits[0]), ("b", hits[1]), ("both", hits[0] & hits[1])):
            emit("read", split=s, arm=arm, operand=k, **interval(int(h.sum()), len(h)))
        if arm == "probe":
            for form, phrasing in SPLITS[s][0]:
                idx = torch.tensor([key(r) == (form, phrasing) for r in rows[s]])
                both = hits[0] & hits[1]
                emit("read_phrasing", split=s, form=form, phrasing=phrasing,
                     **interval(int(both[idx].sum()), int(idx.sum())))  # fmt: skip

    for s in SPLITS:
        read_rows(s, states[s], "probe")

    # The core, with one-hot operands.
    eye = torch.eye(OPERANDS) * 50.0
    onehot = [
        {"W": torch.cat([eye, torch.zeros(OPERANDS, OPERANDS)], 1), "b": torch.zeros(10)},
        {"W": torch.cat([torch.zeros(OPERANDS, OPERANDS), eye], 1), "b": torch.zeros(10)},
    ]
    pairs = torch.tensor([[a, b] for a in range(OPERANDS) for b in range(OPERANDS)])
    x = torch.cat([torch.eye(OPERANDS)[pairs[:, 0]], torch.eye(OPERANDS)[pairs[:, 1]]], 1)
    got = compiled_term([x], onehot, addition_table(), torch.eye(len(WORDS))).argmax(-1)
    emit("core", **interval(int((got == pairs.sum(1)).sum()), len(pairs)))

    # The write adapter, with an oracle read; its scale is fitted on the train split.
    unembed = model.get_output_embeddings().weight.detach().float()
    raw = torch.stack([unembed[answers["digits"][s]] + unembed[answers["words"][s]]
                       for s in range(len(WORDS))])  # fmt: skip
    unit_rows = raw / raw.norm(dim=-1, keepdim=True)
    oracle = {}
    for scale in SCALES:
        vecs = [unit_rows[r["sum"]] * scale for r in rows["train"]]
        oracle[scale] = sum(right(rows["train"], _tops(model, tok, rows["train"], vectors=vecs),
                                  answers))  # fmt: skip
        click.echo(f"write scale {scale}: {oracle[scale]} / {len(rows['train'])}")
    scale = min(s for s in SCALES if oracle[s] == max(oracle.values()))
    write = unit_rows * scale
    for s in SPLITS:
        vecs = [write[r["sum"]] for r in rows[s]]
        hits = right(rows[s], _tops(model, tok, rows[s], vectors=vecs), answers)
        emit("write", split=s, scale=scale, **interval(sum(hits), len(hits)))

    # The gate. Its positives are the answer slots of TRAIN. Its negatives are the other
    # positions of TRAIN, every position of HARD_TRAIN and the first half of the corpus.
    windows = torch.cat(sample_windows(tok, CORPUS_TOKENS, corpus))
    fit_windows, test_windows = windows[: len(windows) // 2], windows[len(windows) // 2 :]
    best = None
    for layer in GATE_LAYERS:
        point = (f"blocks.{layer}.hook_resid_post",)
        (all_pos,) = _states(model, tok, [r["prompt"] for r in rows["train"]], point, last=False)
        lengths = [len(tok.encode(r["prompt"])) for r in rows["train"]]
        is_last = torch.zeros(len(all_pos), dtype=torch.long)
        is_last[torch.tensor(lengths).cumsum(0) - 1] = 1
        (hard_pos,) = _states(model, tok, [r["prompt"] for r in hard["train"]], point, last=False)
        corpus_pos = window_states(model, fit_windows, point[0], fit_windows.numel())
        x = torch.cat([all_pos, hard_pos, corpus_pos])
        y = torch.cat([is_last, torch.zeros(len(hard_pos) + len(corpus_pos), dtype=torch.long)])
        probe = fit_probe(x, y, 2)
        w, b = probe["W"][1] - probe["W"][0], float(probe["b"][1] - probe["b"][0])
        cut = threshold(corpus_pos @ w + b, GATE_OPEN_RATE)
        recall = float(((all_pos[is_last == 1] @ w + b) > cut).float().mean())
        click.echo(f"gate layer {layer}: train recall {recall:.3f}")
        if best is None or recall > best[0]:
            best = (recall, gate_op(layer, w, b, cut))
    gate = best[1]
    gate_point = (gate.params["function"]["input"],)
    cut = gate.params["threshold"]
    for s in SPLITS:
        (pos,) = _states(model, tok, [r["prompt"] for r in rows[s]], gate_point)
        opened = gate_scores(gate, pos) > cut
        emit("gate", split=s, where="answer slot", **interval(int(opened.sum()), len(opened)))
        (hpos,) = _states(model, tok, [r["prompt"] for r in hard[s]], gate_point, last=False)
        opened = gate_scores(gate, hpos) > cut
        emit("gate", split=s, where="hard negatives, every position",
             **interval(int(opened.sum()), len(opened)))  # fmt: skip
        (hlast,) = _states(model, tok, [r["prompt"] for r in hard[s]], gate_point)
        opened = gate_scores(gate, hlast) > cut
        emit("gate", split=s, where="hard negatives, last position",
             **interval(int(opened.sum()), len(opened)))  # fmt: skip
        (inner,) = _states(model, tok, [r["prompt"] for r in rows[s]], gate_point, last=False)
        lengths = torch.tensor([len(tok.encode(r["prompt"])) for r in rows[s]])
        not_last = torch.ones(len(inner), dtype=torch.bool)
        not_last[lengths.cumsum(0) - 1] = False
        opened = gate_scores(gate, inner[not_last]) > cut
        emit("gate", split=s, where="addition prompts, other positions",
             **interval(int(opened.sum()), len(opened)))  # fmt: skip
    corpus_test = window_states(model, test_windows, gate_point[0], test_windows.numel())
    opened = gate_scores(gate, corpus_test) > cut
    emit("gate", split="heldout", where="corpus tokens", layer=gate_point[0],
         **interval(int(opened.sum()), len(opened)))  # fmt: skip

    # The whole patch, its ungated form, the base model and the nulls.
    patch = refs(gate, compiled_op(read, write, gate="gate"))
    ungated = refs(compiled_op(read, write))
    arms = [("base", []), ("patch", patch), ("ungated", ungated)]
    for seed in range(NULL_SEEDS):
        g = torch.Generator().manual_seed(seed)
        shuffled = addition_table().flatten()[torch.randperm(OPERANDS**2, generator=g)]
        arms.append(
            (
                f"null-table-{seed}",
                refs(gate, compiled_op(read, write, "gate", shuffled.view(10, 10))),
            )
        )
        noise = torch.randn(write.shape, generator=g)
        noise = noise / noise.norm(dim=-1, keepdim=True) * scale
        arms.append((f"null-write-{seed}", refs(gate, compiled_op(read, noise, "gate"))))
    hard_base = {s: _tops(model, tok, hard[s]) for s in SPLITS}
    for name, ops in arms:
        for s in SPLITS:
            tops = _tops(model, tok, rows[s], ops)
            hits = right(rows[s], tops, answers)
            emit("whole", split=s, arm=name, **interval(sum(hits), len(hits)))
            if name == "patch":
                for form, phrasing in SPLITS[s][0]:
                    k = [h for h, r in zip(hits, rows[s], strict=True)
                         if key(r) == (form, phrasing)]  # fmt: skip
                    emit("whole_phrasing", split=s, form=form, phrasing=phrasing,
                         **interval(sum(k), len(k)))  # fmt: skip
            if name in ("patch", "ungated"):
                changed = [
                    a != b
                    for a, b in zip(_tops(model, tok, hard[s], ops), hard_base[s], strict=True)
                ]
                emit("hard_changed", split=s, arm=name, **interval(sum(changed), len(changed)))
        click.echo(f"{name} done")

    # Interference: the token KL on the held-out corpus windows.
    for name, ops in (("patch", patch), ("ungated", ungated)):
        emit("kl", arm=name, windows=len(test_windows), kl=text_change(model, test_windows, ops))

    # The VERIFIED number units: ablate them, and as many random units, and read again.
    found = json.loads(units_file.read_text(encoding="utf-8"))
    neurons = sorted({(layer, idx) for layer, idx, _ in found["units"]})
    width = model.config.intermediate_size

    def ablate(chosen) -> list:
        """The prune ops that ablate ``chosen``.

        Args:
            chosen: ``(layer, index)`` neurons.
        """
        return refs(*[Op(op_id=f"p{i}", type="prune", targets=[f"blocks.{layer}.mlp.hook_out"],
                         params={"unit": "neuron", "index": idx})
                      for i, (layer, idx) in enumerate(chosen)])  # fmt: skip

    arms = [("number units", neurons)]
    for seed in range(NULL_SEEDS):
        g = torch.Generator().manual_seed(seed)
        arms.append((f"random-{seed}", [(layer, int(torch.randint(width, (1,), generator=g)))
                                        for layer, _ in neurons]))  # fmt: skip
    from openinterpretability.patches.apply import applied

    for name, chosen in arms:
        with applied(model, ablate(chosen)):
            for s in SPLITS:
                x = torch.cat(_states(model, tok, [r["prompt"] for r in rows[s]], INPUTS), -1)
                read_rows(s, x, name)
    emit(
        "units",
        neurons=[list(n) for n in neurons],
        poles=len(found["units"]),
        verified_poles=found["verified_poles"],
    )

    meta = {"table": "metadata", "issue": 13748, "model": MODEL, "seed": SEED,
            "inputs": list(INPUTS), "target": TARGET, "write_scale": scale,
            "gate_input": gate_point[0], "gate_threshold": cut,
            "gate_open_rate": GATE_OPEN_RATE, "corpus_tokens": CORPUS_TOKENS,
            "train": [list(p) for p in TRAIN], "heldout": [list(p) for p in HELDOUT],
            "hard_train": [list(p) for p in HARD_TRAIN],
            "hard_heldout": [list(p) for p in HARD_HELDOUT]}  # fmt: skip
    with out.open("w", encoding="utf-8") as f:
        for row in [meta, *out_rows]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@cli.command()
@click.option("--measures", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option(
    "--results",
    default=Path("papers/explanation-guided-fixes/results.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def results(measures: Path, results: Path) -> None:  # pragma: no cover
    """Replace the paper's ``addition`` rows with those of the measures file.

    Args:
        measures: The output of ``run``.
        results: The paper's results file.
    """
    rows = [json.loads(x) for x in measures.read_text(encoding="utf-8").splitlines()]
    kept = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in kept if r.get("table") != "addition"]
    with results.open("w", encoding="utf-8") as f:
        for row in kept + paper_rows(rows):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    click.echo(f"addition rows → {results}")


if __name__ == "__main__":
    cli()
