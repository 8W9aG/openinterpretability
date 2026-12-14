"""A subject–verb agreement circuit of MLP neurons, traced on one model (issue #3225).

This replicates the method of Arora et al. (arXiv 2601.22594,
``docs/literature/neuron-basis-circuits.md``) on a registry model:

1. **Task.** Four templates end where the verb comes next. A clean prompt and its
   corrupted pair differ only in the number of the noun that the verb agrees with. The
   metric is logit(" is") − logit(" are"), signed by that noun's number.
2. **Attribution.** Integrated gradients, from each neuron's corrupted activation to its
   clean one, one layer at a time, with the corrupted prompt as input. It is summed over
   positions and averaged over the training pairs.
3. **Scores.** On held-out pairs, the top N neurons by attribution are the circuit.
   *Faithfulness*: the share of the metric left when every other neuron is mean-ablated.
   *Completeness*: the share left when the circuit is mean-ablated. Both are relative to
   ablating every neuron. A random set of N neurons is the reference.
4. **Registry.** How many of the circuit's neurons the registry has studied, how many
   are VERIFIED, and what their explanations say.

It reads the site's parquet (``open-interpretability build``) for step 4 and writes nothing in
``wiki/``::

    uv run python scripts/sva_circuit.py --site-dir build/site \\
        --out docs/analyses/sva-circuit.jsonl

With ``--refresh``, it does only step 4. It reads the curve rows and the neuron ranking
from ``--out``, recomputes the registry columns from the parquet and rewrites ``--out``.
It does not load the model. Use it after new audits of the circuit's neurons (#3656).

With ``--explained``, it scores the explained set (#6029) at each cut of :data:`AUDITED`
(#8826): the top-N neurons that have a VERIFIED pole in the neuron rows of ``--out``. It
scores the set together, with the same held-out pairs as the curve. It compares the set
with three others. The first is the top neurons by attribution, as many as the set has.
The second is the top-N neurons that are not VERIFIED. The third is random sets matched
by layer. Each row names its cut in ``audited``. It replaces the ``explained``
rows of ``--out`` and keeps the other rows. Run ``--refresh`` first, so that the neuron rows
have the latest verdicts.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import click
import torch

from openinterpretability.agreement import TEMPLATES, pairs

SIZES = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
# The cuts of the circuit's top neurons that were audited as targeted draws: ranks 1–20
# (#3656) and 21–100 (#6011). ``--explained`` scores the explained set at each cut (#8826).
AUDITED = (20, 50, 100)
# The number of random sets, matched by layer, that the explained set is compared with.
MATCHED_SEEDS = 10
# Words that would mark an explanation as being about grammatical number or agreement.
NUMBER_WORDS = re.compile(
    r"\b(plural|singular|grammatical number|agreement|subject.verb|is/are)\b"
    r"|[\"'](is|are)[\"']",
    re.IGNORECASE,
)


class Task:
    """One template's pairs as token tensors, with the metric.

    Args:
        runner: The model runner, whose tokenizer encodes the prompts.
        rows: Prompt dicts with ``clean``, ``corrupted`` and ``sign`` keys.
    """

    def __init__(self, runner, rows: list[dict]):
        tok = runner.tokenizer
        self.clean = torch.tensor([tok.encode(r["clean"]) for r in rows])
        self.corrupted = torch.tensor([tok.encode(r["corrupted"]) for r in rows])
        self.sign = torch.tensor([r["sign"] for r in rows])
        self.is_, self.are = tok.encode(" is")[0], tok.encode(" are")[0]
        if self.clean.shape != self.corrupted.shape:
            raise ValueError("a clean prompt and its pair have different token counts")

    def metric(self, logits: torch.Tensor, part: slice = slice(None)) -> torch.Tensor:
        """Per prompt of ``part``: the signed logit difference at the last position.

        Args:
            logits: Model output logits for a batch of prompts.
            part: Slice selecting which rows' signs to apply.
        """
        last = logits[:, -1].float()
        return (last[:, self.is_] - last[:, self.are]) * self.sign[part].to(last.device)


def activations(runner, ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """Every layer's MLP activations on ``ids``: ``{layer: [batch, seq, d_mlp]}``.

    Args:
        runner: The model runner.
        ids: Token id tensor of shape ``[batch, seq]``.
    """
    _, cache = runner.run_with_cache({"input_ids": ids}, list(range(runner.n_layers)))
    return cache


def integrated_gradients(runner, task: Task, steps: int, batch: int) -> dict[int, torch.Tensor]:
    """``{layer: [d_mlp]}``: each neuron's attribution, summed over positions and prompts.

    Args:
        runner: The model runner.
        task: Template pairs and metric to attribute.
        steps: Number of interpolation steps from corrupted to clean.
        batch: Number of prompt pairs per batch.
    """
    total = {layer: torch.zeros(runner.mlp_width(layer)) for layer in range(runner.n_layers)}
    for start in range(0, task.clean.shape[0], batch):
        part = slice(start, start + batch)
        clean = activations(runner, task.clean[part])
        corrupted_ids = runner.encode({"input_ids": task.corrupted[part]})
        corrupted = activations(runner, task.corrupted[part])
        for layer in range(runner.n_layers):
            delta = clean[layer] - corrupted[layer]
            grads = torch.zeros_like(delta)
            for k in range(steps):
                alpha = (k + 0.5) / steps
                held: list[torch.Tensor] = []

                # A replace hook: it takes the activation it replaces, and ignores it.
                def patch(act, base=corrupted[layer], delta=delta, alpha=alpha, held=held):  # noqa: ARG001
                    """Substitute interpolated activations and keep the tensor for grad.

                    Args:
                        act: Layer activations passed by the hook, ignored.
                        base: Corrupted activations at this layer.
                        delta: Clean minus corrupted activations at this layer.
                        alpha: Interpolation weight between corrupted and clean.
                        held: List where the differentiable tensor is appended.
                    """
                    x = (base + alpha * delta).detach().requires_grad_(True)
                    held.append(x)
                    return x

                with torch.enable_grad(), runner.hooks({layer: patch}):
                    value = task.metric(runner.forward(corrupted_ids), part).sum()
                    (grad,) = torch.autograd.grad(value, held[0])
                grads += grad / steps
            total[layer] += (delta * grads).sum(dim=(0, 1)).float().cpu()
    return total


def ablated_metric(runner, task: Task, means: dict, keep: dict | None, drop: dict | None):
    """The mean metric on the clean prompts, with neurons replaced by their means.

    With ``keep``, every neuron not in it is replaced. With ``drop``, only the neurons in
    it are. ``keep={}`` replaces every neuron. Both ``None`` replaces none.

    Args:
        runner: The model runner.
        task: Template pairs and metric to evaluate.
        means: Mean activations per layer used to replace ablated neurons.
        keep: Map of layer to neuron indices to keep unablated, or None.
        drop: Map of layer to neuron indices to ablate, or None.
    """
    hooks = {}
    for layer in range(runner.n_layers):
        width = runner.mlp_width(layer)
        mask = torch.zeros(width, dtype=torch.bool)  # True: replace with the mean
        if keep is not None:
            mask[:] = True
            mask[keep.get(layer, [])] = False
        if drop is not None:
            mask[drop.get(layer, [])] = True
        if not mask.any():
            continue
        m = mask.to(runner.device)

        def replace(act, layer=layer, m=m):
            """Replace masked neurons in ``act`` with their layer mean.

            Args:
                act: Layer activations tensor.
                layer: Layer index whose mean activations apply.
                m: Boolean mask of neurons to replace.
            """
            return torch.where(m, means[layer].to(act.dtype), act)

        hooks[layer] = replace
    with torch.no_grad(), runner.hooks(hooks):
        logits = runner.forward(runner.encode({"input_ids": task.clean}))
    return float(task.metric(logits).mean())


def by_layer(neurons: list[tuple[int, int]]) -> dict[int, list[int]]:
    """``neurons`` as ``{layer: [neuron, ...]}``.

    Args:
        neurons: List of ``(layer, neuron)`` pairs.
    """
    out: dict[int, list[int]] = {}
    for layer, idx in neurons:
        out.setdefault(layer, []).append(idx)
    return out


def mean_activations(runner, tasks: list[Task]) -> list[dict[int, torch.Tensor]]:
    """Per task, ``{layer: [seq, d_mlp]}``: the mean over its clean and corrupted prompts.

    Args:
        runner: The model runner.
        tasks: Template tasks whose prompts supply activations.
    """
    out = []
    for task in tasks:
        both = torch.cat([task.clean, task.corrupted])
        cache = activations(runner, both)
        out.append({layer: acts.mean(0) for layer, acts in cache.items()})
    return out


def scores(runner, tasks, means, neurons: list[tuple[int, int]]) -> dict:
    """Faithfulness and completeness of ``neurons``, averaged over the templates.

    Args:
        runner: The model runner.
        tasks: Held-out template tasks to evaluate.
        means: Per-task mean activations for ablation.
        neurons: List of ``(layer, neuron)`` pairs in the circuit.
    """
    faithful, complete = [], []
    for task, mean in zip(tasks, means, strict=True):
        full = ablated_metric(runner, task, mean, None, None)
        empty = ablated_metric(runner, task, mean, {}, None)
        only = ablated_metric(runner, task, mean, by_layer(neurons), None)
        without = ablated_metric(runner, task, mean, None, by_layer(neurons))
        span = full - empty
        faithful.append((only - empty) / span)
        complete.append((without - empty) / span)
    return {
        "faithfulness": sum(faithful) / len(faithful),
        "completeness": sum(complete) / len(complete),
        "per_template_faithfulness": [round(f, 4) for f in faithful],
    }


def registry_rows(site_dir: Path, model: str) -> dict[tuple[int, int], list[dict]]:
    """The model's neuron-pole experiments, by (layer, neuron).

    Args:
        site_dir: Built site directory containing ``data/registry.parquet``.
        model: Model name to filter experiments by.
    """
    import duckdb

    con = duckdb.connect()
    data = site_dir / "data" / "registry.parquet"
    con.execute(f"CREATE VIEW r AS SELECT * FROM read_parquet('{data}')")  # noqa: S608
    rows = con.execute(
        """SELECT slug, layer, neuron_idx, pole, status, unit_status, explanation
           FROM r WHERE kind = 'mlp_neuron_pole' AND model_name = ? AND sister_of IS NULL""",
        [model],
    ).fetchall()
    out: dict[tuple[int, int], list[dict]] = {}
    for slug, layer, idx, pole, status, unit_status, explanation in rows:
        out.setdefault((layer, idx), []).append(
            {
                "slug": slug,
                "pole": pole,
                "status": status,
                "unit_status": unit_status,
                "explanation": explanation,
            }  # fmt: skip
        )
    return out


@click.command()
@click.option("--model", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--site-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--train", default=300, show_default=True, help="Training pairs per template.")
@click.option("--held-out", default=40, show_default=True, help="Held-out pairs per template.")
@click.option("--steps", default=10, show_default=True, help="Integrated-gradient steps.")
@click.option("--seed", default=0, show_default=True)
@click.option("--refresh", is_flag=True, help="Recompute only the registry columns of --out.")
@click.option("--explained", is_flag=True, help="Score only the VERIFIED top neurons together.")
def main(model, device, site_dir, out, train, held_out, steps, seed, refresh, explained):
    """Trace the circuit, score it against random neurons and compare it with the registry.

    Args:
        model: Hugging Face model name.
        device: Compute device string.
        site_dir: Built site directory containing registry parquet data.
        out: Output JSONL file path.
        train: Number of training pairs per template.
        held_out: Number of held-out pairs per template.
        steps: Number of integrated-gradient steps.
        seed: Random seed for prompt draws.
        refresh: If true, update only registry columns in ``out``.
        explained: If true, score only VERIFIED top neurons together.
    """
    if refresh:
        rows = [json.loads(line) for line in out.read_text().splitlines() if line]
        curve = [r for r in rows if r["table"] == "curve"]
        kept = [r for r in rows if r["table"] == "explained"]
        ranked = [(r["attribution"], r["layer"], r["neuron_idx"])
                  for r in sorted((r for r in rows if r["table"] == "neuron"),
                                  key=lambda r: r["rank"])]  # fmt: skip
        neurons = neuron_rows(registry_rows(site_dir, model), ranked)
        out.write_text("".join(json.dumps(r) + "\n" for r in [*curve, *neurons, *kept]))
        click.echo(f"refreshed {len(neurons)} neurons → {out}")
        return
    from openinterpretability.cli import _load_runner

    runner = _load_runner(model, device, "float32", None)
    train_tasks, test_tasks = build_tasks(runner, train, held_out, seed)
    click.echo(f"{model}: {len(TEMPLATES)} templates, {train}+{held_out} pairs each")
    if explained:
        rows = [json.loads(line) for line in out.read_text().splitlines() if line]
        others = [r for r in rows if r["table"] != "explained"]
        new = explained_rows(runner, train_tasks, test_tasks,
                             [r for r in rows if r["table"] == "neuron"])  # fmt: skip
        out.write_text("".join(json.dumps(r) + "\n" for r in [*others, *new]))
        click.echo(f"wrote {len(new)} explained rows → {out}")
        return
    ranked = rank_neurons(runner, train_tasks, steps, train)
    curve = curve_rows(runner, train_tasks, test_tasks, ranked)
    neurons = neuron_rows(registry_rows(site_dir, model), ranked[: SIZES[5]])
    out.write_text("".join(json.dumps(r) + "\n" for r in [*curve, *neurons]))
    click.echo(f"wrote {len(curve)} curve rows and {len(neurons)} neurons → {out}")


def build_tasks(runner, train: int, held_out: int, seed: int):
    """Per template, the training task and the held-out task, from one seeded draw.

    Args:
        runner: The model runner, whose tokenizer encodes the prompts.
        train: The number of training pairs per template.
        held_out: The number of held-out pairs per template.
        seed: The seed of the draw of pairs.
    """
    rng = random.Random(seed)
    train_tasks, test_tasks = [], []
    for template in TEMPLATES:
        rows = pairs(template, train + held_out, rng)
        train_tasks.append(Task(runner, rows[:train]))
        test_tasks.append(Task(runner, rows[train:]))
    return train_tasks, test_tasks


def explained_sets(neurons: list[dict], cut: int) -> dict[str, list[tuple[int, int]]]:
    """The sets to score from the neuron rows, as (layer, neuron) lists.

    ``explained`` is the top-``cut`` neurons with a VERIFIED pole.
    ``top`` is the same number of neurons with the largest attribution.
    ``unexplained`` is the top-``cut`` neurons with no VERIFIED pole.

    Args:
        neurons: The ``neuron`` rows of ``--out``, in any order.
        cut: The number of top neurons to take, one of :data:`AUDITED`.
    """
    ranked = sorted(neurons, key=lambda r: r["rank"])
    audited = ranked[:cut]
    explained = [(r["layer"], r["neuron_idx"]) for r in audited if r["verified_poles"]]
    return {
        "explained": explained,
        "top": [(r["layer"], r["neuron_idx"]) for r in ranked[: len(explained)]],
        "unexplained": [(r["layer"], r["neuron_idx"]) for r in audited if not r["verified_poles"]],
    }


def matched_random(
    chosen: list[tuple[int, int]], width: dict[int, int], seed: int
) -> list[tuple[int, int]]:
    """A random set with as many neurons in each layer as ``chosen``, and none of them.

    Args:
        chosen: The (layer, neuron) set to match.
        width: The number of neurons in each layer.
        seed: The seed of the draw.
    """
    rng = random.Random(seed)
    out = []
    for layer, idxs in sorted(by_layer(chosen).items()):
        pool = sorted(set(range(width[layer])) - set(idxs))
        out += [(layer, i) for i in rng.sample(pool, len(idxs))]
    return out


def explained_rows(runner, train_tasks, test_tasks, neurons: list[dict]) -> list[dict]:
    """Per cut of :data:`AUDITED`, the rows of :func:`cut_rows`, in the order of the cuts.

    Args:
        runner: The model runner.
        train_tasks: Per template, the training task, for the mean activations.
        test_tasks: Per template, the held-out task, for the scores.
        neurons: The ``neuron`` rows of ``--out``.
    """
    means = mean_activations(runner, train_tasks)
    return [row for cut in AUDITED for row in cut_rows(runner, test_tasks, means, neurons, cut)]


def cut_rows(runner, test_tasks, means, neurons: list[dict], cut: int) -> list[dict]:
    """The scores of each set of :func:`explained_sets` at ``cut``, and of matched random sets.

    Args:
        runner: The model runner.
        test_tasks: Per template, the held-out task, for the scores.
        means: Per template, the mean activations for the ablation.
        neurons: The ``neuron`` rows of ``--out``.
        cut: The number of top neurons that the sets come from.
    """
    sets = explained_sets(neurons, cut)
    rows = []
    for name, chosen in sets.items():
        row = {"table": "explained", "audited": cut, "basis": name, "size": len(chosen),
               "neurons": [list(n) for n in chosen]}  # fmt: skip
        rows.append(row | scores(runner, test_tasks, means, chosen))
        click.echo(f"top {cut}, {name} ({len(chosen)}): "
                   f"faithfulness {rows[-1]['faithfulness']:.3f}, "
                   f"completeness {rows[-1]['completeness']:.3f}")  # fmt: skip
    width = {layer: runner.mlp_width(layer) for layer in range(runner.n_layers)}
    rand = [
        scores(runner, test_tasks, means, matched_random(sets["explained"], width, s))
        for s in range(MATCHED_SEEDS)
    ]
    row = {"table": "explained", "audited": cut, "basis": "matched_random",
           "size": len(sets["explained"]), "seeds": MATCHED_SEEDS}  # fmt: skip
    for key in ("faithfulness", "completeness"):
        values = [r[key] for r in rand]
        row |= {key: sum(values) / len(values), f"{key}_min": min(values),
                f"{key}_max": max(values)}  # fmt: skip
    rows.append(row)
    click.echo(f"top {cut}, matched random: faithfulness {row['faithfulness']:.3f} "
               f"({row['faithfulness_min']:.3f}–{row['faithfulness_max']:.3f})")  # fmt: skip
    return rows


def rank_neurons(runner, tasks: list[Task], steps: int, train: int):
    """Every neuron as (attribution, layer, neuron), largest attribution first.

    Args:
        runner: The model runner.
        tasks: Training template tasks to attribute.
        steps: Number of integrated-gradient steps.
        train: Number of training pairs per template.
    """
    attribution = {layer: torch.zeros(runner.mlp_width(layer)) for layer in range(runner.n_layers)}
    for template, task in zip(TEMPLATES, tasks, strict=True):
        part = integrated_gradients(runner, task, steps, batch=100)
        for layer, values in part.items():
            attribution[layer] += values / (len(TEMPLATES) * train)
        click.echo(f"attributed {template}")
    flat = [(float(v), layer, i) for layer, vs in attribution.items() for i, v in enumerate(vs)]
    return sorted(flat, key=lambda t: -abs(t[0]))


def curve_rows(runner, train_tasks, test_tasks, ranked) -> list[dict]:
    """Faithfulness and completeness at each of :data:`SIZES`, and for random neurons.

    Args:
        runner: The model runner.
        train_tasks: Training tasks used to compute mean activations.
        test_tasks: Held-out tasks used to compute scores.
        ranked: Neurons sorted by attribution as ``(value, layer, idx)``.
    """
    means = mean_activations(runner, train_tasks)
    every = sorted((layer, i) for _, layer, i in ranked)
    curve = []
    for n in SIZES:
        top = [(layer, i) for _, layer, i in ranked[:n]]
        row = {"table": "curve", "basis": "attribution", "size": n}
        row |= scores(runner, test_tasks, means, top)
        rand = [
            scores(runner, test_tasks, means, random.Random(s).sample(every, n)) for s in range(3)
        ]
        curve += [row, {"table": "curve", "basis": "random", "size": n,
                        "faithfulness": sum(r["faithfulness"] for r in rand) / 3,
                        "completeness": sum(r["completeness"] for r in rand) / 3}]  # fmt: skip
        click.echo(
            f"N={n}: faithfulness {row['faithfulness']:.3f}, completeness {row['completeness']:.3f}"
        )
    return curve


def neuron_rows(registry: dict, ranked) -> list[dict]:
    """One row per neuron of ``ranked``, with what the registry has on it.

    Args:
        registry: Registry entries indexed by ``(layer, neuron)``.
        ranked: Neurons sorted by attribution as ``(value, layer, idx)``.
    """
    rows = []
    for rank, (value, layer, i) in enumerate(ranked, 1):
        found = registry.get((layer, i), [])
        rows.append({
            "table": "neuron", "rank": rank, "layer": layer, "neuron_idx": i,
            "attribution": round(value, 6), "experiments": len(found),
            "verified_poles": sorted({r["pole"] for r in found if r["unit_status"] == "VERIFIED"}),
            "mentions_number": any(NUMBER_WORDS.search(r["explanation"] or "") for r in found),
            "slugs": sorted({r["slug"] for r in found}),
        })  # fmt: skip
    return rows


if __name__ == "__main__":
    main()
