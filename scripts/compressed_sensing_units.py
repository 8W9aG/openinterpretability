"""Find an answer's units with random keep-sets and sparse recovery (#5602).

For each prompt it runs ``explain``'s analysis, as ``scripts/coverage_planner.py`` does. The
*universe* is every unit of the analysis. Every method searches it, and every unit outside
it stays mean-ablated. No unit is kept in advance.

- ``greedy``: :func:`openinterpretability.explain.explain_joint.greedy` to a coverage of ``TARGET``.
  The script counts its forward and backward passes.
- ``sensing``: ``M`` random keep-masks, each unit kept with probability ``KEEP``. The raw
  coverage of each mask is fitted against the mask with an L1 penalty and with orthogonal
  matching pursuit (``scripts/sparse_recovery.py``). The units with the largest weights, best first,
  make nested sets, and the script measures the coverage of each.
- ``pairs``: the L1 fit again, on the first ``PAIR_SCREEN`` units by their correlation with
  the coverage on the training masks. It adds a term for each pair of them. A first-order fit
  on the same units is the comparison. A greedy search on the fitted model orders the units.
- ``hybrid``: the greedy plan, but only over the first ``SCREEN`` units by that correlation.
- ``random``: sets of the greedy set's size and kinds, drawn from the universe.

No LLM is called. Each row goes to the JSONL file.

    uv run python scripts/compressed_sensing_units.py --device cuda \\
        --out papers/compressed-sensing-units/results.jsonl
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import click
import torch
from sparse_recovery import (
    first_at,
    l1_fit,
    marginal,
    omp,
    overlap,
    pairs_order,
    ranked,
    standardise,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROMPTS = (  # (model, prompt): the prompts with explanation records in wiki/explanations/
    ("EleutherAI/pythia-70m", "A week has seven days and a year has twelve"),
    ("EleutherAI/pythia-70m", "The sun rises in the"),
    ("Qwen/Qwen2.5-0.5B", "A week has seven days and a year has twelve"),
)
SEED = 5602
TARGET = 0.9  # the coverage that each method's set must reach
KEEP = 0.5  # the probability that a random keep-mask keeps a unit
MS = (50, 100, 200, 400, 800, 1600, 3200)  # the numbers of random keep-masks
SWEEP = (0.2, 0.8, 0.95)  # other keep probabilities, each with SWEEP_M masks
SWEEP_M = 1600
CONFIGS = [(KEEP, m) for m in MS] + [(p, SWEEP_M) for p in SWEEP]
HOLDOUT = 0.2  # the share of the masks that the fit does not see, for its R²
LONGEST = 400  # the largest recovered set whose coverage is measured
SCREEN = 400  # the units, by marginal correlation, that the hybrid's greedy plan searches
PAIR_SCREEN = 200  # the units, by marginal correlation, that the pairwise fit keeps
DRAWS = 16  # random sets for the baseline
FILL_ROWS = 64  # mask rows filled at a time
GPU_CELLS = 2 * 10**8  # a larger design matrix is fitted on the CPU, where memory is ample


def slots(units: list) -> tuple[list[int], list[int], list[int]]:
    """Each unit's mask (0 positive, 1 negative, 2 head), layer and index, as three lists.

    Args:
        units: The units, ``(layer, index, pole)``.

    Examples:
        >>> slots([(0, 1, "positive"), (2, 3, "negative"), (1, 4, "head")])
        ([0, 1, 2], [0, 2, 1], [1, 3, 4])
    """
    from openinterpretability.explain.explain_groups import HEAD

    kinds = [2 if pole == HEAD else 0 if pole == "positive" else 1 for _, _, pole in units]
    return kinds, [u[0] for u in units], [u[1] for u in units]


def fill_masks(base: tuple[torch.Tensor, ...], keep: torch.Tensor, units: list):
    """Masks with one row for each row of ``keep``: the units that the row keeps.

    Args:
        base: One empty row of masks, as ``KeptSets.masks([[]])`` gives them.
        keep: A boolean matrix, one row per set and one column per unit of ``units``.
        units: The units, in the columns' order.

    Returns:
        The positive, negative and head masks.

    Examples:
        >>> base = (torch.zeros(1, 1, 2, dtype=torch.bool),) * 2 + (torch.zeros(1, 1, 1,
        ...         dtype=torch.bool),)
        >>> keep = torch.tensor([[True, False], [False, True]])
        >>> out = fill_masks(base, keep, [(0, 1, "positive"), (0, 0, "head")])
        >>> out[0][0].tolist(), out[2][0].tolist()
        ([[False, True], [False, False]], [[False], [True]])
    """
    rows = keep.shape[0]
    masks = tuple(m.expand(-1, rows, -1).clone() for m in base)
    kinds, layers, indices = (torch.tensor(v) for v in slots(units))
    keep = keep.to(masks[0].device)
    for kind in range(3):
        cols = (kinds == kind).nonzero().flatten()
        if not len(cols):
            continue
        at, index = layers[cols][None, :], indices[cols][None, :]
        for start in range(0, rows, FILL_ROWS):  # the broadcast index is rows × units
            row = torch.arange(start, min(start + FILL_ROWS, rows))[:, None]
            masks[kind][at, row, index] = keep[row[:, 0]][:, cols.to(keep.device)]
    return masks


class Counted:
    """Counts the rows of the forward passes, and the backward passes, of one ``KeptSets``."""

    def __init__(self, sets):
        """Wrap ``sets``'s forward pass and its gradient.

        Args:
            sets: The ``KeptSets`` to count.
        """
        self.forward = self.backward = 0
        # Replace the two methods on the instance, so that the greedy plan calls the counted ones.
        forward, grads = sets._forward_pos, sets.grad_deltas

        def counted_forward(rows: int):
            """Count ``rows``, then run the pass.

            Args:
                rows: The rows of the pass.

            Returns:
                The pass's logits.
            """
            self.forward += rows
            return forward(rows)

        def counted_grads(prefix):
            """Count one backward pass, then run it.

            Args:
                prefix: The kept units.

            Returns:
                The first-order gains.
            """
            self.backward += 1
            return grads(prefix)

        sets._forward_pos, sets.grad_deltas = counted_forward, counted_grads

    def take(self) -> tuple[int, int]:
        """The counts since the last call, then zero them.

        Returns:
            ``(forward rows, backward passes)``.
        """
        out = (self.forward, self.backward)
        self.forward = self.backward = 0
        return out


def coverage_path(sets, base, units: list, order: list[int], longest: int) -> list[float]:
    """The capped coverage of the first 1, 2, … ``longest`` units of ``order``.

    Args:
        sets: The prompt's ``KeptSets``.
        base: One empty row of masks.
        units: The universe.
        order: Columns of the universe, best first.
        longest: The largest set to measure.

    Returns:
        Each set's capped coverage, rounded.
    """
    from openinterpretability.explain.explain_joint import capped

    order = order[:longest]
    if not order:
        return []
    keep = torch.zeros(len(order), len(units), dtype=torch.bool)
    for row in range(len(order)):
        keep[row, order[: row + 1]] = True
    return [round(capped(v), 4) for v in sets.raw_masks(fill_masks(base, keep, units))]


def analyse(runner, means, model: str, prompt: str):
    """``explain``'s analysis of one prompt: its batched measure and its planned experiments.

    Args:
        runner: The model's runner.
        means: The unit means.
        model: The model's name.
        prompt: The prompt.

    Returns:
        ``(KeptSets with nothing kept in advance, every analysed unit, answer token)``.
    """
    from openinterpretability.cli.runs.cli_explain import Ask, _analyse, _answer
    from openinterpretability.explain import explain_coverage as ec

    seen = {}
    original = ec.coverage_plan

    def spy(*args, **kwargs):
        """Record the plan's arguments, then make the plan.

        Args:
            args: The plan's positional arguments.
            kwargs: The plan's keyword arguments.

        Returns:
            The plan.
        """
        seen["args"], seen["order"] = args, list(args[6].experiments)
        return original(*args, **kwargs)

    ec.coverage_plan = spy
    try:
        _analyse(runner, means, Ask(model, prompt, _answer(runner, None), -1, 20, 8, 1.0, 10),
                 Path("wiki"))  # fmt: skip
    finally:
        ec.coverage_plan = original
    _, prompt, _, token, position, order, _, _ = seen["args"]
    units = sorted({unit for unit, *_ in order})
    return ec.scorer(runner, means, prompt, token, position, []), units, token


def sense(sets, base, units: list, m: int, keep: float, seed: int) -> tuple:
    """Sparse recovery from ``m`` random keep-masks, for both fits, with each set's coverage.

    Args:
        sets: The prompt's ``KeptSets``.
        base: One empty row of masks.
        units: The universe.
        m: The number of masks.
        keep: The probability that a mask keeps a unit.
        seed: The seed of the masks.

    Returns:
        The row, the L1 fit's order, the design matrix, the responses and the training rows.
    """
    gen = torch.Generator().manual_seed(seed)
    masks = torch.rand(m, len(units), generator=gen) < keep
    raws = sets.raw_masks(fill_masks(base, masks, units))
    device = base[0].device if m * len(units) <= GPU_CELLS else "cpu"
    x = masks.to(device=device, dtype=torch.float32)
    y = torch.tensor([float("nan") if v is None else v for v in raws], device=device)
    train = m - max(1, int(m * HOLDOUT))
    l1 = l1_fit(x, y, train)
    xs, ys, *_ = standardise(x, y)
    out = {"m": m, "keep": keep, "l1_r2": round(l1["r2"], 4), "l1_nonzero": l1["nonzero"],
           "mask_mean": round(float(y.mean()), 4), "mask_sd": round(float(y.std()), 4)}  # fmt: skip
    l1_order = ranked(l1["weights"])
    out["l1_path"] = coverage_path(sets, base, units, l1_order, LONGEST)
    out["omp_path"] = coverage_path(sets, base, units, omp(xs, ys, min(LONGEST, m - 1)), LONGEST)
    for name in ("l1", "omp"):
        out[f"{name}_to_{TARGET}"] = first_at(out[f"{name}_path"], TARGET)
    return out, l1_order, x, y, train


def greedy_row(sets, count: Counted, units: list) -> dict:
    """The greedy plan over ``units``, one experiment for each unit, with its passes.

    Args:
        sets: The prompt's ``KeptSets``.
        count: The counter of ``sets``'s passes.
        units: The units to pick from.

    Returns:
        ``path`` (coverage after 0, 1, 2 … picks), ``units``, ``size``, ``reached``,
        ``forward``, ``backward`` and ``seconds``.
    """
    from openinterpretability.explain.explain_joint import greedy

    count.take()
    start = time.time()
    plan = greedy([sets], [SimpleNamespace(target=u, units=[u]) for u in units], TARGET)
    forward, backward = count.take()
    path = [round(plan.now[0], 4)]
    for gain in plan.gains:
        path.append(round(path[-1] + gain, 4))
    chosen = [u for e in plan.chosen for u in e.units]
    return {"path": path, "units": chosen, "size": len(chosen),
            "reached": bool(plan.reached), "forward": forward, "backward": backward,
            "seconds": round(time.time() - start)}  # fmt: skip


def run_prompt(runner, means, model: str, prompt: str) -> list[dict]:  # long-function: 4 methods
    """Compare greedy, sparse recovery, the hybrid and random sets on one prompt.

    Args:
        runner: The model's runner.
        means: The unit means.
        model: The model's name.
        prompt: The prompt.

    Returns:
        The prompt's rows.
    """
    from openinterpretability.explain.explain_coverage import matched_draw
    from openinterpretability.explain.explain_joint import capped

    sets, units, token = analyse(runner, means, model, prompt)
    count = Counted(sets)
    base = sets.masks([[]])
    head = {"model": model, "prompt": prompt, "answer": runner.tokenizer.decode([token]),
            "universe": len(units), "heads": sum(u[2] == "head" for u in units),
            "every_kept": round(capped(sets.raw([units])[0]), 4)}  # fmt: skip
    full = greedy_row(sets, count, units)
    chosen = full.pop("units")
    rows = [head | {"table": "greedy", "units": [list(u) for u in chosen]} | full]
    click.echo(json.dumps({k: full[k] for k in ("size", "forward", "seconds")}))
    rng = random.Random(SEED)
    drawn = [matched_draw(rng, units, chosen) for _ in range(DRAWS)]
    randoms = [round(capped(v), 4) for v in sets.raw(drawn)]
    rows.append(head | {"table": "random", "size": len(chosen), "coverage": randoms})
    greedy_cols = [units.index(u) for u in chosen]
    for keep, m in CONFIGS:
        count.take()
        start = time.time()
        found, l1_order, x, y, train = sense(sets, base, units, m, keep, SEED + m)
        screen = marginal(x, y)
        pairs = pairs_order(x, y, marginal(x[:train], y[:train])[:PAIR_SCREEN], train)
        found["pairs_r2"], found["pairs_nonzero"] = round(pairs["r2"], 4), pairs["nonzero_pairs"]
        found["pairs_first_r2"] = round(pairs["first_r2"], 4)
        found["pairs_path"] = coverage_path(sets, base, units, pairs["order"], LONGEST)
        found[f"pairs_to_{TARGET}"] = first_at(found["pairs_path"], TARGET)
        k = len(chosen)
        for name, cols in (("l1", l1_order), ("marginal", screen), ("pairs", pairs["order"])):
            found[f"{name}_overlap"] = overlap(cols[:k], greedy_cols)
        found["screen_recall"] = overlap(screen[:SCREEN], greedy_cols)["recall"]
        for name in ("l1", "omp", "pairs"):
            path = found[f"{name}_path"]
            found[f"{name}_best"] = max(path, default=None)
            found[f"{name}_at_greedy_size"] = path[k - 1] if len(path) >= k else None
        found["fit_forward"], _ = count.take()
        hybrid = greedy_row(sets, count, [units[i] for i in screen[:SCREEN]])
        hybrid.pop("units")
        found["hybrid"] = hybrid
        found["seconds"] = round(time.time() - start)
        rows.append(head | {"table": "sensing"} | found)
        shown = ("keep", "m", "l1_r2", "l1_best", "screen_recall", "seconds")
        brief = [hybrid[k] for k in ("size", "reached", "forward")]
        click.echo(json.dumps({k: found[k] for k in shown} | {"hybrid": brief}))
    return rows


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def main(out: Path, device: str) -> None:  # pragma: no cover - loads the models
    """Run every prompt of ``PROMPTS``, and write its rows to OUT.

    Args:
        out: The JSONL file.
        device: The models' device.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    out.parent.mkdir(parents=True, exist_ok=True)
    corpus = read_corpus(Path("corpus.jsonl"))[0]
    loaded: dict = {}
    with open(out, "w", encoding="utf-8") as f:
        for model, prompt in PROMPTS:
            if model not in loaded:
                loaded.clear()
                runner = _load_runner(model, device, "float32")
                loaded[model] = (runner, unit_means(runner, model, corpus, 20_000))
            runner, means = loaded[model]
            for row in run_prompt(runner, means, model, prompt):
                f.write(json.dumps(row) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
