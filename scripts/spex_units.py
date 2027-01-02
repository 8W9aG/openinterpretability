"""Test SPEX's sparsity assumption on the units of one answer (#15550).

SPEX (Kang et al., 2025) recovers a sparse Fourier surrogate of a model's output from random
masks. This script draws the number of masks that SPEX needs for one explanation, ``MASKS``.
It measures the coverage of each mask, as ``scripts/compressed_sensing_units.py`` does. Then
it fits the coverage in the ±1 Fourier basis, with two designs.

- ``full``: a degree-1 L1 fit over the whole universe. Its held-out R² and its number of
  coefficients show how sparse the answer is. A degree-2 fit over the whole universe has
  ``N (N - 1) / 2`` more terms. The row records that count, and the script does not fit them.
- ``subset``: the ``SUBSETS`` units that correlate most with the coverage on the training
  masks. Here the script measures how much the degree-2 terms add to the degree-1 fit. It
  compares that with the 0/1 pair-term fit of ``papers/compressed-sensing-units/``.

SPEX's own decoder (BCH codes and message passing) is not ported. Its paper names an L1 fit
over the low-degree Fourier basis as an alternative solver, and that is what is used here.

    uv run python scripts/spex_units.py --device cuda \\
        --out papers/compressed-sensing-units/spex.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import click
import torch
from compressed_sensing_units import (
    HOLDOUT,
    PROMPTS,
    SEED,
    Counted,
    analyse,
    fill_masks,
    greedy_row,
)
from sparse_recovery import l1_fit, marginal, overlap, pairs_order, ranked

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MASKS = 16_128  # SPEX's masks for one explanation at b = 8, t = 5 (Kang et al., 2025, Table 2)
SMALL = 1_600  # a smaller design, to see how the fit depends on the number of masks
SUBSETS = (50, 100, 200)  # the units, by marginal correlation, of the degree-2 fits
KEEP = 0.5  # in the ±1 basis the masks are balanced, so that its terms are orthogonal
FULL_CELLS = 5 * 10**8  # a larger degree-1 fit is skipped: FISTA reads the matrix 8,000 times
CELLS = 3 * 10**8  # a larger degree-2 matrix is fitted on the CPU


def signs(keep: torch.Tensor) -> torch.Tensor:
    """The masks in the Fourier basis: +1 for a kept unit and -1 for an ablated one.

    Args:
        keep: A boolean matrix, one row per mask.

    Examples:
        >>> signs(torch.tensor([[True, False]])).tolist()
        [[1.0, -1.0]]
    """
    return keep.float() * 2 - 1


def degree_two(s: torch.Tensor) -> torch.Tensor:
    """The columns of ``s`` and the product of each pair of them, the degree ≤ 2 terms.

    Args:
        s: The ±1 masks, one row per mask.

    Examples:
        >>> degree_two(torch.tensor([[1.0, -1.0, 1.0]])).tolist()
        [[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]]
    """
    i, j = torch.triu_indices(s.shape[1], s.shape[1], 1)
    return torch.cat([s, s[:, i] * s[:, j]], dim=1)


def top_share(weights: torch.Tensor, n: int, k: int = 20) -> float:
    """The share of the ``k`` largest weights, by size, that are pair terms.

    Args:
        weights: The fitted weights of ``degree_two``'s columns for ``n`` units.
        n: The number of units, which is the number of degree-1 columns.
        k: The number of weights to look at.

    Examples:
        >>> top_share(torch.tensor([0.1, 0.0, 0.9, 0.5]), 2, 2)
        1.0
        >>> top_share(torch.zeros(4), 2)
        0.0
    """
    order = torch.argsort(weights.abs(), descending=True)[:k]
    live = order[weights[order] != 0]
    return round(float((live >= n).float().mean()), 4) if len(live) else 0.0


def subset_row(s, x, y, train: int, screen: list[int], greedy_cols: list[int]) -> dict:
    """The degree-1 and degree-2 Fourier fits, and the 0/1 pair fit, on one subset.

    Args:
        s: The ±1 masks over the universe.
        x: The 0/1 masks over the universe.
        y: The coverage of each mask.
        train: The rows that fit the weights.
        screen: The subset's columns, from the training rows only.
        greedy_cols: The columns of the greedy set.

    Returns:
        The held-out R² and the nonzero count of each fit, and the pair terms' share of
        the largest degree-2 weights.
    """
    sub = s[:, screen]
    device = sub.device if sub.numel() * len(screen) <= CELLS else "cpu"
    one = l1_fit(sub, y, train)
    two = l1_fit(degree_two(sub).to(device), y.to(device), train)
    pair = pairs_order(x[:, screen], y, list(range(len(screen))), train)
    return {
        "n": len(screen),
        "fourier1_r2": round(one["r2"], 4),
        "fourier1_nonzero": one["nonzero"],
        "fourier2_r2": round(two["r2"], 4),
        "fourier2_nonzero": two["nonzero"],
        "fourier2_pair_share_top20": top_share(two["weights"], len(screen)),
        "zero_one_first_r2": round(pair["first_r2"], 4),
        "zero_one_pairs_r2": round(pair["r2"], 4),
        "greedy_in_subset": overlap(screen, greedy_cols)["recall"],
    }


def run_prompt(runner, means, model: str, prompt: str) -> list[dict]:  # long-function: 2 designs
    """Draw ``MASKS`` masks on one prompt, and fit the full and subset models.

    Args:
        runner: The model's runner.
        means: The unit means.
        model: The model's name.
        prompt: The prompt.

    Returns:
        The prompt's rows.
    """
    sets, units, token = analyse(runner, means, model, prompt)
    count = Counted(sets)
    base = sets.masks([[]])
    greedy = greedy_row(sets, count, units)
    chosen = greedy.pop("units")
    greedy_cols = [units.index(u) for u in chosen]
    n = len(units)
    head = {"model": model, "prompt": prompt, "universe": n, "greedy_size": len(chosen),
            "greedy_forward": greedy["forward"], "pair_terms": n * (n - 1) // 2}  # fmt: skip
    start = time.time()
    gen = torch.Generator().manual_seed(SEED + MASKS)
    keep = torch.rand(MASKS, n, generator=gen) < KEEP
    raws = sets.raw_masks(fill_masks(base, keep, units))
    y = torch.tensor([float("nan") if v is None else v for v in raws])
    summary = {"seconds": round(time.time() - start), "mask_mean": round(float(y.mean()), 4)}
    summary["mask_sd"] = round(float(y.std()), 4)
    rows = [head | {"table": "masks", "masks": MASKS} | summary]
    for m in (SMALL, MASKS):
        train = m - max(1, int(m * HOLDOUT))
        s, x = signs(keep[:m]), keep[:m].float()
        if m * n <= FULL_CELLS:
            device = "cuda" if s.device.type == "cuda" or torch.cuda.is_available() else "cpu"
            fit = l1_fit(s.to(device), y[:m].to(device), train)
            rows.append(head | {"table": "full", "masks": m, "fourier1_r2": round(fit["r2"], 4),
                                "fourier1_nonzero": fit["nonzero"],
                                "greedy_in_positive": overlap(ranked(fit["weights"])[: len(chosen)],
                                                              greedy_cols)["recall"]})  # fmt: skip
        else:
            rows.append(head | {"table": "full", "masks": m, "skipped": True})
        order = marginal(x[:train], y[:train])
        for k in SUBSETS:
            rows.append(head | {"table": "subset", "masks": m}
                        | subset_row(s, x, y[:m], train, order[:k], greedy_cols))  # fmt: skip
            click.echo(json.dumps({key: rows[-1][key] for key in ("masks", "n", "fourier1_r2",
                                                                  "fourier2_r2")}))  # fmt: skip
    return rows


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--only", type=int, multiple=True, help="Index of a prompt of PROMPTS; default all.")
def main(out: Path, device: str, only: tuple[int, ...]) -> None:  # pragma: no cover
    """Run every prompt of ``PROMPTS``, and write its rows to OUT.

    Args:
        out: The JSONL file.
        device: The models' device.
        only: The indices of the prompts to run, or none for every prompt.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    out.parent.mkdir(parents=True, exist_ok=True)
    corpus = read_corpus(Path("corpus.jsonl"))[0]
    loaded: dict = {}
    with open(out, "w", encoding="utf-8") as f:
        for at, (model, prompt) in enumerate(PROMPTS):
            if only and at not in only:
                continue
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
