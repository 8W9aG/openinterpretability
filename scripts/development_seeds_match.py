"""Match PolyPythias seed poles to the original Pythia-70m run (issue #16473).

For each seed's reviewed poles at step 143,000, this finds the best-correlated pole of the
original run. It uses the same 300 corpus windows and the rotated basis reference of
``openinterpretability.harness.sisters``. It also correlates every neuron with the same
index in the other run. The two measures say whether the runs share a neuron basis.

Rows go to ``papers/post-plateau-drift/results.seeds.jsonl``.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import torch

DEFAULT_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8, 9)
MODEL = "EleutherAI/pythia-70m"


def parse_pole(slug: str) -> tuple[int, int, str]:
    """The layer, neuron index and pole of a pole slug.

    Args:
        slug: Pole slug, such as ``EleutherAI--pythia-70m-seed1/L0/N889-positive``.

    Returns:
        ``(layer, neuron_idx, pole)``.

    Examples:
        >>> parse_pole("EleutherAI--pythia-70m-seed1/L0/N889-positive")
        (0, 889, 'positive')
    """
    parts = slug.split("/")
    return int(parts[1][1:]), int(parts[2][1:].split("-", 1)[0]), parts[2].rsplit("-", 1)[-1]


def selection_slugs(path: Path) -> list[str]:
    """The unique pole slugs in a results file, in order.

    Args:
        path: JSONL results file with ``pole`` rows.

    Returns:
        The slugs.
    """
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("table") == "pole" and row["slug"] not in out:
            out.append(row["slug"])
    return out


def match_row(seed: int, model: str, slug: str, unit: tuple, sisters) -> dict:
    """One seed pole's match row from its :class:`Sisters` result.

    Args:
        seed: PolyPythias seed number.
        model: Seed model name.
        slug: Seed pole slug.
        unit: ``(layer, neuron_idx, pole)`` of the seed pole.
        sisters: The sister result for ``unit`` from ``find_sisters``.

    Returns:
        A row with table ``seed_pole``.
    """
    layer, neuron, pole = unit
    top = sisters.matches[0]
    back = sisters.back[0]
    # The best match is mutual when its own best partner is the starting pole.
    mutual = (back.layer, back.neuron_idx, back.pole) == unit
    return {
        "table": "seed_pole",
        "seed": int(seed),
        "model": model,
        "slug": slug,
        "layer": layer,
        "neuron": neuron,
        "pole": pole,
        "match_layer": top.layer,
        "match_neuron": top.neuron_idx,
        "match_pole": top.pole,
        "pearson": round(float(top.pearson), 4),
        "rotated": round(float(sisters.rotated), 4),
        "above_rotated": bool(top.pearson > sisters.rotated),
        "same_index": (top.layer, top.neuron_idx, top.pole) == unit,
        "mutual": bool(mutual),
    }


def same_index_correlations(  # long-function: one streaming pass over paired layers
    source, other, texts: list[str], layers: list[int]
) -> dict[int, dict]:
    """Correlate each neuron with the same-index neuron of the other run in each layer.

    Args:
        source: Seed model runner.
        other: Original-run runner.
        texts: Shared texts.
        layers: Layer indices to compare.

    Returns:
        ``{layer: {"median", "p90", "high_share", "neurons"}}`` over neurons with variance.
    """
    from openinterpretability.harness.sisters import paired_rows

    # Accumulate in CPU float64, which MPS does not support.
    totals = {
        layer: {
            "n": 0.0,
            "sx": torch.zeros(1),
            "sy": torch.zeros(1),
            "sxx": torch.zeros(1),
            "syy": torch.zeros(1),
            "sxy": torch.zeros(1),
        }
        for layer in layers
    }
    initialized: set[int] = set()
    for src, oth in paired_rows(source, other, texts, layers, layers):
        for layer in layers:
            a = src[layer].cpu().double()
            b = oth[layer].cpu().double()
            if layer not in initialized:
                width = a.shape[1]
                for key in ("sx", "sy", "sxx", "syy", "sxy"):
                    totals[layer][key] = torch.zeros(width, dtype=torch.float64)
                initialized.add(layer)
            totals[layer]["n"] += a.shape[0]
            totals[layer]["sx"] += a.sum(0)
            totals[layer]["sy"] += b.sum(0)
            totals[layer]["sxx"] += (a * a).sum(0)
            totals[layer]["syy"] += (b * b).sum(0)
            totals[layer]["sxy"] += (a * b).sum(0)
    out = {}
    for layer in layers:
        stat = totals[layer]
        n = max(1.0, stat["n"])
        mx, my = stat["sx"] / n, stat["sy"] / n
        cov = stat["sxy"] / n - mx * my
        var = (stat["sxx"] / n - mx * mx).clamp(min=0) * (stat["syy"] / n - my * my).clamp(min=0)
        corr = torch.where(var > 1e-12, cov / var.sqrt(), torch.zeros_like(cov))
        values = corr[torch.isfinite(corr)].numpy()
        out[layer] = {
            "median": round(float(np.median(values)), 4) if values.size else None,
            "p90": round(float(np.percentile(values, 90)), 4) if values.size else None,
            "high_share": round(float(np.mean(np.abs(values) > 0.5)), 4) if values.size else None,
            "neurons": int(values.size),
        }
    return out


def seed_summary(seed: int, model: str, pole_rows: list[dict], same_index: dict[int, dict]) -> dict:
    """Summary row of one seed's matches and same-index correlations.

    Args:
        seed: Seed number.
        model: Seed model name.
        pole_rows: The seed's ``seed_pole`` rows.
        same_index: The same-index correlation summaries by layer.

    Returns:
        A row with table ``seed_summary``.
    """
    pearsons = [r["pearson"] for r in pole_rows]
    rotations = [r["rotated"] for r in pole_rows]
    all_median = [v["median"] for v in same_index.values() if v["median"] is not None]
    all_p90 = [v["p90"] for v in same_index.values() if v["p90"] is not None]
    all_high = [v["high_share"] for v in same_index.values() if v["high_share"] is not None]
    return {
        "table": "seed_summary",
        "seed": int(seed),
        "model": model,
        "poles": len(pole_rows),
        "same_index_matches": sum(1 for r in pole_rows if r["same_index"]),
        "above_rotated": sum(1 for r in pole_rows if r["above_rotated"]),
        "mutual": sum(1 for r in pole_rows if r["mutual"]),
        "median_pearson": round(float(np.median(pearsons)), 4) if pearsons else None,
        "median_rotated": round(float(np.median(rotations)), 4) if rotations else None,
        "same_index_corr_median": round(float(np.median(all_median)), 4) if all_median else None,
        "same_index_corr_p90": round(float(np.percentile(all_p90, 90)), 4) if all_p90 else None,
        "same_index_corr_high_share": round(float(np.median(all_high)), 4) if all_high else None,
    }


@click.command()
@click.option("--neuron-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("papers/neuron-development"), show_default=True)  # fmt: skip
@click.option("--corpus", type=click.Path(dir_okay=False, path_type=Path),
              default=Path("corpus.jsonl"), show_default=True)  # fmt: skip
@click.option("--windows", default=300, show_default=True)
@click.option("--window-tokens", default=64, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--seed", "seeds", multiple=True, type=int)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(neuron_dir, corpus, windows, window_tokens, device, seeds, out):
    """Match each seed's verified poles against the original Pythia-70m run.

    Args:
        neuron_dir: Folder holding ``results.seed*.jsonl``.
        corpus: JSONL corpus used to cut the fixed windows.
        windows: Number of windows.
        window_tokens: Tokens per window.
        device: Torch device.
        seeds: Seed numbers; default 1 to 9.
        out: Output JSONL path.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.explanation_scores import cut_windows
    from openinterpretability.harness.sisters import find_sisters

    chosen = tuple(seeds) if seeds else DEFAULT_SEEDS
    docs = [
        json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()[-200:]
    ]
    base = _load_runner(MODEL, device, "float32", "step143000")
    texts = cut_windows(base, docs, window_tokens)[:windows]
    layers = list(range(base.n_layers))
    rows = []
    for seed in chosen:
        name = f"EleutherAI/pythia-70m-seed{seed}"
        path = neuron_dir / (
            "results.seed1.expanded.jsonl" if seed == 1 else f"results.seed{seed}.jsonl"
        )
        slugs = selection_slugs(path)
        units = [parse_pole(slug) for slug in slugs]
        runner = _load_runner(name, device, "float32", "step143000")
        found, _tokens = find_sisters(
            runner, base, units, texts, other_name=MODEL, k=5, seed="current"
        )
        same = same_index_correlations(runner, base, texts, layers)
        pole_rows = [match_row(seed, name, slug, unit, found[unit])
                     for slug, unit in zip(slugs, units, strict=True)]  # fmt: skip
        rows += pole_rows
        rows.append(seed_summary(seed, name, pole_rows, same))
        click.echo(f"seed {seed}: {len(pole_rows)} poles matched")
        del runner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    del base
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    click.echo(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
