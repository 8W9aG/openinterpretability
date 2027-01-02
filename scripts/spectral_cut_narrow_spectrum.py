"""The singular values of one matrix's fine-tuning change, for papers/spectral-cut-narrow.

The script reads the fine-tuned weights that ``spectral_cut_narrow.py`` wrote to its cache.
For each training seed, it writes one row for ``--matrix``. The row holds the singular values
of the change, the noise level, the DG-Hard threshold, and the values after smooth shrinkage.
It also writes one ``energy`` row for each seed and each cut. The row holds the shares of the
directions and of the energy that the cut keeps. The energy is the sum of the squared values.

    uv run python scripts/spectral_cut_narrow_spectrum.py --cache <dir> \\
        --out papers/spectral-cut-narrow/spectrum.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import fmean

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sequential_tuning import BASE  # noqa: E402
from spectral_cut_math import (  # noqa: E402
    dg_hard_threshold,
    is_matrix_in_scope,
    optimal_shrinkage,
)
from spectral_cut_narrow import edited_values, plan  # noqa: E402

# The middle layer's up_proj: the matrix type that Abro and Tahir (2026) show.
MATRIX = "model.layers.12.mlp.up_proj.weight"
PLACES = 7  # the decimal places of each singular value


def spectrum_row(change: torch.Tensor, name: str, seed: int) -> dict:
    """One ``singular_values`` row: the values of ``change`` before and after each estimator.

    Args:
        change: The fine-tune's change of one matrix.
        name: The matrix's name.
        seed: The training seed.
    """
    s = torch.linalg.svdvals(change)
    _, _, cut, kept = dg_hard_threshold(s, *change.shape)
    return {
        "table": "singular_values", "seed": seed, "name": name, "shape": list(change.shape),
        "threshold": round(float(cut), PLACES), "kept_hard": int(kept.sum()),
        "values": [round(v, PLACES) for v in s.tolist()],
        "shrunk": [round(v, PLACES) for v in optimal_shrinkage(s, *change.shape).tolist()],
    }  # fmt: skip


def energy_rows(spectra: list[tuple[torch.Tensor, int, int]], seed: int) -> list[dict]:
    """One ``energy`` row for each cut that keeps or drops whole directions.

    Args:
        spectra: The singular values, the rows and the columns of each matrix's change.
        seed: The training seed.

    Returns:
        ``mean`` shares give each matrix the same weight. ``pooled`` adds up all matrices first.
    """
    out = []
    for edit in plan():
        if edit.kind not in ("dg_hard", "threshold", "bulk", "energy", "energy_rest"):
            continue
        kept = [
            edited_values(edit, s, rows, cols, torch.Generator()).double()
            for s, rows, cols in spectra
        ]
        held = [float((k**2).sum()) for k in kept]
        whole = [float((s.double() ** 2).sum()) for s, _, _ in spectra]
        count = [int((k > 0).sum()) for k in kept]
        share = [n / len(k) for n, k in zip(count, kept, strict=True)]
        out.append({
            "table": "energy", "seed": seed, "condition": edit.name, "matrices": len(spectra),
            "directions_mean": round(fmean(share), 4),
            "directions_pooled": round(sum(count) / sum(map(len, kept)), 4),
            "energy_mean": round(fmean(h / w for h, w in zip(held, whole, strict=True)), 4),
            "energy_pooled": round(sum(held) / sum(whole), 4),
        })  # fmt: skip
    return out


@click.command()
@click.option("--base", default=BASE, show_default=True)
@click.option("--matrix", default=MATRIX, show_default=True)
@click.option("--cache", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(base: str, matrix: str, cache: Path, out: Path) -> None:  # pragma: no cover - reads GBs
    """Write the rows of each training seed in ``--cache``.

    Args:
        base: The base model.
        matrix: The matrix to read.
        cache: The folder of the fine-tuned weights.
        out: The JSON Lines file.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    before = {n: w.detach() for n, w in model.named_parameters() if is_matrix_in_scope(w)}
    rows = []
    for path in sorted(cache.glob("sst2-seed*.pt")):
        weights = torch.load(path, weights_only=True, mmap=True)["weights"]
        seed = int(path.stem.removeprefix("sst2-seed"))
        rows.append(spectrum_row(weights[matrix] - before[matrix], matrix, seed))
        click.echo(f"seed {seed}: DG-Hard keeps {rows[-1]['kept_hard']} directions")
        spectra = []
        for i, (name, weight) in enumerate(before.items(), 1):
            spectra.append((torch.linalg.svdvals(weights[name] - weight), *weight.shape))
            if i % 40 == 0 or i == len(before):
                click.echo(f"seed {seed}: {i}/{len(before)} spectra")
        rows += energy_rows(spectra, seed)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
