"""The singular values of one matrix's fine-tuning change, for papers/spectral-cut-narrow.

The script reads the fine-tuned weights that ``spectral_cut_narrow.py`` wrote to its cache.
For each training seed, it writes one row for ``--matrix``. The row holds the singular values
of the change, the noise level, the DG-Hard threshold, and the values after smooth shrinkage.

    uv run python scripts/spectral_cut_narrow_spectrum.py --cache <dir> \\
        --out papers/spectral-cut-narrow/spectrum.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sequential_tuning import BASE  # noqa: E402
from spectral_cut_math import dg_hard_threshold, optimal_shrinkage  # noqa: E402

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


@click.command()
@click.option("--base", default=BASE, show_default=True)
@click.option("--matrix", default=MATRIX, show_default=True)
@click.option("--cache", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(base: str, matrix: str, cache: Path, out: Path) -> None:  # pragma: no cover - reads GBs
    """Write the row of each training seed in ``--cache``.

    Args:
        base: The base model.
        matrix: The matrix to read.
        cache: The folder of the fine-tuned weights.
        out: The JSON Lines file.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    before = dict(model.named_parameters())[matrix].detach()
    rows = []
    for path in sorted(cache.glob("sst2-seed*.pt")):
        weights = torch.load(path, weights_only=True, mmap=True)["weights"]
        seed = int(path.stem.removeprefix("sst2-seed"))
        rows.append(spectrum_row(weights[matrix] - before, matrix, seed))
        click.echo(f"seed {seed}: DG-Hard keeps {rows[-1]['kept_hard']} directions")
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
