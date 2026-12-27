"""Why later ROME edits are larger: the residual's part and the key's part (#15703).

A ROME edit is Λuᵀ with u = C⁻¹k* and Λ = r / (uᵀk*). So its norm is exactly ‖r‖ · g, with
the key's gain g = ‖u‖ / (uᵀk*). r is the δ that ROME fits. The script fits the same facts
three ways, and records ‖r‖, g, the norm of the layer's unedited output and the clamp.
``hit`` says whether the new object is the top prediction right after the edit. The ways:

* ``sequence``: each on the model as the earlier edits left it, as in ``rome_sequence``.
* ``alone``: each on the base model.
* ``fixed``: in sequence, with the clamp on δ held at its value on the base model.

    uv run python scripts/rome_growth.py --device mps --order-seed 5363 \\
      --cache-dir ~/.cache/memit --out papers/rome-sequence/growth.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memit import memit_u  # noqa: E402
from random_delta_keep import changed  # noqa: E402
from rome_fit import fit  # noqa: E402
from rome_keep import LAYER, MODEL, contexts, param_name  # noqa: E402
from rome_sequence import EDITS, SEED, make_facts, top_share  # noqa: E402
from rome_sequence_rows import read_rows, write_rows  # noqa: E402

ARMS = ("sequence", "alone", "fixed")


def grow(model, tokenizer, facts, ctx_windows, chol, arm: str, limits: list | None = None,
         layer: int = LAYER) -> list[dict]:  # fmt: skip
    """The parts of each edit's norm in one arm.

    Args:
        model: The base model. It is put back as it was.
        tokenizer: Its tokenizer.
        facts: The facts, in order.
        ctx_windows: Corpus batches that give the fit's prefixes.
        chol: The Cholesky factor of C at ``layer``.
        arm: One of :data:`ARMS`.
        limits: Each fact's clamp on the base model, for the ``fixed`` arm.
        layer: The edited layer.

    Returns:
        One row for each fact.
    """
    name, total, rows, start = param_name(layer), None, [], time.monotonic()
    for i, fact in enumerate(facts):
        ctxs = contexts(tokenizer, ctx_windows, fact[0])
        with changed(model, {} if total is None or arm == "alone" else {name: total}):
            got = fit(model, tokenizer, ctxs, fact, layer, limits[i] if arm == "fixed" else None)
        resid, key = got["delta"].cpu(), got["key"].cpu()
        u = memit_u(chol, key, 0.0)  # λ = 0: ROME's update, which writes all of r at k*
        step = torch.outer(resid, u)
        total = step if total is None else total + step
        with changed(model, {name: step if arm == "alone" else total}):
            hit = top_share(model, tokenizer, [fact])
        rows.append({"table": "growth", "arm": arm, "index": i, "subject": fact[0],
                     "edit_norm": round(float(step.norm()), 6),
                     "resid_norm": round(float(resid.norm()), 6),
                     "key_gain": round(float(u.norm()), 8),
                     "key_norm": round(float(key.norm()), 6),
                     "out_norm": round(float(got["out"].norm()), 6),
                     "limit": round(got["limit"], 6), "hit": hit == 1.0,
                     "clamped": bool(resid.norm() >= got["limit"] * 0.999)})  # fmt: skip
        if (i + 1) % 10 == 0:
            left = (time.monotonic() - start) / (i + 1) * (len(facts) - i - 1) / 60
            click.echo(f"{arm} {i + 1}/{len(facts)}, about {left:.1f} min left", err=True)
    return rows


@click.command()
@click.option("--device", default="cpu", show_default=True)
@click.option("--edits", "n_edits", default=EDITS, show_default=True)
@click.option("--order-seed", default=SEED, show_default=True)
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True,
              help="The rows are added to it, so it can hold several orders.")  # fmt: skip
def main(device, n_edits, order_seed, cache_dir, out) -> None:  # pragma: no cover - loads the model
    """Fit the facts of one order in each arm, and add their rows to ``--out``.

    Args:
        device: The device of the model.
        n_edits: The number of facts.
        order_seed: The seed of the facts.
        cache_dir: The caches of ``memit_sequence``.
        out: The JSONL file.
    """
    from memit_sequence import load_moments

    from openinterpretability.cli import _load_runner

    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    model.requires_grad_(False)
    chols, ctx = load_moments(model, tokenizer, [LAYER], cache_dir)
    facts, lines, limits = make_facts(tokenizer, n_edits, order_seed), read_rows(out), None
    for arm in ("alone", "sequence", "fixed"):
        rows = grow(model, tokenizer, facts, ctx, chols[LAYER], arm, limits)
        limits = [r["limit"] for r in rows] if arm == "alone" else limits
        lines += [{**r, "order_seed": order_seed, "edit_layer": LAYER} for r in rows]
        write_rows(out, lines)
    click.echo(json.dumps({"rows": len(lines)}), err=True)


if __name__ == "__main__":
    main()
