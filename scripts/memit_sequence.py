"""Sequences of MEMIT edits over a range of layers of pythia-70m, for papers/rome-sequence (#15703).

The facts, the checkpoints, the keep test and the measures are those of ``rome_sequence``.
The edits are MEMIT's, one fact at a time (``memit``). The null draws one random rank-one
edit for each layer and edit, with the norm of MEMIT's update there. A checkpoint row's
``edit_layer`` is the last layer of the range, and ``layers`` is the whole range. Its
distance is ‖ΔW‖ / ‖W_0‖ over all the layers of the range together.

``--pilot`` fits a few edits at each λ of :data:`LADDER`, and prints the share of the
residual that each one writes. It tests no pole::

    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --pilot 5
    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --order-seed 5363 \\
      --poles-from papers/rome-sequence/results.jsonl \\
      --out papers/rome-sequence/results-memit-L0-2-s5363.jsonl --cache-dir ~/.cache/memit

``--cap output`` gives δ ROME's cap. The default is MEMIT's own cap, which is tighter here.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from memit import CAPS, deltas_at, fact_rows, factor, fit_sequence  # noqa: E402
from random_delta_keep import base_rows  # noqa: E402
from rome_keep import COV_TOKENS, MODEL, down, param_name, second_moment  # noqa: E402
from rome_sequence import EDITS, SEED, SPARSE, make_env, make_facts, run_checkpoints  # noqa: E402
from rome_sequence_rows import read_rows  # noqa: E402

from openinterpretability.interference.keep import sample_windows, verified_records  # noqa: E402

# The λ values of the pilot. 15,000 is the paper's value for GPT-J.
LADDER = (15000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0)
WRITES = 0.9  # the pilot's rule: the largest power of ten whose edits write this share
LAMBDA = 100.0  # what the pilot chose for layers 0–2 and for layers 1–3


def layer_range(_ctx, _param, text: str) -> list[int]:
    """The edited layers of ``--layers``, in ascending order.

    Args:
        _ctx: Click's context.
        _param: Click's parameter.
        text: The layers, with commas between them.

    Examples:
        >>> layer_range(None, None, "2,0,1")
        [0, 1, 2]
    """
    return sorted({int(part) for part in text.split(",")})


def load_moments(model, tokenizer, layers: list[int], cache_dir: Path) -> tuple[dict, list]:
    """C's Cholesky factor at each layer and the context windows, kept in ``cache_dir``.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        layers: The edited layers.
        cache_dir: The folder of the cached files.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    windows, chols, ctx_file = None, {}, cache_dir / "ctx.pt"
    for layer in layers:
        path = cache_dir / f"chol-L{layer}.pt"
        if not path.exists() or not ctx_file.exists():
            windows = windows or sample_windows(tokenizer, COV_TOKENS)
            torch.save(windows[-3:], ctx_file)
            torch.save(factor(second_moment(model, windows, layer)), path)
        chols[layer] = torch.load(path)
    return chols, torch.load(ctx_file)


def load_records(wiki_dir: Path, slugs) -> list:
    """The VERIFIED records of the poles in ``slugs``, without a read of the whole registry.

    The whole registry takes several GB of memory. A pole's standing depends on its own
    neuron's records and the errata alone. So this copies those into a small registry, and
    the usual loader reads that.

    Args:
        wiki_dir: The registry.
        slugs: The poles, as ``model/L<layer>/N<neuron>-<pole>``.

    Raises:
        ValueError: A pole of ``slugs`` does not stand VERIFIED.
    """
    with tempfile.TemporaryDirectory() as folder:
        small = Path(folder)
        for path in wiki_dir.glob("errata.jsonl*"):
            shutil.copy(path, small)
        for neuron in {slug.rsplit("-", 1)[0] for slug in slugs}:
            unit = Path("experiments") / neuron
            for path in (wiki_dir / unit.parent).glob(unit.name + "-*"):
                shutil.copytree(path, small / unit.parent / path.name)
        records = [r for r in verified_records(small, MODEL)
                   if r.submission.identifier.slug in slugs]  # fmt: skip
    if missing := set(slugs) - {r.submission.identifier.slug for r in records}:
        raise ValueError(f"not VERIFIED: {sorted(missing)}")
    return records


def pilot(model, tokenizer, facts, ctx, layers: list[int], chols: dict) -> list[dict]:
    """The mean share of the residual that the edits of ``facts`` write, at each λ.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        facts: The first facts of a sequence.
        ctx: The context windows.
        layers: The edited layers.
        chols: C's factor at each layer.
    """
    out = []
    for lam in LADDER:
        rows = fact_rows(facts, fit_sequence(model, tokenizer, facts, ctx, layers, chols, lam))
        shares = [w for r in rows for w in r["written"]]
        out.append({"table": "pilot", "layers": layers, "lambda": lam, "edits": len(facts),
                    "written_mean": round(sum(shares) / len(shares), 4),
                    "written_min": round(min(shares), 4)})  # fmt: skip
        click.echo(json.dumps(out[-1]))
    return out


def progress_writer(edits_file: Path, start: float, previous: int, n_edits: int):
    """Build the checkpoint callback for a fresh or resumed fit.

    Args:
        edits_file: Destination of the fitted edits.
        start: Start time on the monotonic clock.
        previous: Number of edits loaded from disk.
        n_edits: Target edit count.
    """

    def save(edits: list) -> None:
        """Keep the edits so far, and log the count with the time left.

        Args:
            edits: Every edit so far.
        """
        torch.save(edits, edits_file)
        left = (time.monotonic() - start) / (len(edits) - previous) * (n_edits - len(edits))
        click.echo(f"edit {len(edits)}/{n_edits}, about {left / 60:.1f} min left", err=True)

    return save


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--device", default="cpu", show_default=True)
@click.option("--layers", callback=layer_range, required=True, help="For example 0,1,2.")
@click.option("--lam", default=LAMBDA, show_default=True, help="MEMIT's λ.")
@click.option("--cap", type=click.Choice(CAPS), default="hidden", show_default=True,
              help="The cap on δ: MEMIT's own (hidden), or ROME's (output).")  # fmt: skip
@click.option(
    "--hold-scale",
    type=click.FloatRange(min=0, min_open=True),
    help="Hold each cap at this multiple of its value on the base model.",
)
@click.option("--edits", "n_edits", default=EDITS, show_default=True)
@click.option("--order-seed", default=SEED, show_default=True,
              help="The seed of the facts, and of the random null.")  # fmt: skip
@click.option("--poles-from", default="papers/rome-sequence/results.jsonl", show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path), required=True,
              help="Keeps C, the context windows and the fitted edits.")  # fmt: skip
@click.option("--pilot", "n_pilot", type=int, help="Print each λ's written share, then stop.")
def main(wiki_dir, out, device, layers, lam, cap, n_edits, order_seed, poles_from, cache_dir,
         n_pilot, hold_scale) -> None:  # pragma: no cover - loads the model  # fmt: skip
    """Fit a MEMIT sequence, then test it and its random null at each checkpoint.

    A stopped run continues from ``--cache-dir`` and ``--out`` when it runs again.

    Args:
        wiki_dir: The registry that holds the VERIFIED records.
        out: The JSONL file to write.
        device: The device of the model.
        layers: The edited layers.
        lam: λ.
        cap: The cap on δ, one of ``memit.CAPS``.
        n_edits: The number of edits.
        order_seed: The seed of the facts and of the null.
        poles_from: A results file whose ``base`` rows name the poles.
        cache_dir: The folder of the caches.
        hold_scale: Multiplier of the base cap, or None for a moving cap.
        n_pilot: The number of pilot edits, or None for a run.
    """
    from nf4_keep import paper_poles

    from openinterpretability.cli import _load_runner

    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    model.requires_grad_(False)
    chols, ctx = load_moments(model, tokenizer, layers, cache_dir)
    if n_pilot:
        pilot(model, tokenizer, make_facts(tokenizer, n_pilot, order_seed), ctx, layers, chols)
        return
    facts, name = make_facts(tokenizer, n_edits, order_seed), "-".join(map(str, layers))
    suffix = "" if hold_scale is None else f"-held{hold_scale}"
    edits_file = cache_dir / f"edits-{cap}{suffix}-L{name}-lam{lam:g}-s{order_seed}.pt"
    done, start = torch.load(edits_file) if edits_file.exists() else [], time.monotonic()

    save = progress_writer(edits_file, start, len(done), n_edits)
    edits = fit_sequence(
        model, tokenizer, facts, ctx, layers, chols, lam, done, save, cap, hold_scale
    )
    paper = paper_poles(poles_from, MODEL)
    records = load_records(wiki_dir, paper)
    env = make_env(runner, records, layers[-1], paper, poles_from)
    env["weight"] = {param_name(lay): down(model, lay).weight.detach().cpu().clone()
                     for lay in layers}  # fmt: skip
    env["deltas"] = lambda e, kind, seed: deltas_at(e, layers, SPARSE, kind, seed)
    env["fields"] = {"editor": "memit", "order_seed": order_seed, "null_seed": order_seed,
                     "layers": layers, "lambda": lam, "cap": cap}  # fmt: skip
    if hold_scale is not None:
        env["fields"]["hold_scale"] = hold_scale
    lines = read_rows(out) or (base_rows(records, env["state"]["on_base"], MODEL)
                               + fact_rows(facts, edits))  # fmt: skip
    run_checkpoints(env, edits, facts, lines, out, [c for c in SPARSE if c <= n_edits], None)
    click.echo("done", err=True)


if __name__ == "__main__":
    main()
