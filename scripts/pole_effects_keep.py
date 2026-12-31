"""Test if a pole's own pole-effects estimate predicts that its explanation keeps (#6128).

The outcomes and the poles are those of ``scripts/fisher_keep.py`` (#5118). The poles are
the VERIFIED poles of Qwen2.5-0.5B that reproduce on the base model. The outcome is whether
each one keeps its explanation on the instruct model. The predictor is the pole's
estimated rise in loss when it is mean-ablated (``openinterpretability/scans/pole_effects.py``).
The script estimates it for every pole, not only for the stored top 2,000. It uses the
settings of the stored table ``data/pole-effects/Qwen--Qwen2.5-0.5B.json``. So it can
also check its top poles against that table.

Each pole gets the percentile of its effect among the poles of the same sign in its layer.
The null shuffles the outcomes within each layer, as in #5118. The script changes no
weights and writes no record.

    uv run python scripts/pole_effects_keep.py --device cuda --cache pole-effects.pt \\
        --out papers/fisher-keep/pole-effects.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fisher_keep import BASE, CHAT, OUTCOMES, PLAIN, load_poles, statistic  # noqa: E402

from openinterpretability.interference.fisher import (  # noqa: E402
    PERMUTATIONS,
    SEED,
    layer_percentile,
    spearman,
    stratified_null,
)

TABLE = Path("data/pole-effects/Qwen--Qwen2.5-0.5B.json")
PREDICTORS = ("effect", "abs_effect", "rms")  # the signed effect, its size, and the control


def _percentile(values: torch.Tensor, neuron: int) -> float:
    """The percentile of ``values[neuron]`` among ``values``, rounded.

    Args:
        values: One value for each neuron of one layer.
        neuron: The neuron's index.

    Returns:
        A share from 0 to 1, as :func:`layer_percentile` gives it.
    """
    return round(layer_percentile(values.view(1, -1), 0, neuron), 6)


def add_effects(poles: list[dict], effects: dict, rms: torch.Tensor) -> None:
    """Put each pole's effect, its activation RMS and their within-layer percentiles on its row.

    The effect's percentile is among the poles of the same sign in the pole's layer.

    Args:
        poles: The rows of ``fisher_keep.load_poles``. They change in place.
        effects: ``{(layer, pole): tensor[width]}``, as ``pole_effects.estimate`` gives it.
        rms: A tensor ``[n_layers, width]`` of each neuron's activation RMS.
    """
    for p in poles:
        values = effects[(p["layer"], p["pole"])]
        p["effect"] = float(values[p["neuron"]])
        p["rms"] = float(rms[p["layer"], p["neuron"]])
        p["percentile"] = {
            "effect": _percentile(values, p["neuron"]),
            "abs_effect": _percentile(values.abs(), p["neuron"]),
            "rms": round(layer_percentile(rms, p["layer"], p["neuron"]), 6),
        }


def check_table(effects: dict, stored: list[dict]) -> dict:
    """Compare the estimate with the stored table's poles.

    Args:
        effects: ``{(layer, pole): tensor[width]}`` of the new estimate.
        stored: The table's ``poles`` rows, largest effect first.

    Returns:
        ``{"poles", "overlap", "spearman"}``. ``overlap`` is the share of the stored poles
        that are also in the new estimate's top as many. ``spearman`` is the rank
        correlation of the two estimates over the stored poles.
    """
    key = lambda r: (r["layer"], r["neuron"], r["pole"])  # noqa: E731
    rows = [(float(v), layer, i, pole) for (layer, pole), values in effects.items()
            for i, v in enumerate(values.tolist())]  # fmt: skip
    rows.sort(reverse=True)
    top = {(la, i, p) for _, la, i, p in rows[: len(stored)]}
    old = [r["effect"] for r in stored]
    new = [float(effects[(r["layer"], r["pole"])][r["neuron"]]) for r in stored]
    return {
        "poles": len(stored),
        "overlap": round(sum(key(r) in top for r in stored) / len(stored), 4),
        "spearman": round(spearman(old, new) or 0.0, 4),
    }


def _row(name: str, kind: str, predictor: str, units: list, res: dict) -> dict:
    """One ``test`` row.

    Args:
        name: The outcome.
        kind: The statistic: ``auc``, ``spearman``, ``partial_spearman`` or
            ``partial_spearman_margin``.
        predictor: One of :data:`PREDICTORS`.
        units: The poles in the test.
        res: The result of ``stratified_null``.

    Returns:
        The row, with the numbers rounded.
    """
    return {"table": "test", "outcome": name, "statistic": kind, "predictor": predictor,
            "n": len(units), "observed": round(res["observed"], 4),
            "null_mean": round(res["null_mean"], 4), "p": round(res["p"], 4)}  # fmt: skip


def tests(poles: list[dict]) -> list[dict]:
    """Each percentile against each outcome of ``fisher_keep``, with its within-layer null.

    For the Spearman outcomes, a ``partial_spearman`` row also takes the RMS percentile out
    of each effect percentile. For the keep outcomes, a ``partial_spearman_margin`` row
    correlates each effect percentile with the outcome. It takes the base margin out of
    both, because a pole near a gate on the base model fails more often
    (``base-instruct.md``).

    Args:
        poles: The rows of ``fisher_keep.load_poles``, after :func:`add_effects`.

    Returns:
        One ``test`` row for each test. The keep test of the signed effect also holds its
        null values, in shuffle order.
    """
    out = []
    for name, (kind, read) in OUTCOMES.items():
        units = [p for p in poles if read(p) is not None]
        ys, strata = [read(p) for p in units], [p["layer"] for p in units]
        control = [p["percentile"]["rms"] for p in units]
        for predictor in PREDICTORS:
            scores = [p["percentile"][predictor] for p in units]
            res = stratified_null(statistic(kind, scores), ys, strata)
            row = _row(name, kind, predictor, units, res)
            if name == "keeps" and predictor == "effect":
                row["null"] = [round(v, 4) for v in res["null"]]  # in shuffle order
            out.append(row)
            if kind == "spearman" and predictor != "rms":
                res = stratified_null(statistic("partial_spearman", scores, control), ys, strata)
                out.append(_row(name, "partial_spearman", predictor, units, res))
            if kind == "auc" and predictor != "rms":
                margins = [p["margin"] for p in units]
                res = stratified_null(statistic("partial_spearman", scores, margins), ys, strata)
                out.append(_row(name, "partial_spearman_margin", predictor, units, res))
    return out


def measure(device: str, corpus: str, settings: dict, batch: int) -> tuple[dict, torch.Tensor]:
    """Estimate every pole's effect, and read every neuron's activation RMS.

    Args:
        device: The device of the model.
        corpus: The corpus of the windows.
        settings: The stored table, whose ``windows``, ``window_tokens`` and ``seed`` are used.
        batch: The windows in one forward and backward pass.

    Returns:
        ``(effects, rms)``: the estimate and the RMS of ``scripts/fisher_keep.py``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.auditing.cli_evidence import read_corpus
    from openinterpretability.coverage import windows
    from openinterpretability.interference.fisher import activation_rms, fisher_windows
    from openinterpretability.interference.keep import sample_windows
    from openinterpretability.scans.pole_effects import estimate

    runner = _load_runner(BASE, device, "float32", None)
    texts = read_corpus(Path(corpus))[0]
    fit, test = windows(runner, texts, settings["windows"], settings["window_tokens"],
                        settings["seed"])  # fmt: skip
    effects = estimate(runner, fit, test, range(runner.n_layers), batch)
    rms = activation_rms(runner, fisher_windows(sample_windows(runner.tokenizer, corpus=corpus)))
    return effects, rms


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option(
    "--cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Save the estimate and the RMS here, and read them from here if it exists.",
)
@click.option("--device", default="cpu", show_default=True)
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--batch", default=4, show_default=True, type=click.IntRange(1))
def main(out: Path, cache: Path | None, device: str, corpus: str, batch: int) -> None:
    """Estimate every pole's effect, test it against the outcomes, and write the rows.

    Args:
        out: The JSON Lines file to write.
        cache: The file that holds the estimate and the RMS, or ``None`` for no cache.
        device: The device of the model.
        corpus: The corpus of the windows.
        batch: The windows in one forward and backward pass.
    """
    table = json.loads(TABLE.read_text())
    poles = load_poles(PLAIN, CHAT)
    if cache and cache.exists():
        saved = torch.load(cache)
    else:
        effects, rms = measure(device, corpus, table, batch)
        saved = {"effects": effects, "rms": rms}
        if cache:
            torch.save(saved, cache)
    add_effects(poles, saved["effects"], saved["rms"])
    results = tests(poles)
    summary = {"table": "summary", "base": BASE, "poles": len(poles),
               "keeps": sum(p["keeps"] for p in poles), "permutations": PERMUTATIONS,
               "seed": SEED, "estimate": {k: table[k] for k in ("windows", "window_tokens",
                                                               "seed")},
               "check": check_table(saved["effects"], table["poles"])}  # fmt: skip
    rows_out = [summary, *results, *({"table": "pole", **p} for p in poles)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows_out))
    click.echo(f"check against {TABLE}: {summary['check']}")
    for r in results:
        click.echo(f"{r['outcome']:14} {r['predictor']:10} {r['statistic']:16} "
                   f"{r['observed']:+.3f} null {r['null_mean']:+.3f} p={r['p']:.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
