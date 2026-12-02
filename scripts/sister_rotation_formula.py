"""Test a formula for the sister search's rotated reference against the real rotation (#4018).

Each row of ``docs/analyses/sister-neurons.jsonl`` has ``rotated``. That is the best
Pearson correlation of the pole ``x`` with a pole of a Haar-random rotation of its top
match's layer. ``harness/sisters.py`` builds that rotation, and it costs memory, disk and
time. If the layer's activations ``a`` were Gaussian, the reference would follow from
three numbers that an unrotated pass gives:

- ``c = Cov(x, a)``, the pole's covariance with each unit of the layer;
- ``var x``;
- ``tr Σ``, the sum of the units' variances.

A random unit vector ``r`` gives the unit ``r · a``. Its correlation with ``x`` is about
``(r · c) / sqrt(var x · tr Σ / w)`` in ``w`` dimensions. Over the ``w`` orthogonal units of
one rotation, the coordinates ``r · c`` behave like ``|c| z / sqrt(w)`` for standard normal
``z``. So the best absolute correlation is about ``M_w |c| / sqrt(var x · tr Σ)``, where
``M_w`` is the expected maximum of ``w`` absolute standard normals. A pole keeps one sign
of the unit, ``max(0, ±r · a)``. For a zero-mean Gaussian, that scales a correlation by
``KAPPA``. So the formula is ``KAPPA · M_w · |c| / sqrt(var x · tr Σ)``.

This script runs both models over the scan corpus once for one model pair. For each
stored row it measures the exact rotated reference again, the unclamped one, and the
formula's inputs. It writes one JSON line per row::

    uv run python scripts/sister_rotation_formula.py --source openai-community/gpt2 \\
        --other EleutherAI/pythia-70m --out gpt2-pythia.jsonl
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import click
import torch

from openinterpretability.harness.sisters import paired_rows, pole_columns, rotation

KAPPA = 0.5 / math.sqrt(0.5 - 1 / (2 * math.pi))  # corr(x, relu(z)) / corr(x, z), Gaussian
DRAWS = 4000  # draws for M_w


def max_abs_normal(width: int, draws: int = DRAWS, seed: int = 4018) -> float:
    """``M_w``: the expected maximum of ``width`` absolute standard normals, by simulation.

    Args:
        width: How many normals.
        draws: How many draws to average.
        seed: The generator's seed.

    Returns:
        The mean of the maxima.

    >>> round(max_abs_normal(1, draws=20000), 1)
    0.8
    """
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for start in range(0, draws, 500):
        z = torch.randn(min(500, draws - start), width, generator=generator)
        total += float(z.abs().amax(dim=1).sum())
    return total / draws


def formula(c_norm: float, var_x: float, trace: float, m_w: float) -> float:
    """The formula's rotated reference for one pole.

    Args:
        c_norm: ``|Cov(x, a)|`` over the layer's units.
        var_x: The pole's variance.
        trace: The sum of the layer's unit variances.
        m_w: ``M_w`` for the layer's width.

    Returns:
        ``KAPPA · M_w · |c| / sqrt(var x · tr Σ)``, or 0 when a variance is 0.

    >>> round(formula(1.0, 1.0, 1.0, 1.0), 4) == round(KAPPA, 4)
    True
    """
    denom = math.sqrt(max(var_x * trace, 0.0))
    return KAPPA * m_w * c_norm / denom if denom > 0 else 0.0


class Sums:
    """Running sums for one layer's poles: ``x``, the raw ``a`` and both rotated forms."""

    def __init__(self, n_units: int, width: int) -> None:
        """Start empty sums.

        Args:
            n_units: How many poles read this layer.
            width: The layer's unit count.
        """
        f64 = {"dtype": torch.float64}
        self.n = 0
        self.sx, self.sxx = torch.zeros(n_units, **f64), torch.zeros(n_units, **f64)
        self.sa, self.saa = torch.zeros(width, **f64), torch.zeros(width, **f64)
        self.sxa = torch.zeros(n_units, width, **f64)
        self.sxp = torch.zeros(n_units, 2 * width, **f64)  # x against the rotated poles
        self.sp, self.spp = torch.zeros(2 * width, **f64), torch.zeros(2 * width, **f64)

    def add(self, x: torch.Tensor, a: torch.Tensor, turn: torch.Tensor) -> None:
        """Count one batch: ``x`` is ``[n, P]``, ``a`` is ``[n, w]``.

        Args:
            x: The poles' strengths.
            a: The layer's raw activations.
            turn: The layer's rotation, ``[w, w]``.
        """
        x, a = x.double(), a.double()
        poles = pole_columns(a @ turn.double())
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sxx += (x * x).sum(0)
        self.sa += a.sum(0)
        self.saa += (a * a).sum(0)
        self.sxa += x.T @ a
        self.sxp += x.T @ poles
        self.sp += poles.sum(0)
        self.spp += (poles * poles).sum(0)

    def result(self) -> list[dict]:
        """Each pole's exact reference and the formula's inputs.

        Returns:
            One dict per pole: ``exact``, ``var_x``, ``c_norm`` and ``trace``.
        """
        n = self.n
        mx, ma, mp = self.sx / n, self.sa / n, self.sp / n
        var_x = self.sxx / n - mx**2
        cov = self.sxa / n - mx[:, None] * ma[None, :]
        var_p = (self.spp / n - mp**2).clamp(min=0)
        cov_p = self.sxp / n - mx[:, None] * mp[None, :]
        denom = (var_x.clamp(min=0)[:, None] * var_p[None, :]).sqrt()
        corr_p = torch.where(denom > 1e-12, cov_p / denom, torch.zeros_like(cov_p))
        trace = float((self.saa / n - ma**2).clamp(min=0).sum())
        return [
            {"exact": round(float(corr_p[i].amax()), 4), "var_x": float(var_x[i]),
             "c_norm": float(cov[i].norm()), "trace": trace}
            for i in range(len(mx))
        ]  # fmt: skip


def _units(rows: list[dict]) -> list[tuple[int, int, str, int]]:
    """Each row's ``(layer, neuron, pole, match layer)`` from its slug and top match.

    Args:
        rows: Rows of ``sister-neurons.jsonl``.

    Returns:
        One tuple per row, in order.
    """
    out = []
    for row in rows:
        _, layer, unit = row["slug"].split("/")
        neuron, pole = unit.split("-")
        out.append((int(layer[1:]), int(neuron[1:]), pole, row["matches"][0]["layer"]))
    return out


@click.command()
@click.option("--source", required=True, help="The model whose poles the rows hold.")
@click.option("--other", required=True, help="The model the rows match them in.")
@click.option("--rows", "rows_path", type=click.Path(exists=True, path_type=Path),
              default=Path("docs/analyses/sister-neurons.jsonl"), show_default=True)  # fmt: skip
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(source, other, rows_path, corpus, out):  # long-function: one linear pass
    """Measure the exact reference and the formula for every row of one model pair.

    Args:
        source: The model whose poles the rows hold.
        other: The model the rows match them in.
        rows_path: The sister rows.
        corpus: The scan corpus the rows read.
        out: Where to write one JSON line per row.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.evidence import read_corpus
    from openinterpretability.harness.hooks import pole_strength

    prefix = source.replace("/", "--") + "/"
    rows = [json.loads(line) for line in rows_path.open()]
    rows = [r for r in rows if r["slug"].startswith(prefix) and r["other"] == other]
    units = _units(rows)
    first = rows[0]
    src = _load_runner(source, "cpu", "float32", first["model_revision"])
    oth = _load_runner(other, "cpu", "float32", first["other_revision"])
    texts = read_corpus(corpus)[0]
    by_layer: dict[int, list[int]] = {}
    for i, unit in enumerate(units):  # each row's index, by its match layer
        by_layer.setdefault(unit[3], []).append(i)
    widths = {layer: oth.mlp_width(layer) for layer in by_layer}
    turns = {layer: rotation(other, layer, widths[layer]) for layer in by_layer}
    sums = {layer: Sums(len(idx), widths[layer]) for layer, idx in by_layer.items()}
    src_layers = {u[0] for u in units}
    for done, (s_acts, o_acts) in enumerate(paired_rows(src, oth, texts, src_layers, by_layer)):
        for layer, idx in by_layer.items():
            x = torch.stack([pole_strength(s_acts[units[i][0]][:, units[i][1]], units[i][2])
                             for i in idx], dim=1)  # fmt: skip
            sums[layer].add(x.cpu(), o_acts[layer].cpu(), turns[layer])
        if done % 20 == 0:
            click.echo(f"batch {done}: {sums[next(iter(sums))].n} positions", err=True)
    m_w = {layer: max_abs_normal(w) for layer, w in widths.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for layer, idx in by_layer.items():
            for i, found in zip(idx, sums[layer].result(), strict=True):
                found["formula"] = round(formula(found["c_norm"], found["var_x"],
                                                 found["trace"], m_w[layer]), 4)  # fmt: skip
                found |= {"slug": rows[i]["slug"], "stored": rows[i]["rotated"],
                          "layer": layer, "width": widths[layer], "m_w": round(m_w[layer], 4),
                          "top_pearson": rows[i]["matches"][0]["pearson"]}  # fmt: skip
                f.write(json.dumps(found) + "\n")
    click.echo(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
