"""Are a transcoder's latents mixes of two to four neurons? (issue #8708).

:mod:`neuron_features` scores each latent against its best single neuron pole. Shabalin and
Piotrowski (arXiv 2610.24521) also say that a transcoder often mixes two to four neurons
into one feature. This script measures that.

Each neuron pole gives two atoms, oriented as :mod:`neuron_features` orients them:

* a read atom: the input channel (``gate`` or ``up``) with the larger oriented cosine to
  the latent's read. So the k = 1 fit is the single-neuron score of :mod:`neuron_features`,
  floored at 0.
* a write atom: the pole's signed down-projection column.

On one side, a set of poles fits a latent by a cosine. It is the cosine between the
latent's vector and its projection onto the cone of the set's atoms. This is the
non-negative least-squares fit. A
non-negative coefficient means that each pole pushes the latent the same way. The fit of
the set is the smaller of its read fit and its write fit, with one set for both sides.

The search is greedy. It starts from the latent's :data:`POOL` best poles by single score,
with at most one pole of each neuron. At each step it adds the pole that gives the best
fit. So the fit at each k is a lower bound on the best set's fit. The null is
:data:`NULL_DRAWS` random read and write pairs for each layer, through the same search.

    uv run python scripts/neuron_mixes.py --out docs/analyses/neuron-mixes-qwen.jsonl
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_features import POLES, load_runner, orientation, vectors  # noqa: E402
from pole_features import studied  # noqa: E402

from openinterpretability.harness.dictionaries import DICTIONARIES, load_spec  # noqa: E402
from openinterpretability.harness.readouts.crossref import _unit  # noqa: E402

DICTIONARY = "qwen2.5-0.5b-transcoders"
MAX_K = 4  # the paper's "two to four neurons"
POOL = 64  # the poles that the greedy search may choose from, for each latent
THRESHOLDS = (0.6, 0.7, 0.9)
LINE = 0.7  # the paper's threshold for a neuron feature
NULL_DRAWS = 4096
CHUNK = 256
RIDGE = 1e-6  # keeps the Gram matrix of near-parallel atoms invertible
FEASIBLE = -1e-6  # a coefficient at or above this counts as non-negative


def cone_fit(gram: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The cosine between a unit vector and its projection onto the cone of some atoms.

    The projection onto a cone is a least-squares projection onto the span of one subset
    of the atoms. Of the subsets whose coefficients are all non-negative, it is the one
    with the best fit. With at most :data:`MAX_K` atoms there are at most 15 subsets, so the
    function tries each one.

    Args:
        gram: The atoms' Gram matrix, ``[..., m, m]``.
        b: Each atom's dot product with the unit vector, ``[..., m]``.

    Returns:
        The fit, ``[...]``, from 0 to 1.
    """
    m = b.shape[-1]
    eye = torch.eye(m, dtype=b.dtype, device=b.device)
    best = torch.zeros(b.shape[:-1], dtype=b.dtype, device=b.device)
    for size in range(1, m + 1):
        for support in itertools.combinations(range(m), size):
            on = torch.zeros(m, dtype=b.dtype, device=b.device)
            on[list(support)] = 1.0
            mask = on[:, None] * on[None, :]
            g = gram * mask + eye * (1 - on)[:, None] + eye * RIDGE
            x = torch.linalg.solve(g, (b * on).unsqueeze(-1)).squeeze(-1)
            feasible = (x >= FEASIBLE).all(-1)
            fit = (b * on * x).sum(-1).clamp(0.0, 1.0)
            best = torch.where(feasible, torch.maximum(best, fit), best)
    return best.sqrt()


def pole_atoms(reads, writes, n_in: dict, n_out):
    """Each latent's single score toward each pole, and the channel of its read atom.

    Poles are indexed ``pole * width + neuron``, with ``POLES[pole]``.

    Args:
        reads: The latents' unit reads, ``[n, d]``.
        writes: The latents' unit writes, ``[n, d]``.
        n_in: Each input channel's unit neuron reads, ``[width, d]``.
        n_out: The neurons' unit writes, ``[width, d]``.

    Returns:
        The single scores ``[n, 2 * width]`` and the read channels' indices into ``n_in``,
        ``[n, 2 * width]``.
    """
    by_channel = []
    for c, rows in n_in.items():
        cos = reads @ rows.T
        by_channel.append(torch.cat([orientation(c, p) * cos for p in POLES], -1))
    read, channel = torch.stack(by_channel).max(0)
    w = writes @ n_out.T
    write = torch.cat([orientation("out", p) * w for p in POLES], -1)
    return torch.minimum(read, write), channel


def greedy(reads, writes, n_in: dict, n_out, max_k: int = MAX_K, pool: int = POOL):
    """The greedy best set of 1 to ``max_k`` poles for each latent, and its fit at each k.

    Args:
        reads: The latents' unit reads, ``[n, d]``.
        writes: The latents' unit writes, ``[n, d]``.
        n_in: Each input channel's unit neuron reads, ``[width, d]``.
        n_out: The neurons' unit writes, ``[width, d]``.
        max_k: The largest set.
        pool: The poles that the search may choose from, for each latent.

    Returns:
        The fits ``[n, max_k]`` and the chosen poles ``[n, max_k]``, in the order chosen.
    """
    width = n_out.shape[0]
    channels = torch.stack(list(n_in.values()))  # [c, width, d]
    names = list(n_in)
    signs = {name: torch.tensor([orientation(name, p) for p in POLES]) for name in names}
    read_sign = torch.stack([signs[name] for name in names]).to(reads)  # [c, 2]
    write_sign = torch.tensor([orientation("out", p) for p in POLES]).to(reads)
    single, channel = pole_atoms(reads, writes, n_in, n_out)
    pool = min(pool, single.shape[1])
    cand = single.topk(pool, dim=-1).indices  # [n, pool]
    neuron, pole = cand % width, cand // width
    ch = channel.gather(1, cand)
    read_atoms = channels[ch, neuron] * read_sign[ch, pole].unsqueeze(-1)  # [n, pool, d]
    write_atoms = n_out[neuron] * write_sign[pole].unsqueeze(-1)
    sides = []
    for atoms, x in ((read_atoms, reads), (write_atoms, writes)):
        sides.append((atoms @ atoms.transpose(1, 2), (atoms @ x.unsqueeze(-1)).squeeze(-1)))
    n = reads.shape[0]
    rows = torch.arange(n, device=reads.device)
    chosen = torch.empty(n, 0, dtype=torch.long, device=reads.device)
    fits, picks = [], []
    for _ in range(min(max_k, pool)):
        sets = torch.cat([chosen.unsqueeze(1).expand(n, pool, -1),
                          torch.arange(pool, device=reads.device)[:, None].expand(n, pool, 1)],
                         -1)  # fmt: skip
        fit = None
        for gram, b in sides:
            idx = sets.reshape(n, -1)
            g = gram[rows[:, None, None, None], sets.unsqueeze(-1), sets.unsqueeze(-2)]
            side = cone_fit(g, b.gather(1, idx).reshape(sets.shape))
            fit = side if fit is None else torch.minimum(fit, side)
        taken = (neuron.unsqueeze(1) == neuron.gather(1, chosen).unsqueeze(-1)).any(1)
        fit = fit.masked_fill(taken, -1.0)
        top = fit.max(-1)
        chosen = torch.cat([chosen, top.indices.unsqueeze(-1)], -1)
        fits.append(top.values)
        picks.append(cand.gather(1, top.indices.unsqueeze(-1)).squeeze(-1))
    return torch.stack(fits, -1), torch.stack(picks, -1)


def batched(reads, writes, n_in: dict, n_out, device):
    """:func:`greedy` over chunks of :data:`CHUNK` latents, on ``device``. Returns CPU tensors.

    Args:
        reads: The latents' unit reads, ``[n, d]``.
        writes: The latents' unit writes, ``[n, d]``.
        n_in: Each input channel's unit neuron reads, ``[width, d]``.
        n_out: The neurons' unit writes, ``[width, d]``.
        device: Where to compute.
    """
    n_in = {c: v.to(device) for c, v in n_in.items()}
    n_out = n_out.to(device)
    fits, picks = [], []
    for start in range(0, reads.shape[0], CHUNK):
        f, p = greedy(reads[start : start + CHUNK].to(device),
                      writes[start : start + CHUNK].to(device), n_in, n_out)  # fmt: skip
        fits.append(f.cpu())
        picks.append(p.cpu())
    return torch.cat(fits), torch.cat(picks)


def null(n_in: dict, n_out, d: int, centre: bool, seed: int, device):
    """The fits of :data:`NULL_DRAWS` random read and write pairs, ``[draws, MAX_K]``.

    Args:
        n_in: Each input channel's unit neuron reads.
        n_out: The neurons' unit writes.
        d: The model's width.
        centre: Centre the random reads, as LayerNorm centres a latent's read.
        seed: The random generator's seed.
        device: Where to compute.
    """
    g = torch.Generator().manual_seed(seed)
    r, w = (torch.randn(NULL_DRAWS, d, generator=g) for _ in range(2))
    if centre:
        r = r - r.mean(-1, keepdim=True)
    return batched(_unit(r), _unit(w), n_in, n_out, device)[0]


def layer_row(layer: int, fits, picks, null_fits, verified: set[int]) -> dict:
    """The layer's row: for each k, the shares at each threshold, and the null's.

    Args:
        layer: The layer.
        fits: The latents' fits, ``[n, MAX_K]``.
        picks: The latents' chosen poles, ``[n, MAX_K]``, indexed as in :func:`pole_atoms`.
        null_fits: The null's fits, ``[draws, MAX_K]``.
        verified: The layer's VERIFIED poles, indexed as in :func:`pole_atoms`.
    """
    row = {"kind": "layer", "layer": layer, "latents": fits.shape[0]}
    known = torch.tensor(sorted(verified), dtype=torch.long)
    for k in range(1, fits.shape[1] + 1):
        f = fits[:, k - 1]
        has = torch.isin(picks[:, :k], known).any(-1)
        row[f"k{k}"] = {
            "median": round(float(f.median()), 4),
            **{f"share_{t}": round(float((f >= t).float().mean()), 4) for t in THRESHOLDS},
            "with_verified_share_0.7": round(float(((f >= LINE) & has).float().mean()), 4),
            "with_verified_0.7": int(((f >= LINE) & has).sum()),
            "null_share_0.7": round(float((null_fits[:, k - 1] >= LINE).float().mean()), 4),
            "null_99": round(float(null_fits[:, k - 1].quantile(0.99)), 4),
        }  # fmt: skip
    return row


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--dictionary", "name", default=DICTIONARY, show_default=True,
              type=click.Choice(sorted(DICTIONARIES)), help="The transcoder preset.")  # fmt: skip
def main(out: Path, name: str) -> None:
    """Fit every latent of each layer with 1 to MAX_K poles, and write a row for each layer.

    Args:
        out: The JSON Lines file to write.
        name: The dictionary preset.
    """
    spec = DICTIONARIES[name]
    runner = load_runner(spec.model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    poles = studied(spec.model_name)
    rows = []
    for layer in spec.layers:
        d = load_spec(spec, layer, runner.device)
        with torch.no_grad():
            reads, writes, n_in, n_out = vectors(runner, spec, layer, d)
            width = n_out.shape[0]
            verified = {POLES.index(p) * width + n for (lay, n, p), st in poles.items()
                        if lay == layer and st.verified}  # fmt: skip
            fits, picks = batched(reads, writes, n_in, n_out, device)
            centre = isinstance(runner.mlp_norm(layer), torch.nn.LayerNorm)
            null_fits = null(n_in, n_out, n_out.shape[1], centre, 8708 + layer, device)
        rows.append(layer_row(layer, fits, picks, null_fits, verified))
        click.echo(json.dumps(rows[-1]), err=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
