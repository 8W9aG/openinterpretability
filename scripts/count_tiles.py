"""Is a count or position pole one tile of a curve? (papers/count-tiles, #8516).

Michaud et al. (2026) find the character count of a line as a curve in Gemma-2-9B's
residual stream, which about 20 sparse-autoencoder latents tile. This script runs their
recipe on the VERIFIED neuron poles whose explanations track an integer variable. For
each pole it writes texts in which the variable takes the values 1..K. It reads the
residual stream at the input of the pole's MLP norm, at the tokens it measures. Then:

* *centroids*: the mean residual per value, their PCA, and their curvature. Curvature is
  the share of the centroids' variance that a straight line in the value leaves out.
* *cosine power*: the discrete cosine transform of each of the first three centroid
  components along the value. A curve rings: component j has most power at frequency j.
* *tuning*: the pole's mean strength per value, with a 95% bootstrap interval over texts.
  A tile peaks inside the range and falls to half its peak on both sides of the peak.
  A ramp is monotone (Spearman's rho of at least 0.8 in absolute value).
* *plane ablation*: the script uses the half of the texts that did not fit the plane.
  On them, it resets the top-2 centroid plane to its mean at the MLP input. The kept
  share is the tuning variance after the reset over the tuning variance before it. The
  nulls are random rank-2 planes, from the whole space (Gurnee et al., 2025) and from
  the residual's top 20 principal components.

The MLP of a layer reads only its own token, so the reset needs no new forward pass.
The script runs the MLP norm and the MLP on the reset residual. It checks that the clean
residual gives the recorded activations back.

    uv run python scripts/count_tiles.py --corpus ../openinterpretability/corpus.jsonl \\
        --out papers/count-tiles/results.jsonl
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import click
import torch
from count_tiles_texts import POLES, Pole

from openinterpretability.cli import _load_runner
from openinterpretability.harness.hooks import pole_strength

SEED = 0
NULL_PLANES = 200  # random planes in each null
TOP_PCS = 20  # the span of the second null
BOOTSTRAP = 1000  # resamples of texts for each tuning interval
TILE_DROP = 0.5  # a tile falls to this share of its peak on both sides
RAMP_RHO = 0.8  # a ramp's |Spearman rho| between value and mean strength
CURVED = 0.2  # curvature at or above this is a curve
ALPHA = 0.05  # the plane's p-value against a null must be below this

# ---------------------------------------------------------------- measurement


@torch.no_grad()
def read(runner, pole: Pole, texts: list[tuple[str, list]]):
    """The residual at the MLP norm's input, and the pole's strength, at each site.

    Args:
        runner: The loaded model.
        pole: The pole.
        texts: Each text with its sites.
    """
    rows, strengths, values, groups = [], [], [], []
    norm = runner.mlp_norm(pole.layer)
    for t, (text, sites) in enumerate(texts):
        # The MLP norm's input is the residual that the pole's MLP reads. A pre-hook keeps it.
        held: dict[str, torch.Tensor] = {}
        handles = [
            norm.register_forward_pre_hook(lambda _m, a, held=held: held.__setitem__("x", a[0][0])),
        ]
        try:
            acts = runner.layer_activations(text, [pole.layer])[pole.layer][0]
        finally:
            for h in handles:
                h.remove()
        x = held["x"]
        # A site past the model's context is dropped. The group is the text, for the bootstrap.
        for i, v in sites:
            if i < len(acts):
                rows.append(x[i].float().cpu())
                strengths.append(float(pole_strength(acts[i, pole.neuron], pole.pole)))
                values.append(v)
                groups.append(t)
    return torch.stack(rows), torch.tensor(strengths), torch.tensor(values), torch.tensor(groups)


@torch.no_grad()
def strength_of(runner, pole: Pole, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """The pole's strength when the MLP reads residual rows ``x``.

    Args:
        runner: The loaded model.
        pole: The pole.
        x: Residual rows at the MLP norm's input.
        chunk: The rows that one MLP call reads.
    """
    held: dict[str, torch.Tensor] = {}
    hook = runner.down_proj(pole.layer).register_forward_pre_hook(
        lambda _m, a: held.__setitem__("h", a[0])
    )
    out = []
    try:
        dev = runner.device
        dtype = next(runner.model.parameters()).dtype
        for s in range(0, len(x), chunk):
            normed = runner.mlp_norm(pole.layer)(x[s : s + chunk].to(dev, dtype)[None])
            runner.mlp(pole.layer)(normed)
            out.append(pole_strength(held["h"][0, :, pole.neuron], pole.pole).float().cpu())
    finally:
        hook.remove()
    return torch.cat(out)


def centroids(x, values, k):
    """The mean residual row at each value ``0..k-1``.

    Args:
        x: Residual rows at the MLP norm's input.
        values: The value index of each row.
        k: The number of values.
    """
    return torch.stack([x[values == v].mean(0) for v in range(k)])


def pca(c):
    """The centred rows' coordinates, the variance of each component, and the components.

    Args:
        c: The centroids, one row per value.
    """
    z = c.double() - c.double().mean(0)
    u, s, vt = torch.linalg.svd(z, full_matrices=False)
    return u * s, s**2, vt


def curvature(c) -> float:
    """The share of the centroids' variance that a line in the value index leaves out.

    It is read in the centroids' first three principal components, so that noise in the
    other directions does not count as a bend.

    Args:
        c: The centroids, one row per value.
    """
    z = pca(c)[0][:, :3]
    t = torch.arange(len(c), dtype=torch.double)
    t = (t - t.mean()) / t.norm()
    resid = z - torch.outer(t, t @ z)
    return float(resid.pow(2).sum() / z.pow(2).sum())


def cosine_power(coords) -> list[list[float]]:
    """Each component's DCT-II power shares at frequencies 1..K-1 (the mean removed).

    Args:
        coords: The centroids' coordinates in their principal components.
    """
    k = coords.shape[0]
    n = torch.arange(k, dtype=torch.double)
    basis = torch.stack([torch.cos(torch.pi * f * (n + 0.5) / k) for f in range(1, k)])
    out = []
    for j in range(min(3, coords.shape[1])):
        p = (basis @ (coords[:, j] - coords[:, j].mean())) ** 2
        out.append([round(float(v), 4) for v in p / p.sum()])
    return out


def means(strengths, values, k):
    """The mean strength at each value ``0..k-1``.

    Args:
        strengths: The pole's strength at each site.
        values: The value index of each row.
        k: The number of values.
    """
    return torch.stack([strengths[values == v].mean() for v in range(k)])


def bootstrap(strengths, values, groups, k, rng) -> tuple[list[float], list[float]]:
    """The 2.5% and 97.5% quantiles of each value's mean, over resamples of the texts.

    Args:
        strengths: The pole's strength at each site.
        values: The value index of each row.
        groups: The text of each site.
        k: The number of values.
        rng: The seeded generator of the pole.
    """
    ids = sorted(set(groups.tolist()))
    by = {g: (groups == g) for g in ids}
    draws = []
    for _ in range(BOOTSTRAP):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        mask_s, mask_v = [], []
        for g in pick:
            mask_s.append(strengths[by[g]])
            mask_v.append(values[by[g]])
        s, v = torch.cat(mask_s), torch.cat(mask_v)
        nan = torch.tensor(float("nan"))
        draws.append(torch.stack([s[v == j].mean() if (v == j).any() else nan for j in range(k)]))
    d = torch.stack(draws)
    return [round(float(q), 4) for q in d.nanquantile(0.025, 0)], [
        round(float(q), 4) for q in d.nanquantile(0.975, 0)
    ]


def spearman(a, b) -> float:
    """Spearman's rank correlation of ``a`` and ``b``.

    Args:
        a: The first sequence.
        b: The second sequence.
    """
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra @ rb) / (ra.norm() * rb.norm()))


def shape(m) -> str:
    """The tuning curve's shape: ``tile``, ``ramp``, ``flat`` or ``other`` (see the module).

    Args:
        m: The tuning curve: the mean strength at each value.
    """
    p = int(m.argmax())
    peak = float(m[p])
    if peak <= 0:
        return "flat"
    drop = TILE_DROP * peak
    if 0 < p < len(m) - 1 and float(m[:p].min()) <= drop and float(m[p + 1 :].min()) <= drop:
        return "tile"
    if abs(spearman(torch.arange(len(m)).double(), m.double())) >= RAMP_RHO:
        return "ramp"
    return "other"


def reset(x, plane, mu):
    """``x`` with its components in ``plane`` (rows orthonormal) set to those of ``mu``.

    Args:
        x: Residual rows at the MLP norm's input.
        plane: The plane's orthonormal rows.
        mu: The mean residual, which the reset puts in the plane.
    """
    return x - ((x - mu) @ plane.T) @ plane


def random_plane(gen, basis) -> torch.Tensor:
    """A random rank-2 orthonormal plane inside the row span of ``basis``.

    Args:
        gen: The seeded generator of the planes.
        basis: Orthonormal rows whose span holds the plane.
    """
    g = torch.randn(2, basis.shape[0], generator=gen, dtype=torch.double) @ basis
    q, _ = torch.linalg.qr(g.T)
    return q.T.float()


def tuning_variance(strengths, values, k) -> float:
    """The variance of the tuning curve over the values.

    Args:
        strengths: The pole's strength at each site.
        values: The value index of each row.
        k: The number of values.
    """
    return float(means(strengths, values, k).var())


def draw_texts(pole: Pole, rng, corpus, tokenizer, n_texts: int) -> tuple[list, list[int]]:
    """``n_texts`` texts that hold at least one site, and the count of sites at each value.

    Args:
        pole: The pole.
        rng: The seeded generator of the pole.
        corpus: The corpus documents.
        tokenizer: The model's tokenizer.
        n_texts: The number of texts.
    """
    gen_texts = pole.texts(rng, corpus, tokenizer)
    texts, counts = [], [0] * len(pole.values)
    while len(texts) < n_texts:
        text, sites = next(gen_texts)
        if sites:
            texts.append((text, sites))
            for _, v in sites:
                counts[v] += 1
    return texts, counts


def plane_test(runner, pole: Pole, x, v, g, k) -> tuple[float, dict]:
    """The tuning kept after the centroid plane is reset, and each null's summary.

    The plane and the mean come from the even-numbered texts. The reset is tested on the
    odd-numbered texts.

    Args:
        runner: The loaded model.
        pole: The pole.
        x: Residual rows at the MLP norm's input.
        v: The value index of each site.
        g: The text of each site.
        k: The number of values.
    """
    fit, test = (g % 2 == 0), (g % 2 == 1)
    plane = pca(centroids(x[fit], v[fit], k))[2][:2].float()
    mu = x[fit].mean(0)
    xt, vt_ = x[test], v[test]

    def kept(q) -> float:
        """The share of the clean tuning variance left after ``q`` is reset.

        Args:
            q: The plane to reset, as orthonormal rows.
        """
        after = strength_of(runner, pole, reset(xt, q, mu))
        return tuning_variance(after, vt_, k) / clean

    clean = tuning_variance(strength_of(runner, pole, xt), vt_, k)
    kept_plane = kept(plane)
    # Both nulls share one seeded generator. The second null's planes lie in the residual's
    # top components, where a pole's input directions are likely to be.
    gen = torch.Generator().manual_seed(SEED)
    centred = x[fit].double() - x[fit].double().mean(0)
    top = torch.linalg.svd(centred, full_matrices=False)[2][:TOP_PCS]
    nulls = {}
    for name, basis in (("random", torch.eye(x.shape[1], dtype=torch.double)), ("top_pcs", top)):
        kept_t = torch.tensor([kept(random_plane(gen, basis)) for _ in range(NULL_PLANES)])
        nulls[name] = {
            "kept_median": round(float(kept_t.median()), 4),
            "kept_q05": round(float(kept_t.quantile(0.05)), 4),
            "p_value": round((1 + int((kept_t <= kept_plane).sum())) / (1 + NULL_PLANES), 4),
        }
    return kept_plane, nulls


def verdict(tuning: str, curv: float, nulls: dict) -> str:
    """The pre-set verdict from the tuning shape, the curvature and the two nulls.

    Args:
        tuning: The tuning curve's shape.
        curv: The curvature.
        nulls: Each null's summary, with its p-value.
    """
    significant = nulls["top_pcs"]["p_value"] < ALPHA and nulls["random"]["p_value"] < ALPHA
    if tuning == "tile" and curv >= CURVED and significant:
        return "tile of a curve"
    if tuning == "ramp" and significant:
        return "ramp reader"
    if significant:
        return "reads the plane, not a tile"
    return "not read from the plane"


def measure(runner, pole: Pole, n_texts: int, corpus: list[str]) -> dict:
    """Every measure of the module's docstring for one pole, as one row of results.

    Args:
        runner: The loaded model.
        pole: The pole.
        n_texts: The number of texts.
        corpus: The corpus documents.
    """
    rng = random.Random(f"{SEED}:{pole.key}")
    k = len(pole.values)
    texts, counts = draw_texts(pole, rng, corpus, runner.tokenizer, n_texts)
    x, s, v, g = read(runner, pole, texts)
    # The offline MLP must give the recorded strengths back, or the reset test means nothing.
    reproduce = float((strength_of(runner, pole, x) - s).abs().max())
    c = centroids(x, v, k)
    coords, var, _ = pca(c)
    m = means(s, v, k)
    # The bootstrap uses the same seeded generator after the texts, so that a run repeats.
    lo, hi = bootstrap(s, v, g, k, rng)
    kept_plane, nulls = plane_test(runner, pole, x, v, g, k)
    curv, tuning = curvature(c), shape(m)
    return {
        "key": pole.key,
        "model": pole.model,
        "layer": pole.layer,
        "neuron": pole.neuron,
        "pole": pole.pole,
        "variable": pole.variable,
        "values": pole.values,
        "texts": len(texts),
        "sites": len(v),
        "sites_per_value": counts,
        "reproduce_max_abs_error": round(reproduce, 6),
        "centroid_variance_shares": [round(float(q / var.sum()), 4) for q in var[:3]],
        "centroid_coords": [[round(float(q), 4) for q in row[:3]] for row in coords],
        "curvature": round(curv, 4),
        "cosine_power": cosine_power(coords),
        "tuning_mean": [round(float(q), 4) for q in m],
        "tuning_lo": lo,
        "tuning_hi": hi,
        "tuning_shape": tuning,
        "tuning_rho": round(spearman(torch.arange(k).double(), m.double()), 4),
        "plane_kept": round(kept_plane, 4),
        "null_random": nulls["random"],
        "null_top_pcs": nulls["top_pcs"],
        "verdict": verdict(tuning, curv, nulls),
    }


def read_corpus(path: Path) -> list[str]:
    """The text of each line of a JSONL corpus.

    Args:
        path: The corpus file.
    """
    return [json.loads(line)["text"] for line in path.read_text().splitlines() if line.strip()]


@click.command()
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--texts", "n_texts", default=60, show_default=True, help="Texts per pole.")
@click.option("--device", default="cpu", show_default=True)
@click.option("--only", default=None, help="Run the poles whose key holds this string.")
def main(corpus: Path, out: Path, n_texts: int, device: str, only: str | None) -> None:
    """Run the recipe on each pole and write one JSON line per pole.

    Args:
        corpus: The corpus file, for the token-position windows.
        out: The results file to write.
        n_texts: The number of texts.
        device: The device that runs the models.
        only: Run only the poles whose key holds this string.
    """
    torch.manual_seed(SEED)
    docs = read_corpus(corpus)
    digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
    rows, runner, loaded = [], None, None
    # The poles are grouped by model, so each model loads once.
    for pole in POLES:
        if only and only not in pole.key:
            continue
        if loaded != pole.model:
            runner = _load_runner(pole.model, device, "float32")
            loaded = pole.model
        row = measure(runner, pole, n_texts, docs)
        row["corpus_sha256"] = digest
        row["model_revision"] = runner.model_revision
        click.echo(
            f"{pole.key}: {row['verdict']} (shape {row['tuning_shape']}, "
            f"curvature {row['curvature']}, kept {row['plane_kept']}, "
            f"p {row['null_random']['p_value']}/{row['null_top_pcs']['p_value']}, "
            f"err {row['reproduce_max_abs_error']})",
            err=True,
        )
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
