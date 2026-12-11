"""Granger causality between Pythia-70m's VERIFIED poles across its training checkpoints (#4588).

Two commands:

* ``measure`` loads Pythia-70m at each evenly spaced checkpoint in :data:`STEPS`. For each
  VERIFIED pole (the selection of ``scripts/neuron_development.py``) it records the mean peak
  activation on the pole's :data:`TOP` top windows at the last step (``top``), and on all the
  windows (``mean``). Each step also gets the mean next-token loss. The rows go to ``--out``
  as they are measured, so a stopped run continues from where it stopped::

      uv run python scripts/granger_development.py measure \\
          --out papers/granger-development/series.jsonl

* ``analyse`` reads those rows and writes the Granger tests, their nulls, the conditioned
  tests and the comparison with the layer order and the wiring::

      uv run python scripts/granger_development.py analyse \\
          --series papers/granger-development/series.jsonl \\
          --out papers/granger-development/results.jsonl

The statistics use numpy only: ordinary least squares, the F-test p-value through the
regularised incomplete beta function, the augmented Dickey–Fuller statistic and
Benjamini–Hochberg.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_development import MODEL, SLUG, verified_records  # noqa: E402

# Pythia saves a checkpoint each 1,000 steps from step 1,000. Granger's lagged regression needs
# equal time steps, so the log-spaced checkpoints before step 1,000 are not used.
STEPS = tuple(range(1000, 143001, 1000))
TOP = 30  # the pole's top windows at the last step, whose mean activation is the main series
MAX_LAG = 4  # the largest lag order that BIC can choose
FDR = 0.05  # Benjamini–Hochberg's false discovery rate
NULL_DRAWS = 100  # draws for each null, on the main series only (19 s per draw at 693 poles)
SEED = 4588
PERMUTATIONS = 5000  # for the layer-order test and the wiring test
SHIFT_MARGIN = 10  # a circular shift moves the series by at least this many checkpoints
SERIES = ("top", "mean")  # the two scalars per pole and step; "top" is the main one


# ── Statistics ──────────────────────────────────────────────────────────────────────────────


def _beta_fraction(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """I_x(a, b) by Lentz's continued fraction, which converges fast for x < (a+1)/(a+b+2).

    Args:
        a: First shape parameter, above 0.
        b: Second shape parameter, above 0.
        x: Points strictly inside (0, 1).
    """
    front = np.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * np.log(x) + b * np.log1p(-x)
    ) / a  # fmt: skip
    tiny = 1e-300

    def floor(v):
        return np.where(np.abs(v) > tiny, v, tiny)

    c = np.ones_like(x)
    d = 1.0 / floor(1.0 - (a + b) * x / (a + 1.0))
    f = d.copy()
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 / floor(1.0 + numerator * d)
            c = floor(1.0 + numerator / c)
            f *= c * d
        if np.all(np.abs(c * d - 1.0) < 1e-14):
            break
    return front * f


def betainc(a: float, b: float, x: np.ndarray | float) -> np.ndarray:
    """The regularised incomplete beta function I_x(a, b), elementwise over ``x``.

    Args:
        a: First shape parameter, above 0.
        b: Second shape parameter, above 0.
        x: Upper limits of the integral, in [0, 1].
    """
    x = np.asarray(x, dtype=float)
    out = np.where(x >= 1.0, 1.0, 0.0)
    inside = (x > 0.0) & (x < 1.0)
    low = inside & (x <= (a + 1.0) / (a + b + 2.0))
    high = inside & ~low
    if low.any():
        out[low] = _beta_fraction(a, b, x[low])
    if high.any():  # the symmetry I_x(a, b) = 1 - I_{1-x}(b, a)
        out[high] = 1.0 - _beta_fraction(b, a, 1.0 - x[high])
    return out


def f_sf(f: np.ndarray | float, df1: int, df2: int) -> np.ndarray:
    """The upper tail P(F > f) of the F distribution, elementwise; 1 where f is not above 0.

    Args:
        f: F statistics.
        df1: Numerator degrees of freedom.
        df2: Denominator degrees of freedom.
    """
    f = np.asarray(f, dtype=float)
    positive = f > 0.0  # False for NaN too
    x = np.where(positive, df2 / (df2 + df1 * np.where(positive, f, 1.0)), 1.0)
    return betainc(df2 / 2.0, df1 / 2.0, x)


def lagged(x: np.ndarray, lags: int, start: int) -> np.ndarray:
    """The lags 1..``lags`` of ``x`` for the targets ``x[start:]``, one column each.

    Args:
        x: Series of shape (n,) or a batch of shape (k, n).
        lags: Number of lags.
        start: Index of the first target; at least ``lags``.
    """
    n = x.shape[-1]
    return np.stack([x[..., start - i : n - i] for i in range(1, lags + 1)], axis=-1)


def rss(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The residual sum of squares of the least-squares fit of ``y`` on ``design``.

    Args:
        design: Design matrix (n, k), or a batch (m, n, k).
        y: Target (n,), the same for each matrix in a batch.
    """
    gram = np.swapaxes(design, -1, -2) @ design
    try:
        beta = np.linalg.solve(gram, (np.swapaxes(design, -1, -2) @ y)[..., None])
    except np.linalg.LinAlgError:  # collinear columns: the least-norm fit has the same RSS
        beta = np.linalg.pinv(design) @ y[..., None]
    resid = y - (design @ beta)[..., 0]
    return (resid**2).sum(axis=-1)


def granger(
    causes: np.ndarray, effect: np.ndarray, given: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Granger F-tests of each series in ``causes`` on ``effect``.

    For each cause it fits ``effect`` on a constant, its own p lags and the lags of ``given``
    (the restricted model), and then also on the cause's p lags (the unrestricted model). BIC
    on the unrestricted model chooses p in 1..MAX_LAG. Every p uses the same targets,
    ``effect[MAX_LAG:]``, so that the BICs compare.

    Args:
        causes: Stationary series of shape (k, n), one row per cause.
        effect: Stationary series of shape (n,).
        given: Series to condition on, shape (c, n), or ``None``.

    Returns:
        The p-value and the chosen lag order of each cause, two arrays of shape (k,).
    """
    k, n = causes.shape
    y = effect[MAX_LAG:]
    obs = n - MAX_LAG
    best_bic = np.full(k, np.inf)
    best_p = np.ones(k)
    best_lag = np.zeros(k, dtype=int)
    for p in range(1, MAX_LAG + 1):
        own = [np.ones((obs, 1)), lagged(effect, p, MAX_LAG)]
        if given is not None:
            own += [lagged(g, p, MAX_LAG) for g in given]
        restricted = np.concatenate(own, axis=1)
        unrestricted = np.concatenate(
            [np.broadcast_to(restricted, (k, *restricted.shape)), lagged(causes, p, MAX_LAG)],
            axis=2,
        )
        width = unrestricted.shape[2]
        rss_u = rss(unrestricted, y)
        bic = obs * np.log(rss_u / obs) + width * math.log(obs)
        better = bic < best_bic
        if not better.any():
            continue
        rss_r = rss(restricted, y)
        df2 = obs - width
        stat = ((rss_r - rss_u) / p) / (rss_u / df2)
        pvalues = f_sf(stat, p, df2)
        best_bic = np.where(better, bic, best_bic)
        best_p = np.where(better, pvalues, best_p)
        best_lag = np.where(better, p, best_lag)
    return best_p, best_lag


def granger_matrix(
    series: np.ndarray, given: list[np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The Granger p-value and lag of every ordered pair of rows of ``series``.

    Args:
        series: Stationary series, shape (m, n).
        given: For each effect row, series to condition on (c, n); or ``None``.

    Returns:
        Two (m, m) arrays, indexed [cause, effect]. The diagonal is NaN and 0.
    """
    m = series.shape[0]
    pvalues = np.full((m, m), np.nan)
    lags = np.zeros((m, m), dtype=int)
    for b in range(m):
        others = np.array([a for a in range(m) if a != b])
        p, lag = granger(series[others], series[b], None if given is None else given[b])
        pvalues[others, b], lags[others, b] = p, lag
    return pvalues, lags


def bh(pvalues: np.ndarray, q: float = FDR) -> np.ndarray:
    """Benjamini–Hochberg discoveries at false discovery rate ``q``; NaN is never one.

    Args:
        pvalues: P-values of any shape.
        q: The false discovery rate.

    Returns:
        A boolean array of the shape of ``pvalues``.
    """
    flat = pvalues.ravel()
    ok = np.flatnonzero(~np.isnan(flat))
    found = np.zeros(flat.shape, dtype=bool)
    if ok.size == 0:
        return found.reshape(pvalues.shape)
    order = ok[np.argsort(flat[ok], kind="stable")]
    passes = flat[order] <= q * np.arange(1, ok.size + 1) / ok.size
    if passes.any():
        found[order[: np.flatnonzero(passes)[-1] + 1]] = True
    return found.reshape(pvalues.shape)


def adf_stat(x: np.ndarray) -> float:
    """The augmented Dickey–Fuller t-statistic of ``x``, with a constant and BIC-chosen lags.

    It fits Δx_t = α + γ x_{t-1} + Σ δ_i Δx_{t-i}, i = 1..p, for p in 0..MAX_LAG, and returns
    the t-statistic of γ at the p with the lowest BIC. A value below :func:`adf_critical`
    rejects a unit root.

    Args:
        x: Series of shape (n,).
    """
    dx = np.diff(x)
    y = dx[MAX_LAG:]
    obs = y.size
    best = (np.inf, math.nan)
    for p in range(MAX_LAG + 1):
        cols = [np.ones(obs), x[MAX_LAG:-1]]
        if p:
            cols += list(lagged(dx, p, MAX_LAG).T)
        design = np.stack(cols, axis=1)
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ beta
        sigma2 = (resid @ resid) / (obs - design.shape[1])
        bic = obs * math.log((resid @ resid) / obs) + design.shape[1] * math.log(obs)
        se = math.sqrt(sigma2 * np.linalg.inv(design.T @ design)[1, 1])
        if bic < best[0]:
            best = (bic, float(beta[1] / se))
    return best[1]


def adf_critical(n: int) -> float:
    """The 5% critical value of the ADF test with a constant, for a series of length ``n``.

    MacKinnon's (2010) response surface, Table 2 (τc, N = 1, 5%): β∞ + β1/n + β2/n² + β3/n³.

    Args:
        n: Length of the series.
    """
    return -2.86154 - 2.8903 / n - 4.234 / n**2 - 40.040 / n**3


def circular_shift(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``x`` rolled by a random offset at least :data:`SHIFT_MARGIN` from either end.

    The shift keeps the series' own autocorrelation and breaks its alignment in time with
    every other series.

    Args:
        x: Series of shape (n,).
        rng: Random generator.
    """
    return np.roll(x, int(rng.integers(SHIFT_MARGIN, x.size - SHIFT_MARGIN + 1)))


def null_draw(series: np.ndarray, kind: str, draw: int, seed: int = SEED) -> int:
    """The number of BH discoveries in one draw of a null.

    Every cause is replaced by a circular shift of itself (``kind="shift"``) or by a random
    permutation of its values (``kind="shuffle"``). The effects stay as they are. Each draw
    has its own generator, seeded by ``(seed, draw)``, so that a draw gives the same count in
    any order and in any process.

    Args:
        series: Stationary series, shape (m, n).
        kind: ``"shift"`` or ``"shuffle"``.
        draw: Index of the draw.
        seed: Seed of the random generators.
    """
    rng = np.random.default_rng([seed, draw])
    m = series.shape[0]
    if kind == "shift":
        fake = np.stack([circular_shift(row, rng) for row in series])
    else:
        fake = np.stack([rng.permutation(row) for row in series])
    pvalues = np.full((m, m), np.nan)
    for b in range(m):
        others = np.array([a for a in range(m) if a != b])
        pvalues[others, b], _ = granger(fake[others], series[b])
    return int(bh(pvalues).sum())


def null_counts(
    series: np.ndarray,
    kind: str,
    draws: int,
    seed: int = SEED,
    cache: Path | None = None,
    jobs: int = 1,
) -> list[int]:
    """The number of BH discoveries in each draw of a null, in the order of the draws.

    With ``cache``, each finished draw is appended to that JSONL file as it ends, and the
    draws that the file already holds for this kind, seed and series are not run again. A
    crash then loses only the draws that were running. A hash of ``series`` names the series
    in the file, so that draws from other data are never used.

    Args:
        series: Stationary series, shape (m, n).
        kind: ``"shift"`` or ``"shuffle"``.
        draws: Number of draws.
        seed: Seed of the random generators.
        cache: JSONL file of finished draws, or None for no cache.
        jobs: Number of processes that run the draws.
    """
    if kind not in ("shift", "shuffle"):
        raise ValueError(f"unknown null {kind!r}: use 'shift' or 'shuffle'")
    data = hashlib.sha256(np.ascontiguousarray(series, dtype=np.float64).tobytes()).hexdigest()
    done = {}
    if cache is not None and cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            if (row["kind"], row["seed"], row["data"]) == (kind, seed, data[:16]):
                done[row["draw"]] = row["count"]

    def keep(draw, count):
        done[draw] = count
        if cache is not None:
            with cache.open("a") as f:
                f.write(json.dumps({"kind": kind, "seed": seed, "data": data[:16],
                                    "draw": draw, "count": count}) + "\n")  # fmt: skip

    todo = [d for d in range(draws) if d not in done]
    if jobs > 1 and len(todo) > 1:  # pragma: no cover - worker processes hide coverage
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(jobs) as pool:
            futures = {pool.submit(null_draw, series, kind, d, seed): d for d in todo}
            for future in as_completed(futures):
                keep(futures[future], future.result())
    else:
        for d in todo:
            keep(d, null_draw(series, kind, d, seed))
    return [done[d] for d in range(draws)]


def zscore(x: np.ndarray) -> np.ndarray:
    """Each row of ``x`` less its mean, over its standard deviation.

    Args:
        x: Array of shape (m, n), with no constant row.
    """
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def mean_of_others(series: np.ndarray) -> list[np.ndarray]:
    """For each row b, the mean of the z-scored rows other than b, shape (1, n).

    The cause is not left out of this mean, because one row in a mean of many moves it little.

    Args:
        series: Stationary series, shape (m, n).
    """
    z = zscore(series)
    total = z.sum(axis=0)
    m = series.shape[0]
    return [((total - z[b]) / (m - 1))[None, :] for b in range(m)]


def permutation_p(linked: np.ndarray, unlinked: np.ndarray, draws: int, seed: int = SEED) -> float:
    """A two-sided permutation p-value for the difference of the two groups' means.

    Args:
        linked: Values of the first group.
        unlinked: Values of the second group.
        draws: Number of permutations.
        seed: Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    both = np.concatenate([linked, unlinked])
    observed = abs(linked.mean() - unlinked.mean())
    hits = 0
    for _ in range(draws):
        rng.shuffle(both)
        hits += abs(both[: linked.size].mean() - both[linked.size :].mean()) >= observed
    return (hits + 1) / (draws + 1)


def order_p(layer: list[int], links: list[tuple[int, int]], draws: int, seed: int = SEED) -> float:
    """A two-sided permutation p-value for the excess of links up the layers over links down.

    The statistic is the number of links whose cause is in a lower layer than its effect, less
    the number whose cause is in a higher layer. Each draw gives the poles' layers to the poles
    in a new order and keeps the links, so a pole with many links stays one pole.

    Args:
        layer: Layer of each pole.
        links: ``(cause, effect)`` index pairs.
        draws: Number of permutations.
        seed: Seed of the random generator.
    """
    rng = np.random.default_rng(seed)
    order = np.array(layer)
    cause, effect = (np.array([pair[k] for pair in links], dtype=int) for k in (0, 1))

    def excess(labels):
        return int(np.sign(labels[effect] - labels[cause]).sum())

    observed = abs(excess(order))
    hits = sum(abs(excess(rng.permutation(order))) >= observed for _ in range(draws))
    return (hits + 1) / (draws + 1)


# ── Pole names and wiring ──────────────────────────────────────────────────────────────────


def pole_parts(slug: str) -> tuple[int, int, int]:
    """The layer, neuron and sign (+1 or -1) of a pole's slug.

    Args:
        slug: A slug such as ``EleutherAI--pythia-70m/L5/N674-positive``.
    """
    _, layer, rest = slug.split("/")
    neuron, side = rest.split("-")
    return int(layer[1:]), int(neuron[1:]), 1 if side == "positive" else -1


def wiring(slugs: list[str], w_in: dict[int, np.ndarray], w_out: dict[int, np.ndarray]) -> dict:
    """The direct-path cosine from each pole's output to each later pole's input.

    For A in an earlier layer than B it is cos(sign_A · w_out_A, sign_B · w_in_B). The layer
    norm between them is ignored.

    Args:
        slugs: Pole slugs.
        w_in: For each layer, the MLP input weights, shape (d_mlp, d_model).
        w_out: For each layer, the MLP output weights, shape (d_model, d_mlp).

    Returns:
        ``{(a, b): cosine}`` by indexes into ``slugs``, for each pair in layer order.
    """
    parts = [pole_parts(s) for s in slugs]
    out = {}
    for a, (la, na, sa) in enumerate(parts):
        writes = sa * w_out[la][:, na]
        for b, (lb, nb, sb) in enumerate(parts):
            if la < lb:
                reads = sb * w_in[lb][nb]
                out[a, b] = float(writes @ reads / np.linalg.norm(writes) / np.linalg.norm(reads))
    return out


# ── Commands ───────────────────────────────────────────────────────────────────────────────


@click.group()
def cli():
    """Granger causality between Pythia-70m's VERIFIED poles across training checkpoints."""


def _done_steps(out: Path) -> set[int]:
    """The steps that ``out`` already has a loss row for.

    Args:
        out: The series file, which may not exist.
    """
    if not out.is_file():
        return set()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    return {r["step"] for r in rows if r["table"] == "loss"}


def _drop_checkpoint(revision: str, keep: set[str]) -> None:
    """Delete ``revision`` of the model from the Hugging Face cache, unless it is in ``keep``.

    Args:
        revision: A revision name such as ``step1000``.
        keep: Revision names that were in the cache before the run.
    """
    from huggingface_hub import scan_cache_dir

    if revision in keep:
        return
    cache = scan_cache_dir()
    hashes = [
        rev.commit_hash
        for repo in cache.repos if repo.repo_id == MODEL
        for rev in repo.revisions if revision in rev.refs
    ]  # fmt: skip
    if hashes:
        cache.delete_revisions(*hashes).execute()


@cli.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option("--windows", default=300, show_default=True, help="Fixed corpus windows.")
@click.option("--window-tokens", default=64, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--step", "steps", multiple=True, type=int, help="Default: each of STEPS.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def measure(wiki_dir, corpus, windows, window_tokens, device, steps, out):  # pragma: no cover
    """Measure each VERIFIED pole's series at each step, and append the rows to ``--out``.

    Args:
        wiki_dir: Root wiki directory containing experiment records.
        corpus: JSONL corpus file used to sample fixed text windows.
        windows: Number of corpus windows to evaluate.
        window_tokens: Token length of each corpus window.
        device: PyTorch device string for model execution.
        steps: Checkpoint steps to measure, or empty for :data:`STEPS`.
        out: JSONL file that the rows are appended to.
    """
    from datetime import UTC, datetime

    from huggingface_hub import scan_cache_dir

    from neuron_development import window_loss
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.explanation_scores import cut_windows
    from openinterpretability.harness.hook_helpers import pole_strength
    from openinterpretability.harness.units import NeuronUnit, peak_strength, submission_unit

    keep = {
        ref for repo in scan_cache_dir().repos if repo.repo_id == MODEL
        for rev in repo.revisions for ref in rev.refs
    }  # fmt: skip
    records = verified_records(wiki_dir)
    steps = tuple(sorted(steps)) or STEPS
    last = steps[-1]
    docs = [json.loads(line)["text"] for line in corpus.read_text().splitlines()[-200:]]
    done = _done_steps(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    units = {}
    for record in records:
        data = {k: v for k, v in record.items() if not k.startswith("_")}
        unit = submission_unit(AuditRecord.model_validate(data).submission)
        if not isinstance(unit, NeuronUnit):
            raise click.ClickException(f"{record['_slug']} is not an MLP neuron pole")
        units[record["_slug"]] = unit

    def peaks(runner, texts):
        """Each pole's peak strength on each window, from one cached pass per window."""
        layers = sorted({u.ident.layer for u in units.values()})
        result = {s: np.zeros(len(texts)) for s in units}
        for w, text in enumerate(texts):
            _, cache = runner.run_with_cache(text, layers)
            for slug, unit in units.items():
                act = cache[unit.ident.layer][0, :, unit.ident.neuron_idx]
                strength = pole_strength(act, unit.ident.pole)[int(unit.skip_first) :]
                result[slug][w] = float(strength.max()) if strength.numel() else 0.0
        return result

    final = _load_runner(MODEL, device, "float32", f"step{last}")
    texts = cut_windows(final, docs, window_tokens)[:windows]
    final_peaks = peaks(final, texts)
    for slug in list(units)[:: max(1, len(units) // 5)]:  # the fast path against the review's
        unit = units[slug]
        slow = [peak_strength(final, unit, t) or 0.0 for t in texts[:20]]
        if not np.allclose(slow, final_peaks[slug][:20], atol=1e-4):
            raise click.ClickException(f"{slug}: the cached peaks differ from peak_strength")
    top = {s: np.argsort(-p, kind="stable")[:TOP] for s, p in final_peaks.items()}
    if not done:
        head = [
            {"table": "selection", "date": f"{datetime.now(UTC):%Y-%m-%d}",
             "poles": len(records), "windows": len(texts), "steps": list(steps), "top": TOP},
            *({"table": "top", "slug": s, "windows": [int(i) for i in t]}
              for s, t in top.items()),
        ]  # fmt: skip
        out.write_text("".join(json.dumps(r) + "\n" for r in head))
    del final
    click.echo(f"{len(records)} poles, {len(texts)} windows, {len(steps) - len(done)} steps to go")

    for step in steps:
        if step in done:
            continue
        runner = _load_runner(MODEL, device, "float32", f"step{step}")
        got = peaks(runner, texts)
        rows = [
            {"table": "pole", "slug": s, "step": step,
             "top": round(float(p[top[s]].mean()), 6), "mean": round(float(p.mean()), 6)}
            for s, p in got.items()
        ]  # fmt: skip
        rows.append({"table": "loss", "step": step, "loss": round(window_loss(runner, texts), 6)})
        with out.open("a") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in rows))
        del runner
        _drop_checkpoint(f"step{step}", keep)
        click.echo(f"step {step}: loss {rows[-1]['loss']:.4f}")


def load_series(
    path: Path, kind: str = "top", start: int = 0
) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """The poles, steps, series and loss in a ``measure`` file.

    Args:
        path: The file that ``measure`` wrote.
        kind: Which series, one of :data:`SERIES`.
        start: The first step to keep. The steps before it are left out.

    Returns:
        The slugs, the steps, the series (poles × steps) and the loss at each step.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = sorted({r["step"] for r in rows if r["table"] == "loss" and r["step"] >= start})
    slugs = [r["slug"] for r in rows if r["table"] == "top"]
    value = {(r["slug"], r["step"]): r[kind] for r in rows if r["table"] == "pole"}
    loss = {r["step"]: r["loss"] for r in rows if r["table"] == "loss"}
    series = np.array([[value[s, t] for t in steps] for s in slugs])
    return slugs, steps, series, np.array([loss[t] for t in steps])


def analyse_series(
    slugs: list[str],
    series: np.ndarray,
    loss: np.ndarray,
    draws: int,
    cache: Path | None = None,
    jobs: int = 1,
) -> tuple[list[dict], dict]:
    """The Granger rows for one kind of series, and the tested arrays for later use.

    Args:
        slugs: Pole slugs, one per row of ``series``.
        series: Levels, poles × steps.
        loss: Loss at each step.
        draws: Draws for each null; 0 for none.
        cache: JSONL file of finished null draws; see :func:`null_counts`.
        jobs: Number of processes that run the null draws.

    Returns:
        The summary rows, and a dict with the kept slugs, the p-values and the discoveries.
    """
    diff = np.diff(series, axis=1)
    keep = [i for i in range(len(slugs)) if diff[i].std() > 0]
    dropped = [slugs[i] for i in range(len(slugs)) if i not in keep]
    slugs = [slugs[i] for i in keep]
    diff, levels = diff[keep], series[keep]
    n = diff.shape[1]
    crit = adf_critical(n)
    adf_diff = [adf_stat(row) for row in diff]
    adf_level = [adf_stat(row) for row in levels]
    d_loss = np.diff(loss)
    adf_loss = adf_stat(d_loss)

    pvalues, lags = granger_matrix(diff)
    found = bh(pvalues)
    by_loss, _ = granger_matrix(diff, [d_loss[None, :]] * len(slugs))
    by_mean, _ = granger_matrix(diff, mean_of_others(diff))
    both = [np.concatenate([d_loss[None, :], g]) for g in mean_of_others(diff)]
    by_both, _ = granger_matrix(diff, both)
    pairs = len(slugs) * (len(slugs) - 1)
    rows = [
        {"table": "stationarity", "poles": len(slugs), "dropped": dropped, "points": n,
         "critical": round(crit, 4),
         "levels_stationary": int(sum(a < crit for a in adf_level)),
         "diffs_stationary": int(sum(a < crit for a in adf_diff)),
         "loss_diff_stat": round(adf_loss, 4)},
        {"table": "granger", "pairs": pairs, "fdr": FDR, "max_lag": MAX_LAG,
         "raw_05": int((pvalues < 0.05).sum()), "links": int(found.sum()),
         "lags": {str(p): int(((lags == p) & found).sum()) for p in range(1, MAX_LAG + 1)},
         "given_loss": int(bh(by_loss).sum()), "given_mean": int(bh(by_mean).sum()),
         "given_both": int(bh(by_both).sum()),
         "kept_given_both": int((bh(by_both) & found).sum())},
    ]  # fmt: skip
    for kind in ("shift", "shuffle") if draws else ():
        counts = null_counts(diff, kind, draws, cache=cache, jobs=jobs)
        rows.append({
            "table": "null", "kind": kind, "draws": draws, "observed": int(found.sum()),
            "mean": round(float(np.mean(counts)), 3), "p95": float(np.percentile(counts, 95)),
            "max": int(max(counts)),
            "p_value": round((sum(c >= found.sum() for c in counts) + 1) / (draws + 1), 4),
            "counts": counts,
        })  # fmt: skip
    return rows, {"slugs": slugs, "pvalues": pvalues, "found": found, "lags": lags,
                  "by_both": by_both, "kept": bh(by_both)}  # fmt: skip


def structure_rows(tested: dict, cos: dict, draws: int, key: str = "found") -> list[dict]:
    """The layer order and the wiring of the links, against all the pairs.

    ``by_layer[i][j]`` is ``[pairs, links]`` for the causes in layer i and the effects in
    layer j.

    Args:
        tested: The dict that :func:`analyse_series` returns.
        cos: Direct-path cosines from :func:`wiring`, by index into ``tested["slugs"]``.
        draws: Permutations for the order test and the wiring test.
        key: ``"found"`` for the links of the plain test, or ``"kept"`` for the links that
            the test conditioned on the loss and on the other poles finds.
    """
    slugs, found = tested["slugs"], tested[key]
    layer = [pole_parts(s)[0] for s in slugs]
    m = len(slugs)
    cells = [(a, b) for a in range(m) for b in range(m) if a != b]
    def share(pairs):  # noqa: E306 - the share of ``pairs`` in each layer order
        up = sum(layer[a] < layer[b] for a, b in pairs)
        down = sum(layer[a] > layer[b] for a, b in pairs)
        return {"up": up, "down": down, "same": len(pairs) - up - down}
    links = [(a, b) for a, b in cells if found[a, b]]
    linked = np.array([abs(c) for (a, b), c in cos.items() if found[a, b]])
    unlinked = np.array([abs(c) for (a, b), c in cos.items() if not found[a, b]])
    depth = max(layer) + 1
    by_layer = [[[0, 0] for _ in range(depth)] for _ in range(depth)]  # [cause][effect]
    for a, b in cells:
        by_layer[layer[a]][layer[b]][0] += 1
        by_layer[layer[a]][layer[b]][1] += int(found[a, b])
    row = {"table": "structure", "links_from": key, "all": share(cells),
           "links": share(links), "order_p": round(order_p(layer, links, draws), 4),
           "by_layer": by_layer, "wired_pairs": len(cos),
           "wired_links": int(linked.size)}  # fmt: skip
    if linked.size and unlinked.size:
        row |= {"cos_linked": round(float(linked.mean()), 4),
                "cos_unlinked": round(float(unlinked.mean()), 4),
                "cos_p": round(permutation_p(linked, unlinked, draws), 4)}  # fmt: skip
    return [row]


def link_rows(tested: dict, cos: dict) -> list[dict]:
    """One row per BH link, with its p-value, lag, wiring and the conditioned p-value.

    Args:
        tested: The dict that :func:`analyse_series` returns.
        cos: Direct-path cosines from :func:`wiring`.
    """
    slugs, p = tested["slugs"], tested["pvalues"]
    kept = bh(tested["by_both"])
    rows = []
    for a, b in zip(*np.nonzero(tested["found"]), strict=True):
        rows.append({
            "table": "link", "cause": slugs[a], "effect": slugs[b],
            "p": float(f"{p[a, b]:.3e}"), "lag": int(tested["lags"][a, b]),
            "p_given_both": float(f"{tested['by_both'][a, b]:.3e}"),
            "kept_given_both": bool(kept[a, b]),
            "cos": None if (a, b) not in cos else round(cos[a, b], 4),
        })  # fmt: skip
    return sorted(rows, key=lambda r: r["p"])


@cli.command()
@click.option("--series", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--draws", default=NULL_DRAWS, show_default=True, help="Draws for each null.")
@click.option("--no-wiring", is_flag=True, help="Skip the wiring, which loads the model.")
@click.option("--from-step", default=0, show_default=True,
              help="Leave out the steps before this one, such as the steps before the loss settles.")
@click.option("--permutations", default=PERMUTATIONS, show_default=True,
              help="Permutations for the layer-order test and the wiring test.")
@click.option("--jobs", default=1, show_default=True, help="Processes for the null draws.")
def analyse(series, out, draws, no_wiring, from_step, permutations, jobs):  # pragma: no cover
    """Write the Granger tests, the nulls and the structure of the links to ``--out``.

    Args:
        series: The file that ``measure`` wrote.
        out: JSONL file path to write the result rows to.
        draws: Draws for each null.
        no_wiring: Skip the comparison with the wiring.
        from_step: First step to keep.
        permutations: Permutations for the layer-order test and the wiring test.
        jobs: Processes for the null draws. The finished draws go to ``<out>.draws.jsonl``,
            so that a run that stops can start again where it stopped.
    """
    cache = out.with_suffix(".draws.jsonl")
    rows = []
    tested = {}
    for kind in SERIES:
        slugs, steps, values, loss = load_series(series, kind, from_step)
        got, tested[kind] = analyse_series(
            slugs, values, loss, draws if kind == "top" else 0, cache, jobs
        )
        rows += [{"series": kind, **r} for r in got]
        click.echo(f"{kind}: {got[1]['links']} links of {got[1]['pairs']} pairs")
    rows.insert(0, {"table": "setup", "steps": [steps[0], steps[-1], len(steps)],
                    "draws": draws, "permutations": permutations, "seed": SEED,
                    "top": TOP})  # fmt: skip
    rows += [{"table": "series", "step": t, "loss": float(x)} for t, x in zip(steps, loss)]
    main = tested["top"]
    cos = {}
    if not no_wiring:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=f"step{steps[-1]}")
        layers = model.gpt_neox.layers
        w_in = {i: l.mlp.dense_h_to_4h.weight.detach().numpy() for i, l in enumerate(layers)}
        w_out = {i: l.mlp.dense_4h_to_h.weight.detach().numpy() for i, l in enumerate(layers)}
        cos = wiring(main["slugs"], w_in, w_out)
        for key in ("found", "kept"):
            rows += [{"series": "top", **r} for r in structure_rows(main, cos, permutations, key)]
    rows += [{"series": "top", **r} for r in link_rows(main, cos)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    cli()
