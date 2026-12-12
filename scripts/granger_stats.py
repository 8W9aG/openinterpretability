"""The statistics and the wiring of the Granger study of Pythia-70m's poles (#4588).

``scripts/granger_development.py`` measures the series and runs the analysis with these
functions. They use numpy only. The F-test p-value comes from the regularised incomplete
beta function. The module also has the augmented Dickey–Fuller statistic, Benjamini–Hochberg,
the nulls and the permutation tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

MAX_LAG = 4  # the largest lag order that BIC can choose
FDR = 0.05  # Benjamini–Hochberg's false discovery rate
SEED = 4588
SHIFT_MARGIN = 10  # a circular shift moves the series by at least this many checkpoints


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
        """``v``, with each value nearer to 0 than ``tiny`` set to ``tiny``.

        Args:
            v: Array of values.
        """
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

    The restricted model fits ``effect`` on a constant, its own p lags and the lags of
    ``given``. The unrestricted model also fits it on the cause's p lags. BIC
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
        # The restricted model: a constant, the effect's own lags and the lags of ``given``.
        own = [np.ones((obs, 1)), lagged(effect, p, MAX_LAG)]
        if given is not None:
            own += [lagged(g, p, MAX_LAG) for g in given]
        restricted = np.concatenate(own, axis=1)
        unrestricted = np.concatenate(
            [np.broadcast_to(restricted, (k, *restricted.shape)), lagged(causes, p, MAX_LAG)],
            axis=2,
        )
        # One unrestricted model for each cause, in one batch. A lag order that improves no
        # cause's BIC needs no F-test.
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

    It fits Δx_t = α + γ x_{t-1} + Σ δ_i Δx_{t-i}, i = 1..p, for p in 0..MAX_LAG. It returns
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

    With ``cache``, each finished draw is appended to that JSONL file as it ends. The draws
    that the file already holds for this kind, seed and series are not run again. A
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
        """Record one finished draw, and append it to the cache if there is one.

        Args:
            draw: Index of the draw.
            count: Links that the draw found.
        """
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

    The statistic is the number of links up the layers less the number down them. A link
    points up when its cause is in a lower layer than its effect. Each draw gives the poles'
    layers to the poles in a new order and keeps the links. So a pole with many links stays
    one pole.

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
        """Links up the layers less links down them, with the poles' layers in ``labels``.

        Args:
            labels: Layer of each pole.
        """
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
