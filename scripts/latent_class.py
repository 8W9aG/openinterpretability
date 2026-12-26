"""Latent class analysis of the probe verdict (issue #9057).

``docs/analyses/latent-class.md`` reports the result. Latent class analysis (Hui & Walter,
1980, *Biometrics* 36) estimates the sensitivity and specificity of several imperfect tests
with no gold standard. It needs the tests on the same units, in two or more populations whose
prevalence differs. The units are the 200 of ``docs/analyses/joint-test-table.jsonl``
(#15706). The populations are trained against untrained, and early against late layers.

Each test is cut to a yes or no at a threshold that is fixed in this file before any fit. The
model has two latent classes (the unit has the feature that its explanation claims, or has
not). Within a class, the tests are independent, except for the groups of tests that
``SPECS`` joins: a group is one test with 2**k outcomes. Each test's rates are the same in
every population. The fit is by EM, and the intervals come from a bootstrap of the units
inside each population. The script runs no model.

    uv run python scripts/latent_class.py > docs/analyses/latent-class.json
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

ANALYSES = Path("docs/analyses")
TABLE = ANALYSES / "joint-test-table.jsonl"
SEED = 9057
BOOTSTRAPS = 500
STARTS = 20
ITERATIONS = 2000
TOLERANCE = 1e-9
# The null-based false-positive rate of a VERIFIED verdict (verified-ppv.md, protocol 0.8):
# 2 of the 20 random-init units of untrained-null.jsonl.
NULL_FPR = (2, 20)
# The tests. Each is a name, a function of a row, and a threshold: the test is positive when
# the value reaches the threshold. Values here are fixed before the fit, and not tuned.
THRESHOLDS = {
    "simulation": 0.6,  # window AUROC of the simulator
    "steering": 0.1,  # lift of the clamped concept rate over the matched control
    "transfer": 0.6,  # detection balanced accuracy on the closest sister pole
    "own_embedding": 0.6,  # AUROC of the embedding score on held-out windows
    "transfer_embedding": 0.6,  # the same on the sister pole
}
# Each spec is a list of groups. A group is a list of tests that the model treats as one test
# (their dependence within a class is free). A group of one test is an independent test.
SPECS: dict[str, list[list[str]]] = {
    "independent": [["probe"], ["simulation"], ["steering"], ["transfer"]],
    "shared judge joined": [["probe"], ["simulation", "transfer"], ["steering"]],
    "judge-free leaning": [["probe"], ["steering"], ["own_embedding", "transfer_embedding"]],
    "probe, steering, own embedding": [["probe"], ["steering"], ["own_embedding"]],
}
POPULATIONS = ("trained early", "trained late", "untrained early", "untrained late")


def test_value(row: dict, test: str) -> float | None:
    """The number that a test is cut from, or None when the row has none.

    Args:
        row: One row of the joint test table.
        test: The test name, a key of ``THRESHOLDS``.
    """
    sources = {
        "simulation": lambda: row["simulation"]["window_auroc"],
        "steering": lambda: row["steering"]["lift_over_control"],
        "transfer": lambda: row["sister_transfer"]["detection_ba"],
        "own_embedding": lambda: row["own_score"]["embedding_auroc"],
        "transfer_embedding": lambda: row["sister_transfer"]["embedding_auroc"],
    }
    return sources[test]()


def binary_tests(rows: list[dict], thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    """Each test as an array of 0 and 1 over the rows. A missing value counts as 0.

    Args:
        rows: The rows of the joint test table.
        thresholds: Each test's threshold.
    """
    tests = {"probe": np.array([int(r["probe"]["verified"]) for r in rows])}
    for name, cut in thresholds.items():
        values = [test_value(r, name) for r in rows]
        tests[name] = np.array([int(v is not None and v >= cut) for v in values])
    return tests


def populations(rows: list[dict]) -> np.ndarray:
    """The population index of each row: arm and layer half, an index of ``POPULATIONS``.

    Args:
        rows: The rows of the joint test table.
    """
    return np.array([POPULATIONS.index(f"{r['arm']} {r['layer_half']}") for r in rows])


def joint_cells(tests: dict[str, np.ndarray], groups: list[list[str]]) -> np.ndarray:
    """The outcome of each group for each unit, as an array of shape (units, groups).

    A group's outcome is its tests read as a binary number.

    Args:
        tests: Each test as an array of 0 and 1.
        groups: The groups of tests.
    """
    columns = [sum(tests[name] << i for i, name in enumerate(g)) for g in groups]
    return np.stack(columns, axis=1)


def fit(codes: np.ndarray, pop: np.ndarray, sizes: list[int], rng: np.random.Generator,
        starts: int = STARTS) -> dict | None:  # fmt: skip
    """Fit the two-class model by EM from several random starts. None when no start works.

    Class 1 is the class with the larger probe-positive rate, which makes the labels fixed.
    Each group's outcome is independent of the others given the class. The result is the
    start with the best log-likelihood.

    Args:
        codes: The outcome of each group for each unit, from :func:`joint_cells`.
        pop: The population index of each unit.
        sizes: The number of outcomes of each group.
        rng: The random number generator for the starts.
        starts: The number of random starts.
    """
    n_pop = len(POPULATIONS)
    best = None
    # EM can end in a local maximum, so the best of several random starts is kept.
    for _ in range(starts):
        prev = rng.uniform(0.2, 0.8, n_pop)
        probs = [rng.dirichlet(np.ones(s), size=2) for s in sizes]
        last = -np.inf
        for _ in range(ITERATIONS):
            lik = np.ones((len(codes), 2))
            for g, p in enumerate(probs):
                lik *= p[:, codes[:, g]].T
            prior = np.stack([1 - prev[pop], prev[pop]], axis=1)
            joint = lik * prior
            total = joint.sum(axis=1, keepdims=True)
            post = joint / total
            loglik = float(np.log(total).sum())
            for k in range(n_pop):
                prev[k] = post[pop == k, 1].mean() if (pop == k).any() else 0.5
            for g, s in enumerate(sizes):
                for c in (0, 1):
                    mass = np.bincount(codes[:, g], weights=post[:, c], minlength=s) + 1e-6
                    probs[g][c] = mass / mass.sum()
            if loglik - last < TOLERANCE:
                break
            last = loglik
        # The probe is group 0. A latent class has no name, so the class where the probe is
        # more often positive is called the feature class.
        if probs[0][1][1] < probs[0][0][1]:
            probs = [p[::-1].copy() for p in probs]
            prev = 1 - prev
        if best is None or loglik > best["loglik"]:
            best = {"loglik": loglik, "prev": prev.copy(), "probs": [p.copy() for p in probs]}
    return best


def rates(fitted: dict, groups: list[list[str]]) -> dict[str, dict[str, float]]:
    """Each test's sensitivity and specificity, and each population's prevalence.

    A test inside a joined group gets its marginal rates in the group.

    Args:
        fitted: The result of :func:`fit`.
        groups: The groups of tests.
    """
    prevalence = dict(zip(POPULATIONS, fitted["prev"].tolist(), strict=True))
    out: dict = {"tests": {}, "prevalence": prevalence}
    for group, p in zip(groups, fitted["probs"], strict=True):
        for i, name in enumerate(group):
            on = np.array([(code >> i) & 1 for code in range(p.shape[1])], bool)
            out["tests"][name] = {
                "sensitivity": float(p[1][on].sum()),
                "specificity": float(p[0][~on].sum()),
            }
    return out


def flat(result: dict) -> dict[str, float]:
    """The numbers of a result as one flat dictionary, for the bootstrap.

    Args:
        result: The output of :func:`rates`.
    """
    out = {f"prevalence {k}": v for k, v in result["prevalence"].items()}
    for name, r in result["tests"].items():
        out[f"{name} sensitivity"], out[f"{name} specificity"] = r["sensitivity"], r["specificity"]
    return out


def analyse_spec(tests: dict, pop: np.ndarray, groups: list[list[str]], seed: int,
                 bootstraps: int = BOOTSTRAPS) -> dict:  # fmt: skip
    """Fit one spec, then bootstrap the units inside each population for the intervals.

    Args:
        tests: Each test as an array of 0 and 1.
        pop: The population index of each unit.
        groups: The groups of tests.
        seed: The seed of the fits and the bootstrap.
        bootstraps: The number of bootstrap fits.
    """
    rng = np.random.default_rng(seed)
    codes = joint_cells(tests, groups)
    sizes = [2 ** len(g) for g in groups]
    point = rates(fit(codes, pop, sizes, rng), groups)
    members = [np.flatnonzero(pop == k) for k in range(len(POPULATIONS))]
    draws: dict[str, list[float]] = {key: [] for key in flat(point)}
    for _ in range(bootstraps):
        pick = np.concatenate([rng.choice(m, len(m)) for m in members if len(m)])
        got = fit(codes[pick], pop[pick], sizes, rng, starts=5)
        for key, value in flat(rates(got, groups)).items():
            draws[key].append(value)
    intervals = {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
                 for k, v in draws.items()}  # fmt: skip
    return {
        "groups": groups,
        "tests": {
            name: {m: {"estimate": round(r[m], 4), "interval": intervals[f"{name} {m}"]}
                   for m in ("sensitivity", "specificity")}
            for name, r in point["tests"].items()
        },
        "prevalence": {
            k: {"estimate": round(v, 4), "interval": intervals[f"prevalence {k}"]}
            for k, v in point["prevalence"].items()
        },
        "bootstraps": bootstraps,
    }  # fmt: skip


def load(path: Path = TABLE) -> list[dict]:
    """The rows of the joint test table.

    Args:
        path: The JSON Lines file.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def p2_comparison(result: dict) -> dict:
    """The probe's specificity from the model, against 1 − the null FPR (prediction P2).

    P2 holds for a spec when the model's specificity is below 1 − FPR. It holds with
    support when the interval also leaves 1 − FPR out.

    Args:
        result: One spec's output of :func:`analyse_spec`.
    """
    fpr = NULL_FPR[0] / NULL_FPR[1]
    spec = result["tests"]["probe"]["specificity"]
    low, high = spec["interval"]
    return {"null_specificity": round(1 - fpr, 4), "latent_specificity": spec["estimate"],
            "interval": spec["interval"], "below_null": spec["estimate"] < 1 - fpr,
            "interval_excludes_null": not low <= 1 - fpr <= high}  # fmt: skip


def analyse(rows: list[dict], seed: int = SEED, bootstraps: int = BOOTSTRAPS,
            thresholds: dict[str, float] | None = None) -> dict:  # fmt: skip
    """Fit every spec at the given thresholds, and compare the probe with the null (P2).

    Args:
        rows: The rows of the joint test table.
        seed: The seed.
        bootstraps: The number of bootstrap fits for each spec.
        thresholds: The thresholds. The default is ``THRESHOLDS``.
    """
    cuts = thresholds or THRESHOLDS
    tests, pop = binary_tests(rows, cuts), populations(rows)
    positives = {name: int(v.sum()) for name, v in tests.items()}
    specs = {}
    for name, groups in SPECS.items():
        specs[name] = analyse_spec(tests, pop, groups, seed, bootstraps)
        specs[name]["p2"] = p2_comparison(specs[name])
    return {"units": len(rows), "thresholds": cuts, "positives": positives,
            "populations": {p: int((pop == i).sum()) for i, p in enumerate(POPULATIONS)},
            "seed": seed, "specs": specs}  # fmt: skip


def to_text(out: dict) -> str:
    """The result as JSON with one line for each top-level key (and for each spec).

    Args:
        out: The result of :func:`analyse`, with the optional ``threshold_sensitivity``.
    """
    lines = []
    for key, value in out.items():
        if key in ("specs", "threshold_sensitivity") and isinstance(value, dict):
            inner = [json.dumps(k) + ": " + json.dumps(v) for k, v in value.items()]
            lines.append(json.dumps(key) + ": {\n    " + ",\n    ".join(inner) + "\n  }")
        else:
            lines.append(json.dumps(key) + ": " + json.dumps(value))
    return "{\n  " + ",\n  ".join(lines) + "\n}"


@click.command()
@click.option("--table", type=click.Path(path_type=Path), default=TABLE, show_default=True)
@click.option("--bootstraps", type=int, default=BOOTSTRAPS, show_default=True)
@click.option("--sensitivity", is_flag=True, help="Also fit at stricter and looser thresholds.")
def main(table: Path, bootstraps: int, sensitivity: bool) -> None:
    """Print the latent class analysis of the joint test table as JSON.

    Args:
        table: The joint test table.
        bootstraps: The number of bootstrap fits for each spec.
        sensitivity: Also fit with every threshold moved by -0.05 and by +0.05, with a fifth
            of the bootstraps.
    """
    rows = load(table)
    out = analyse(rows, bootstraps=bootstraps)
    if sensitivity:
        out["threshold_sensitivity"] = {}
        for shift in (-0.05, 0.05):
            cuts = {k: round(v + shift, 4) for k, v in THRESHOLDS.items()}
            cuts["steering"] = round(THRESHOLDS["steering"] + shift / 2, 4)
            fits = max(bootstraps // 5, 1)
            out["threshold_sensitivity"][f"{shift:+.2f}"] = analyse(rows, 9058, fits, cuts)
    click.echo(to_text(out))


if __name__ == "__main__":
    main()
