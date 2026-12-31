"""What does a VERIFIED verdict mean? Its positive predictive value (issue #3580).

``docs/analyses/verified-ppv.md`` reports the result. The PPV is P(the unit has the feature
that its explanation claims | VERIFIED). It depends on three numbers:

- the sensitivity, P(VERIFIED | real feature), from the injection recovery (#3565).
- the false-positive rate (FPR), P(VERIFIED | no learned feature), from the untrained null (#3202).
- the prevalence, the share of units with a real feature. It is not measured.

So the script gives the PPV as a curve over the prevalence. It also solves each observed
VERIFIED rate for the prevalence that it implies, and gives the PPV there. Each interval
comes from Monte Carlo draws of the sensitivity and the FPR from their Jeffreys Beta
posteriors. The script runs no model.

    uv run python scripts/verified_ppv.py > docs/analyses/verified-ppv.json
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

ANALYSES = Path("docs/analyses")
PREVALENCES = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9)
DRAWS = 100_000
SEED = 3580
# Prediction P1 of the issue: with FPR ≈ 0.10 and sensitivity ≤ 0.8, the PPV is below 0.7
# for each prevalence below 0.2.
P1_SENSITIVITY, P1_FPR, P1_PREVALENCE, P1_PPV = 0.8, 0.10, 0.2, 0.7


def ppv(sens, fpr, prev):
    """P(feature | VERIFIED) by Bayes' rule. The arguments can be numbers or arrays.

    Args:
        sens: The sensitivity, P(VERIFIED | feature).
        fpr: The false-positive rate, P(VERIFIED | no feature).
        prev: The prevalence, the share of units with a feature.
    """
    true_pos = sens * prev
    return true_pos / (true_pos + fpr * (1 - prev))


def implied_prevalence(rate, sens, fpr):
    """The prevalence that gives the VERIFIED rate ``rate``, clipped to [0, 1].

    rate = sens·prev + FPR·(1 − prev), so prev = (rate − FPR) / (sens − FPR). A test with
    sens ≤ FPR tells nothing, and the function gives NaN there.

    Args:
        rate: The observed VERIFIED rate.
        sens: The sensitivity, a number or an array of draws.
        fpr: The false-positive rate, a number or an array of draws.
    """
    sens, fpr = np.asarray(sens, float), np.asarray(fpr, float)
    gap = sens - fpr
    with np.errstate(divide="ignore", invalid="ignore"):
        prev = np.where(gap > 0, (rate - fpr) / gap, np.nan)
    return np.clip(prev, 0.0, 1.0)


def beta_draws(k: int, n: int, rng: np.random.Generator, size: int = DRAWS) -> np.ndarray:
    """Draws from the Jeffreys posterior Beta(k + ½, n − k + ½) of a rate seen k times in n.

    Args:
        k: The number of successes.
        n: The number of trials.
        rng: The random number generator.
        size: The number of draws.
    """
    return rng.beta(k + 0.5, n - k + 0.5, size)


def interval(values: np.ndarray) -> dict[str, float | None]:
    """The median and the 95% interval of the draws, NaN left out. None when every draw is NaN.

    Args:
        values: The draws.
    """
    values = values[~np.isnan(values)]
    if not values.size:
        return {"median": None, "low": None, "high": None}
    low, median, high = np.percentile(values, [2.5, 50, 97.5])
    return {"median": round(float(median), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


def inputs(analyses: Path, ledger: dict) -> dict:
    """The counts that the analysis uses, read from the two analyses and the draw ledger.

    Args:
        analyses: The directory that holds injection-recovery.json and untrained-null.json.
        ledger: The draw ledger's summary, from :func:`ledger_summary`.
    """
    recovery = json.loads((analyses / "injection-recovery.json").read_text())["all"]
    null = json.loads((analyses / "untrained-null.json").read_text())
    explore = ledger["explore_entries"]
    return {
        "sensitivity": {
            "match": [recovery["verified_match"], recovery["units"]],
            "verified": [recovery["verified"], recovery["units"]],
        },
        "fpr": {
            "protocol 0.8": [null["untrained"]["verified"], null["untrained"]["units"]],
            # Protocol 0.9's length baseline (#3525) was made for the two random passes, and the
            # stored rows can't be rescored under it. This bound assumes that both fail.
            "bound": [0, null["untrained"]["units"]],
        },
        "rates": {
            "random draws, all": [ledger["explore_verified"], explore],
            "random draws, finished": [ledger["explore_verified"], ledger["explore_finished"]],
            "untrained null, trained arm": [null["trained"]["verified"], null["trained"]["units"]],
        },
    }


def analyse(counts: dict, seed: int = SEED, draws: int = DRAWS) -> dict:
    """The PPV curve, the implied prevalences and P1, for each form of the sensitivity and FPR.

    The key of each result is "<sensitivity form>, FPR <FPR form>".

    Args:
        counts: The counts, as :func:`inputs` gives them.
        seed: The seed of the draws.
        draws: The number of draws of each rate.
    """
    rng = np.random.default_rng(seed)

    def posterior(forms: dict) -> dict:
        """The draws of each form's rate.

        Args:
            forms: Each form's [successes, trials].
        """
        return {form: beta_draws(k, n, rng, draws) for form, (k, n) in forms.items()}

    # Each form's draws are made once, so every result of one form uses the same draws.
    sens_draws, fpr_draws = posterior(counts["sensitivity"]), posterior(counts["fpr"])
    result: dict = {"inputs": counts, "draws": draws, "seed": seed, "results": {}}
    for sens_form, sens in sens_draws.items():
        for fpr_form, fpr in fpr_draws.items():
            curve = {str(p): interval(ppv(sens, fpr, p)) for p in PREVALENCES}
            observed = {}
            for name, (v, m) in counts["rates"].items():
                # Where the rate is under the FPR, the prevalence is 0 and the PPV is 0.
                prev = implied_prevalence(v / m, sens, fpr)
                observed[name] = {
                    "rate": round(v / m, 4),
                    "prevalence": interval(prev),
                    "ppv": interval(ppv(sens, fpr, prev)),
                    "share_prevalence_zero": round(float(np.mean(prev == 0)), 4),
                }
            key = f"{sens_form}, FPR {fpr_form}"
            result["results"][key] = {"curve": curve, "observed": observed}
    # P1 is a statement about fixed numbers, so it needs no draws.
    p1 = ppv(P1_SENSITIVITY, P1_FPR, np.array([p for p in PREVALENCES if p <= P1_PREVALENCE]))
    result["p1"] = {"max_ppv": round(float(p1.max()), 4), "holds": bool(p1.max() < P1_PPV)}
    return result


def ledger_summary(wiki_dir: Path) -> dict:
    """The draw ledger's summary, as `open-interpretability ledger --json` prints it.

    It adds ``explore_finished``, the number of explore draws with a record.

    Args:
        wiki_dir: The registry's wiki directory, which holds ``ledger/``.
    """
    import openinterpretability.cli  # noqa: F401  (first: the CLI modules import each other in its order)
    from openinterpretability.cli.archive.cli_registry import _ledger_rows
    from openinterpretability.core.records.ledger import load_ledger, resolve, summary

    records, stopped = _ledger_rows(wiki_dir)
    resolved = [(e, *resolve(e, records, stopped)) for e in load_ledger(wiki_dir)]
    finished = sum(e.kind == "explore" and o == "record" for e, o, _ in resolved)
    return {**summary(resolved), "explore_finished": finished}


@click.command()
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--analyses", type=click.Path(path_type=Path), default=ANALYSES)
def main(wiki_dir: Path, analyses: Path) -> None:
    """Print the analysis as JSON.

    Args:
        wiki_dir: The registry's wiki directory, for the draw ledger.
        analyses: The directory of the two analyses that give the counts.
    """
    counts = inputs(analyses, ledger_summary(wiki_dir))
    click.echo(json.dumps(analyse(counts, draws=DRAWS), indent=1))


if __name__ == "__main__":
    main()
