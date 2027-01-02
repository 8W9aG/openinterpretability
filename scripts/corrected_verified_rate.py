"""Each model's random-arm verified rate, divided by completeness at real strengths (#9046).

Completeness is the share of synthetic units that the pipeline VERIFIES when their
strengths come from real poles (``injection-recovery-real-strengths*.json``). The
random-arm rate is the share of a model's random explore draws that reached VERIFIED
(from the draw ledger). The corrected rate is the second divided by the first. Both
terms are drawn from Jeffreys posteriors, Beta(k + 1/2, n - k + 1/2), so the interval
holds the uncertainty of both. The script runs no model.

Usage:
    uv run python scripts/corrected_verified_rate.py > docs/analyses/corrected-verified-rate.json
"""

import json
import re
from pathlib import Path

import click
import numpy as np

ANALYSES = Path("docs/analyses")
DRAWS = 100_000
SEED = 9046
# The model of each injection-recovery run at real strengths, and the file of its result.
RUNS = {
    "openai-community/gpt2": "injection-recovery-real-strengths.json",
    "EleutherAI/pythia-70m": "injection-recovery-real-strengths-pythia-70m.json",
    "Qwen/Qwen2.5-0.5B": "injection-recovery-real-strengths-qwen2.5-0.5b.json",
}


def is_random(audit: str | None) -> bool:
    """Return True if a ledger entry's audit options draw the pole at random.

    Args:
        audit: The ``audit`` field of a draw entry. Without ``--selection`` the draw is random.

    Examples:
        >>> is_random("--model m --layer 1 --neuron 2")
        True
        >>> is_random("--model m --selection attribution")
        False
    """
    found = re.search(r"--selection (\w+)", audit or "")
    return found is None or found.group(1) == "random"


def beta_draws(k: int, n: int, rng: np.random.Generator, size: int) -> np.ndarray:
    """Draws from the Jeffreys posterior of a rate seen k times in n.

    Args:
        k: The number of successes.
        n: The number of trials.
        rng: The random number generator.
        size: The number of draws.
    """
    return rng.beta(k + 0.5, n - k + 0.5, size)


def interval(values: np.ndarray) -> dict[str, float]:
    """The median and the 95% interval of the draws.

    Args:
        values: The draws.
    """
    low, median, high = np.percentile(values, [2.5, 50, 97.5])
    return {
        "median": round(float(median), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


def correct(
    verified: int,
    drawn: int,
    complete: int,
    units: int,
    rng: np.random.Generator,
    draws: int = DRAWS,
) -> dict:
    """The corrected rate of one model, with the uncertainty from both terms.

    Args:
        verified: Random draws that reached VERIFIED.
        drawn: Random draws with a record.
        complete: Synthetic units that reached VERIFIED at real strengths.
        units: Synthetic units run.
        rng: The random number generator.
        draws: The number of posterior draws of each term.

    Examples:
        >>> r = correct(10, 100, 10, 10, np.random.default_rng(1), draws=1000)
        >>> r["observed"], r["completeness"]["rate"], r["corrected"]["median"] > 0.05
        (0.1, 1.0, True)
    """
    rate = beta_draws(verified, drawn, rng, draws)
    comp = beta_draws(complete, units, rng, draws)
    ratio = rate / comp
    return {
        "random_arm": {"verified": verified, "finished": drawn},
        "observed": round(verified / drawn, 4),
        "observed_interval": interval(rate),
        "completeness": {
            "verified": complete,
            "units": units,
            "rate": round(complete / units, 4),
            "interval": interval(comp),
        },  # fmt: skip
        "corrected": interval(ratio),
        "share_above_one": round(float(np.mean(ratio > 1)), 4),
    }


def random_counts(wiki_dir: Path) -> dict[str, list[int]]:
    """Each model's random explore draws with a record, and how many are VERIFIED.

    Args:
        wiki_dir: The registry's wiki directory, which holds ``ledger/``.
    """
    import openinterpretability.cli  # noqa: F401  (first: the CLI modules import each other in its order)
    from openinterpretability.cli.archive.cli_registry import _ledger_rows
    from openinterpretability.core.records.ledger import load_ledger, resolve

    records, stopped = _ledger_rows(wiki_dir)
    counts: dict[str, list[int]] = {}
    for entry in load_ledger(wiki_dir):
        if entry.kind != "explore" or not is_random(entry.audit):
            continue
        outcome, status = resolve(entry, records, stopped)
        if outcome == "record":
            row = counts.setdefault(entry.model, [0, 0])
            row[0] += status == "VERIFIED"
            row[1] += 1
    return counts


def analyse(
    counts: dict[str, list[int]], analyses: Path, seed: int = SEED, draws: int = DRAWS
) -> dict:
    """The corrected rate of each model that has both terms.

    Args:
        counts: Each model's [VERIFIED, finished] random draws.
        analyses: The directory of the injection-recovery results.
        seed: The seed of the draws.
        draws: The number of posterior draws of each term.
    """
    rng = np.random.default_rng(seed)
    out: dict = {"draws": draws, "seed": seed, "models": {}, "no_completeness": {}}
    for model, (verified, drawn) in sorted(counts.items()):
        path = analyses / RUNS.get(model, "")
        if model not in RUNS or not path.exists():
            out["no_completeness"][model] = {"verified": verified, "finished": drawn}
            continue
        recovery = json.loads(path.read_text())["all"]
        out["models"][model] = correct(
            verified, drawn, recovery["verified"], recovery["units"], rng, draws
        )
    return out


@click.command()
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--analyses", type=click.Path(path_type=Path), default=ANALYSES)
def main(wiki_dir: Path, analyses: Path) -> None:
    """Print the corrected verified rate of each model as JSON.

    Args:
        wiki_dir: The registry's wiki directory, for the draw ledger.
        analyses: The directory of the injection-recovery results.
    """
    click.echo(json.dumps(analyse(random_counts(wiki_dir), analyses), indent=1))


if __name__ == "__main__":
    main()
