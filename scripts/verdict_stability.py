"""Verdict stability: how often does the same reviewer, on the same prompt, agree with itself?

Issue #3196, docs/analyses/verdict-stability.md. It reuses the reviewer crossover's 30
submissions (``exchange/crossover``, scripts/reviewer_crossover.py). Each already has one
review by Sonnet, Opus and Haiku. Two more Sonnet reviews, on the identical prompt, give
three reviews by one reviewer. Their spread is pure review noise. The crossover's residual
less that noise is the reviewer × submission interaction.

    uv run python scripts/verdict_stability.py measure --agent-model external/claude-sonnet-5-5
    uv run python scripts/verdict_stability.py report --out docs/analyses/verdict-stability.json

Issue #3509 repeats it with 30 probes a review (20 hard negatives, 10 holdouts):

    uv run python scripts/verdict_stability.py prepare --probes 30 --arms sonnet30,sonnet30b
    uv run python scripts/verdict_stability.py measure --agent-model ... --arms sonnet30,sonnet30b
    uv run python scripts/verdict_stability.py report --arms sonnet30,sonnet30b \
        --out docs/analyses/verdict-stability-30.json

Issue #3795 repeats the 20-probe study with Opus and Haiku as the reviewer. ``store`` keeps
the new reviews in the repository, so ``models`` needs neither ``exchange/`` nor a model:

    uv run python scripts/verdict_stability.py measure --agent-model ... --arms opus2,opus3
    uv run python scripts/verdict_stability.py store \
        --out docs/analyses/verdict-stability-models.jsonl
    uv run python scripts/verdict_stability.py models \
        --out docs/analyses/verdict-stability-models.json
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path
from statistics import NormalDist

import click

sys.path.insert(0, str(Path(__file__).parent))
from reviewer_crossover import ARMS, WORK, two_way  # noqa: E402

REPEATS = ("sonnet", "sonnet2", "sonnet3")  # the crossover's Sonnet arm, then two repeats
NEW = REPEATS[1:]
# The other reviewer models: the crossover's arm, then two repeats.
MODEL_REPEATS = {m: (m, f"{m}2", f"{m}3") for m in ("opus", "haiku")}
MODEL_NEW = tuple(arm for repeats in MODEL_REPEATS.values() for arm in repeats[1:])
ANALYSES = Path("docs/analyses")
CROSSOVER_ROWS = ANALYSES / "reviewer-crossover.jsonl"  # the first review by each model
MODEL_ROWS = ANALYSES / "verdict-stability-models.jsonl"  # the repeats of MODEL_REPEATS
SONNET_REPORT = ANALYSES / "verdict-stability.json"  # the Sonnet rows were not kept, only this
BOOTSTRAP = 10_000


@click.group()
def cli() -> None:
    """Verdict stability."""


def arms_option(default: tuple[str, ...]):
    """``--arms a,b``: the repeat arms to work on.

    Args:
        default: Default arm names when the caller omits ``--arms``.
    """
    return click.option(
        "--arms", default=",".join(default), show_default=True,
        callback=lambda _ctx, _param, value: tuple(value.split(",")),
    )  # fmt: skip


@cli.command()
@click.option("--probes", "n_probes", required=True, type=int)
@arms_option(NEW)
def prepare(n_probes, arms):
    """Write a reviewer prompt that asks for ``--probes`` probes into each new arm.

    Args:
        n_probes: Number of probes requested in each review prompt.
        arms: Arm subdirectory names to populate with prompts.
    """
    from openinterpretability.cli.auditing.cli_review import write_review_prompt
    from openinterpretability.core.schemas import AuditRecord

    for unit, arm in itertools.product(sorted(WORK.glob("c*")), arms):
        if not (unit / arm / "review.prompt.md").exists():
            path = Path((unit / "record.txt").read_text())
            record = AuditRecord.model_validate_json(path.read_text())
            (unit / arm).mkdir(exist_ok=True)
            write_review_prompt(record.submission, unit / arm / "review.prompt.md", n_probes, False)


@cli.command()
@click.option("--agent-model", required=True, help="The repeat reviewers, as they reported.")
@arms_option(NEW)
def measure(agent_model, arms):
    """Measure each answered repeat probe set on its unit (<arm>/result.json).

    Args:
        agent_model: Reviewer model identifier to record in each result.
        arms: Arm subdirectory names to measure.
    """
    from null_calibration import review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord

    runners: dict[str, object] = {}
    for unit, arm in itertools.product(sorted(WORK.glob("c*")), arms):
        out = unit / arm
        if (out / "result.json").exists() or not (out / "review.probes.json").exists():
            continue
        record = AuditRecord.model_validate_json(
            Path((unit / "record.txt").read_text()).read_text()
        )
        try:
            probes = ProbeSet.model_validate_json((out / "review.probes.json").read_text()).probes
        except ValueError as exc:
            click.echo(f"{unit.name}/{arm}: invalid probes, skipped: {exc}", err=True)
            continue
        model = record.submission.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        result = review_probes(record.submission, runners[model], probes, agent_model)
        (out / "result.json").write_text(json.dumps(result | {"reviewer": agent_model}, indent=2))
        click.echo(f"{unit.name}/{arm}: {result['outcome']}")


def load(arms=(*ARMS, *NEW)) -> list[dict[str, dict]]:
    """For each submission with every arm in ``arms`` measured: {arm: result}.

    Args:
        arms: Arm names required on a submission for loading.
    """
    out = []
    for unit in sorted(WORK.glob("c*")):
        paths = {a: unit / a / "result.json" for a in arms}
        if all(p.exists() for p in paths.values()):
            out.append({a: json.loads(p.read_text()) for a, p in paths.items()})
    return out


def pairwise(values: list[list]) -> float:
    """The share of within-row pairs that are equal, over all rows.

    Args:
        values: Rows of rater labels to compare pairwise within each row.
    """
    pairs = [a == b for row in values for a, b in itertools.combinations(row, 2)]
    return sum(pairs) / len(pairs)


def fleiss(values: list[list]) -> float | None:
    """Fleiss' κ for rows of equal length, each value one rater's category.

    Args:
        values: Equal-length rows of rater category labels.
    """
    n, k = len(values), len(values[0])
    cats = sorted({v for row in values for v in row})
    p_e = sum((sum(row.count(c) for row in values) / (n * k)) ** 2 for c in cats)
    p_o = sum((sum(row.count(c) ** 2 for c in cats) - k) / (k * (k - 1)) for row in values) / n
    return None if p_e == 1 else (p_o - p_e) / (1 - p_e)


def agreement(rows: list[dict], repeats=REPEATS) -> dict:
    """Same-reviewer agreement on status and on VERIFIED, and on each gate.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: Arm names representing repeat reviews by the same reviewer.
    """
    status = [[r[a]["outcome"] for a in repeats] for r in rows]
    verified = [[s == "VERIFIED" for s in row] for row in status]
    gates = sorted(rows[0][repeats[0]]["gates"])
    return {
        "status_pairwise": pairwise(status), "status_fleiss": fleiss(status),
        "status_all_three": sum(len(set(r)) == 1 for r in status) / len(status),
        "verified_pairwise": pairwise(verified), "verified_fleiss": fleiss(verified),
        "verified_any": sum(any(r) for r in verified),
        "verified_all": sum(all(r) for r in verified),
        "verified_majority": sum(sum(r) >= 2 for r in verified),
        "gate_flip_rate": {g: 1 - pairwise([[r[a]["gates"][g] for a in repeats] for r in rows])
                           for g in gates},
    }  # fmt: skip


def mean_of(rows: list[dict], arms, key: str) -> float:
    """The mean of ``key`` over every arm's result that has it.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        arms: Arm names to aggregate across.
        key: Metric key to average when present.
    """
    values = [r[a][key] for r in rows for a in arms if r[a][key] is not None]
    return sum(values) / len(values)


def noise_of(rows: list[dict], repeats, key: str = "balanced_accuracy") -> float:
    """The pooled within-submission variance of ``key`` over the repeat arms.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: Arm names representing repeat reviews by the same reviewer.
        key: Metric key whose within-submission variance to compute.
    """
    grid = [[r[a][key] for a in repeats] for r in rows]
    grid = [row for row in grid if None not in row]
    return sum(
        sum((v - sum(row) / len(row)) ** 2 for v in row) / (len(row) - 1) for row in grid
    ) / len(grid)


def variance(rows: list[dict], repeats=REPEATS, noise: float | None = None) -> dict:
    """Balanced-accuracy variance: submission, same-reviewer noise and interaction.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: Arm names representing repeat reviews by the same reviewer.
        noise: The same-reviewer noise, when the repeat reviews are not in ``rows``.
    """
    if noise is None:
        noise = noise_of(rows, repeats)
    grid = [[r[a]["balanced_accuracy"] for a in ARMS] for r in rows]
    ss_rows, ss_cols, ss_res, _ = two_way(grid)
    n, k = len(grid), len(grid[0])
    ms_res = ss_res / ((n - 1) * (k - 1))
    reviewer = max((ss_cols / (k - 1) - ms_res) / n, 0.0)
    submission = max((ss_rows / (n - 1) - ms_res) / k, 0.0)
    interaction = max(ms_res - noise, 0.0)
    total = submission + reviewer + interaction + noise
    return {
        "submissions": n, "same_reviewer_noise": noise, "interaction": interaction,
        "reviewer": reviewer, "submission": submission,
        "shares": {k_: v / total for k_, v in (("submission", submission), ("reviewer", reviewer),
                   ("interaction", interaction), ("same_reviewer_noise", noise))},
    }  # fmt: skip


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@arms_option(REPEATS)
def report(out, arms):
    """Write agreement, gate flips and the variance split as JSON.

    The variance split needs the crossover's arms, so other ``--arms`` report only the
    same-reviewer noise of balanced accuracy and specificity.

    Args:
        out: Output path for the JSON report.
        arms: Arm names to analyze.
    """
    crossover = arms == REPEATS
    rows = load((*ARMS, *NEW) if crossover else arms)
    if not rows:
        raise click.ClickException("no submission has every arm measured yet")
    result = {"submissions": len(rows), **agreement(rows, arms)}
    for key in ("specificity", "sensitivity"):
        result[f"{key}_mean"] = mean_of(rows, arms, key)
    result["specificity_noise"] = noise_of(rows, arms, "specificity")
    result |= {"variance": variance(rows)} if crossover else {"noise": noise_of(rows, arms)}
    out.write_text(json.dumps(result, indent=1) + "\n")
    click.echo(json.dumps(result, indent=1))


def interval(rows: list, stat, seed: int = 0) -> list[float]:
    """A 95% percentile bootstrap interval of ``stat(rows)``, resampling submissions.

    Args:
        rows: One entry for each submission.
        stat: Function from a resampled list of rows to a number.
        seed: Seed of the resampling.
    """
    rng = random.Random(seed)
    values = sorted(stat(rng.choices(rows, k=len(rows))) for _ in range(BOOTSTRAP))
    return [values[int(0.025 * BOOTSTRAP)], values[int(0.975 * BOOTSTRAP) - 1]]


def mean(values: list[float]) -> float:
    """The mean of ``values``.

    Args:
        values: At least one number.
    """
    return sum(values) / len(values)


def noise_share(rows: list[dict], repeats=REPEATS, noise: float | None = None) -> float:
    """The same-reviewer noise's share of balanced accuracy's variance.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: Arm names representing repeat reviews by the same reviewer.
        noise: The same-reviewer noise, when the repeat reviews are not in ``rows``.
    """
    return variance(rows, repeats, noise)["shares"]["same_reviewer_noise"]


def flip_rates(rows: list[dict], repeats) -> list[float]:
    """For each submission, the share of review pairs that differ on VERIFIED-or-not.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: Arm names representing repeat reviews by the same reviewer.
    """
    return [1 - pairwise([[r[a]["outcome"] == "VERIFIED" for a in repeats]]) for r in rows]


def first_review_p(rows: list[dict], repeats, seed: int = 0) -> float:
    """How often chance makes the later reviews agree as well as they do.

    If the first review is like the others, any of a submission's reviews could be the one
    left out. Each draw leaves out one at random per submission. The result is the share of
    draws whose remaining reviews have no more noise than the real later ones (one-sided).

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: The model's arm in the crossover, then its repeat arms.
        seed: Seed of the draws.
    """
    options = [
        [noise_of([row], [a for a in repeats if a != out]) for out in repeats] for row in rows
    ]
    observed = sum(o[0] for o in options) + 1e-12  # ties count, despite rounding
    rng = random.Random(seed)
    hits = sum(sum(map(rng.choice, options)) <= observed for _ in range(BOOTSTRAP))
    return (hits + 1) / (BOOTSTRAP + 1)


def repeats_only(rows: list[dict], later) -> dict:
    """The flip rate, noise and noise share between a model's later reviews alone.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        later: The model's repeat arms, without its arm in the crossover.
    """
    flips = flip_rates(rows, later)
    return {
        "flip_rate": mean(flips), "flip_rate_ci": interval(flips, mean),
        "noise": noise_of(rows, later),
        "noise_ci": interval(rows, lambda sample: noise_of(sample, later)),
        "noise_share": noise_share(rows, later),
        "noise_share_ci": interval(rows, lambda sample: noise_share(sample, later)),
    }  # fmt: skip


def model_report(rows: list[dict], repeats) -> dict:
    """One reviewer model's flip rate and noise share, with bootstrap intervals.

    ``first_minus_repeats`` compares the crossover's review with the later two, which ran on
    another date. ``repeats_only`` has the flip rate and the noise between those two alone.

    Args:
        rows: Loaded per-submission arm result dictionaries.
        repeats: The model's arm in the crossover, then its repeat arms.
    """
    flips = flip_rates(rows, repeats)
    shift = [
        r[repeats[0]]["balanced_accuracy"] - mean([r[a]["balanced_accuracy"] for a in repeats[1:]])
        for r in rows
    ]
    return {
        "flip_rate": mean(flips), "flip_rate_ci": interval(flips, mean),
        "noise_share": noise_share(rows, repeats),
        "noise_share_ci": interval(rows, lambda sample: noise_share(sample, repeats)),
        "noise": noise_of(rows, repeats),
        "noise_ci": interval(rows, lambda sample: noise_of(sample, repeats)),
        "repeats_only": repeats_only(rows, repeats[1:]),
        "first_review_p": first_review_p(rows, repeats),
        "first_minus_repeats": mean(shift), "first_minus_repeats_ci": interval(shift, mean),
        "verified_by_review": [sum(r[a]["outcome"] == "VERIFIED" for r in rows) for a in repeats],
        "specificity_mean": mean_of(rows, repeats, "specificity"),
        "sensitivity_mean": mean_of(rows, repeats, "sensitivity"),
        "agreement": agreement(rows, repeats), "variance": variance(rows, repeats),
    }  # fmt: skip


def chi_square_quantile(q: float, df: int) -> float:
    """The chi-square quantile by the Wilson–Hilferty approximation.

    At 60 degrees of freedom it is within 0.1% of the exact value at 2.5% and 97.5%.

    Args:
        q: The probability, between 0 and 1.
        df: The degrees of freedom.
    """
    spread = 2 / (9 * df)
    return df * (1 - spread + NormalDist().inv_cdf(q) * spread**0.5) ** 3


def sonnet_report(rows: list[dict], stored: dict) -> dict:
    """The same numbers for Sonnet, from the stored totals of its three reviews.

    With three reviews, a submission with some VERIFIED reviews but not three has two
    differing pairs of three. So the counts give each submission's flips. The balanced
    accuracies are lost, so the noise's interval is the chi-square one for normal errors.
    The noise share's interval holds the crossover's other parts fixed.

    Args:
        rows: The crossover's rows, for the other parts of the variance.
        stored: The parsed ``verdict-stability.json``.
    """
    n = stored["submissions"]
    mixed = stored["verified_any"] - stored["verified_all"]
    flips = [2 / 3] * mixed + [0.0] * (n - mixed)
    noise, df = stored["variance"]["same_reviewer_noise"], n * (len(REPEATS) - 1)
    noise_ci = [noise * df / chi_square_quantile(q, df) for q in (0.975, 0.025)]
    return {
        "flip_rate": mean(flips), "flip_rate_ci": interval(flips, mean),
        "noise_share": noise_share(rows, noise=noise),
        "noise_share_ci": [noise_share(rows, noise=v) for v in noise_ci],
        "noise": noise, "noise_ci": noise_ci,
    }  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a JSON lines file.

    Args:
        path: The file to read.
    """
    return [json.loads(line) for line in path.read_text().splitlines()]


def join_rows(first: list[dict], repeats: list[dict]) -> list[dict[str, dict]]:
    """For each submission, the crossover's reviews and the repeats as one {arm: result}.

    Args:
        first: The crossover's rows.
        repeats: The rows that ``store`` wrote.

    Raises:
        click.ClickException: The two files don't hold the same submissions.
    """
    later = {row["record"]: row["arms"] for row in repeats}
    if {row["record"] for row in first} != set(later):
        raise click.ClickException("the repeats and the crossover have different submissions")
    return [row["arms"] | later[row["record"]] for row in first]


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@arms_option(MODEL_NEW)
def store(out, arms):
    """Write one JSON line per submission with the repeat arms' results.

    Args:
        out: Output path for the JSON lines file.
        arms: Arm names to store. Every submission must have each one measured.
    """
    units = sorted(WORK.glob("c*"))
    rows = load(arms)
    if not rows or len(rows) != len(units):
        raise click.ClickException(f"{len(rows)} of {len(units)} submissions have every arm")
    with out.open("w") as fh:
        for unit, row in zip(units, rows, strict=True):
            record = (unit / "record.txt").read_text().strip()
            fh.write(json.dumps({"record": record, "arms": row}) + "\n")
    click.echo(f"Wrote {out} ({len(rows)} submissions)")


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def models(out):
    """Write the flip rate and noise share of each reviewer model as JSON.

    Args:
        out: Output path for the JSON report.
    """
    rows = join_rows(read_jsonl(CROSSOVER_ROWS), read_jsonl(MODEL_ROWS))
    result = {"submissions": len(rows),
              "sonnet": sonnet_report(rows, json.loads(SONNET_REPORT.read_text()))}  # fmt: skip
    result |= {model: model_report(rows, repeats) for model, repeats in MODEL_REPEATS.items()}
    out.write_text(json.dumps(result, indent=1) + "\n")
    click.echo(json.dumps(result, indent=1))


if __name__ == "__main__":
    cli()
