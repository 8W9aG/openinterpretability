"""Do reviewer models' errors share a hard core? (``docs/analyses/reviewer-hard-core.md``).

Each reviewer model writes fresh probes for the same units with known truth:

- the planted neurons of ``ground-truth-calibration.md`` (#3201, #3593). Each explanation
  names its plant's rule, so the claim is true and a failed review is a false negative.
- the 40 swapped units of the fresh-probe null in ``null-calibration.md``. The claim is
  neuron A's hypothesis on neuron B, so it is false and a passed review is a false
  positive.

A review passes when every gate passes except the proposer's gates and
``independent_review``. The proposer's gates measure the proposer, not the reviewer.
``independent_review`` fails by construction when the reviewer's model also proposed.

    uv run python scripts/reviewer_core.py prepare --reviewer claude-haiku-5-5
    # a neuron-reviewer answers each exchange/reviewer-core/<reviewer>/<unit>/review.prompt.md
    uv run python scripts/reviewer_core.py measure --reviewer claude-haiku-5-5
    uv run python scripts/reviewer_core.py report > docs/analyses/reviewer-hard-core.jsonl
    uv run python scripts/reviewer_core.py summary docs/analyses/reviewer-hard-core.jsonl
"""

from __future__ import annotations

import itertools
import json
import shutil
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

WORK = Path("exchange/reviewer-core")
# Each source of units: its directory, its unit glob and the truth of its claims.
SOURCES = {
    "p3201": (Path("exchange/p3201"), "u*", True),
    "p3593": (Path("exchange/p3593"), "u*", True),
    "swap": (Path("exchange/swap-fresh"), "s*", False),
}
# The reviews already recorded by #3201, #3593 and the fresh-probe null.
RECORDED = "claude-sonnet-5-5"
# The partner swaps of reviewer-leave-one-out.md (#8698): false claims that are harder to
# reject, already reviewed by three models. Each arm's reviewer, as that page names it.
PARTNERS = Path("docs/analyses/reviewer-leave-one-out.jsonl")
PARTNER_ARMS = {"sonnet": RECORDED, "opus": "claude-opus-5-6", "haiku": "claude-haiku-5-5"}
NOT_THE_REVIEWERS = ("counterfactual_reproduction", "lookahead_consistent", "independent_review")


def units() -> list[tuple[str, Path, bool]]:
    """Every unit with known truth: its name, its source directory and its claim's truth."""
    found = []
    for source, (root, pattern, truth) in SOURCES.items():
        for unit in sorted(root.glob(pattern)):
            if (unit / "submission.json").exists():
                found.append((f"{source}-{unit.name}", unit, truth))
    return found


def reviewer_passes(gates: dict[str, bool]) -> bool:
    """Every gate passes except those that don't measure the reviewer.

    Args:
        gates: Verdict gate outcomes keyed by gate name.
    """
    return all(ok for gate, ok in gates.items() if gate not in NOT_THE_REVIEWERS)


def error_kind(truth: bool, passed: bool) -> str | None:
    """``"fp"``, ``"fn"`` or ``None`` when the review is right.

    Args:
        truth: Whether the unit's claim is true.
        passed: Whether the review passed it.
    """
    if passed == truth:
        return None
    return "fp" if passed else "fn"


def plan_file(cache: Path, source: str) -> Path:
    """The plant study's plan, in the cache folder or else in the old cache folder.

    A machine can keep one study's plan in each folder: #3201's plan predates the rename.

    Args:
        cache: The cache folder (``cache_base()``).
        source: The study's name, for example ``"p3201"``.
    """
    from openinterpretability.core.legacy_names import LEGACY

    path = cache / source / "plan.json"
    old = cache.parent / LEGACY / source / "plan.json"
    return old if not path.exists() and old.exists() else path


@click.group()
def cli() -> None:
    """Reviewer models' errors on units with known truth."""


@cli.command()
@click.option("--reviewer", required=True, help="The reviewer's model, as recorded.")
def prepare(reviewer):
    """Copy each unit's submission and review prompt into the reviewer's directory.

    Args:
        reviewer: The reviewer's model name.
    """
    for name, unit, _ in units():
        out = WORK / reviewer / name
        if (out / "review.prompt.md").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(unit / "submission.json", out / "submission.json")
        prompt = (unit / "review.prompt.md").read_text()
        prompt = prompt.replace(f"`{unit}/review.probes.json`", f"`{out}/review.probes.json`")
        (out / "review.prompt.md").write_text(prompt)
    click.echo(f"Prepared {len(units())} units in {WORK / reviewer}")


@cli.command()
@click.option("--reviewer", required=True, help="The reviewer's model, as recorded.")
@click.option(
    "--source", "sources", multiple=True, type=click.Choice(sorted(SOURCES)), help="Default: all."
)
def measure(reviewer, sources):
    """Measure each answered probe set on its unit's model (result.json).

    Args:
        reviewer: The reviewer's model name.
        sources: The sources of units to measure, or empty for every source.
    """
    from ground_truth import planted_runner
    from untrained_null import measure_unit_dir

    from openinterpretability.cli import _load_runner
    from openinterpretability.core.legacy_names import cache_base

    runners: dict[str, object] = {}
    for name, _, _ in units():
        out = WORK / reviewer / name
        if not (out / "review.probes.json").exists() or (out / "result.json").exists():
            continue
        source = name.split("-")[0]
        if sources and source not in sources:
            continue
        # A swap runs on its own unmodified model; a plant on its study's planted model.
        key = source
        if source == "swap":
            key = json.loads((out / "submission.json").read_text())["identifier"]["model_name"]
        if key not in runners:
            if source == "swap":
                runners[key] = _load_runner(key, "auto", "float32")
            else:
                runners[key] = planted_runner(plan_file(cache_base(), source))
        click.echo(f"{name}: {measure_unit_dir(out, runners[key], reviewer)}")


def result_of(reviewer: str, name: str, unit: Path) -> dict | None:
    """The reviewer's result for one unit, or ``None`` when it has none yet.

    Args:
        reviewer: The reviewer's model name.
        name: The unit's name.
        unit: The unit's source directory, which holds the recorded review.
    """
    if reviewer == RECORDED:
        # The fresh reviews count after the probe-token check. #3201's recorded result.json
        # is from before it, so its corrected result is used where one exists.
        corrected = unit / "result-corrected.json"
        path = corrected if corrected.exists() else unit / "result.json"
    else:
        path = WORK / reviewer / name / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


def review_row(name: str, truth: bool, reviewer: str, result: dict) -> dict:
    """One review's row: the unit, its truth, the reviewer, the pass and the error.

    Args:
        name: The unit's name.
        truth: Whether the unit's claim is true.
        reviewer: The reviewer's model name.
        result: The measured review, with its gates.
    """
    passed = reviewer_passes(result["gates"])
    row = {"unit": name, "truth": truth, "reviewer": reviewer, "passed": passed}
    row["error"] = error_kind(truth, passed)
    keys = ("outcome", "specificity", "sensitivity", "balanced_accuracy")
    return row | {k: result.get(k) for k in keys} | {"gates": result["gates"]}


def partner_rows(path: Path) -> list[dict]:
    """The rows of each partner swap's reviews in ``path``, or none when it is missing.

    Args:
        path: The JSONL file of ``reviewer-leave-one-out.md``.
    """
    if not path.exists():
        return []
    rows = []
    for line in path.open():
        swap = json.loads(line)
        for arm, reviewer in PARTNER_ARMS.items():
            if arm in swap["arms"]:
                rows.append(
                    review_row(f"partner-{swap['unit']}", False, reviewer, swap["arms"][arm])
                )
    return rows


@cli.command()
def report():
    """One JSON line per review: the unit, its truth, the reviewer and the error."""
    reviewers = [RECORDED] + sorted(p.name for p in WORK.glob("*") if p.is_dir())
    for name, unit, truth in units():
        for reviewer in reviewers:
            result = result_of(reviewer, name, unit)
            if result is not None:
                click.echo(json.dumps(review_row(name, truth, reviewer, result)))
    for row in partner_rows(PARTNERS):
        click.echo(json.dumps(row))


def vote(passes: list[bool], rule: str) -> bool:
    """Whether a threshold vote over reviewers passes a unit.

    Args:
        passes: Each reviewer's pass.
        rule: ``"any"``, ``"majority"`` (more than half) or ``"all"``.
    """
    if rule == "any":
        return any(passes)
    if rule == "all":
        return all(passes)
    return 2 * sum(passes) > len(passes)


def tally(rows: list[dict]) -> dict:
    """False positives, false negatives and errors over the units in ``rows``.

    Args:
        rows: Rows with ``unit``, ``truth`` and ``passed``.
    """
    fp = sorted(r["unit"] for r in rows if r["passed"] and not r["truth"])
    fn = sorted(r["unit"] for r in rows if r["truth"] and not r["passed"])
    return {"fp": fp, "fn": fn, "errors": len(fp) + len(fn), "units": len(rows)}


def summarise(rows: list[dict]) -> dict:
    """Each reviewer's errors, their overlaps, the shared core and the threshold votes.

    Only units that every reviewer reviewed count, so every reviewer is judged on one set.

    Args:
        rows: The rows that ``report`` prints.
    """
    by_reviewer: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_reviewer.setdefault(row["reviewer"], {})[row["unit"]] = row
    reviewers = sorted(by_reviewer)
    common = sorted(set.intersection(*(set(u) for u in by_reviewer.values())))
    alone = {r: tally([by_reviewer[r][u] for u in common]) for r in reviewers}
    errors = {r: set(alone[r]["fp"] + alone[r]["fn"]) for r in reviewers}
    pairs = {}
    for a, b in itertools.combinations(reviewers, 2):
        union = errors[a] | errors[b]
        pairs[f"{a} & {b}"] = {
            "both": sorted(errors[a] & errors[b]),
            "jaccard": len(errors[a] & errors[b]) / len(union) if union else None,
        }
    # The hard core is the set of units that every reviewer gets wrong.
    counts = {u: sum(u in errors[r] for r in reviewers) for u in common}
    # Each vote is one more classifier: it is judged like a reviewer, on the same units.
    votes = {}
    for rule in ("any", "majority", "all"):
        votes[rule] = tally(
            [
                {
                    "unit": u,
                    "truth": by_reviewer[reviewers[0]][u]["truth"],
                    "passed": vote([by_reviewer[r][u]["passed"] for r in reviewers], rule),
                }
                for u in common
            ]
        )
    return {
        "units": len(common),
        "true_claims": sum(by_reviewer[reviewers[0]][u]["truth"] for u in common),
        "reviewers": alone,
        "pairs": pairs,
        "core": sorted(u for u, n in counts.items() if n == len(reviewers) and n),
        "erred_by": {u: n for u, n in sorted(counts.items()) if n},
        "votes": votes,
        "best_alone": min(alone[r]["errors"] for r in reviewers),
    }


@cli.command()
@click.argument("rows_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--reviewer", "reviewers", multiple=True, help="Default: every reviewer.")
def summary(rows_file, reviewers):
    """Print the summary of the rows in ``rows_file`` as JSON.

    Args:
        rows_file: The JSONL file that ``report`` wrote.
        reviewers: The reviewers to summarise, or empty for every reviewer.
    """
    rows = [json.loads(line) for line in rows_file.open()]
    rows = [r for r in rows if not reviewers or r["reviewer"] in reviewers]
    if not rows:
        raise click.UsageError("No rows for these reviewers")
    click.echo(json.dumps(summarise(rows), indent=1))


if __name__ == "__main__":
    cli()
