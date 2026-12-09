"""Does a verdict hold on a new probe set from the same reviewer? (#10661).

On #5556 a second Muse probe set rejected 5 of 13 VERIFIED Pythia-70m explanations on the
model they were written for. This script measures how often that happens on a random
sample of records across models. It has three steps:

* ``sample`` draws records at random, with a fixed seed. Each is a pole's newest record that
  Muse (:data:`REVIEWER`) reviewed under a protocol in :data:`PROTOCOLS`. It writes the
  slugs and record paths to a JSON file.
* ``measure`` runs the review's own decision (``evaluate_submission``) two times on each
  sampled record. It uses the record's submission, policy and reviewer, and the model
  revision and dtype that the record pins. The first run uses the record's own probes. It is the
  control, as ``reproduce`` does it. The second run uses the new ProbeSet,
  ``<probes>/<file name>.probes.json``. It writes one JSON row per record.
* ``report`` prints the share of verdicts that hold on the new set, with a Wilson 95%
  interval. It splits them by status and by the margin to the gates on the own probes.

Nothing is written in ``wiki/``. Run it from the repository root, because the sample
holds record paths relative to it::

    D=docs/analyses/reprobe-verdicts
    uv run python scripts/reprobe_verdicts.py sample --out $D/sample.json
    uv run python scripts/reprobe_verdicts.py measure --sample $D/sample.json \
        --probes $D/probes --out docs/analyses/reprobe-verdicts.jsonl
    uv run python scripts/reprobe_verdicts.py report docs/analyses/reprobe-verdicts.jsonl
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import click

REVIEWER = "external/muse-spark-1.3"
PROTOCOLS = ("0.10", "0.11")
SEED = 10661
Z95 = 1.959964  # the normal quantile for a two-sided 95% interval


def newest_records(wiki_dir: Path) -> dict[str, Path]:
    """Each pole's newest record file, by pole slug (``<model>/L<l>/N<n>-<pole>``).

    Args:
        wiki_dir: Registry root that holds ``experiments/``.
    """
    newest: dict[str, Path] = {}
    for path in sorted(wiki_dir.glob("experiments/*/L*/N*/*.json")):
        slug = "/".join(path.parts[-4:-1])
        if slug not in newest or path.name > newest[slug].name:
            newest[slug] = path
    return newest


def eligible(record: dict) -> bool:
    """True when Muse reviewed the record under a protocol in :data:`PROTOCOLS`.

    Args:
        record: Loaded JSON audit record.
    """
    verdict = record["verdict"]
    return (
        verdict["reviewer_agent_model"] == REVIEWER
        and verdict["policy"].get("protocol_version") in PROTOCOLS
    )


def draw(pool: dict[str, list[str]], counts: dict[str, int], seed: int) -> list[str]:
    """``counts[status]`` slugs from ``pool[status]`` for each status, at random.

    Args:
        pool: Eligible slugs by verdict status, each list sorted.
        counts: How many slugs to draw for each status.
        seed: Seed of the random generator.

    Raises:
        click.ClickException: When a status has fewer slugs than its count.
    """
    rng = random.Random(seed)
    chosen = []
    for status, n in counts.items():
        if len(pool.get(status, [])) < n:
            raise click.ClickException(f"only {len(pool.get(status, []))} {status} records")
        chosen += sorted(rng.sample(pool[status], n))
    return chosen


def probe_file(slug: str) -> str:
    """The ProbeSet file name for ``slug``, for example ``gpt2-L3-N5-positive.probes.json``.

    Args:
        slug: Pole slug ``<model>/L<l>/N<n>-<pole>``.
    """
    return slug.replace("/", "-") + ".probes.json"


def margins(metrics: dict, policy: dict) -> dict:
    """Specificity and sensitivity, each minus its gate, and the smaller of the two.

    A rate that is missing (no probes of its kind measured) counts as 0.

    Args:
        metrics: A verdict's ``metrics``.
        policy: The verdict's ``policy``.
    """
    spec = (metrics["specificity"] or 0.0) - policy["min_specificity"]
    sens = (metrics["sensitivity"] or 0.0) - policy["min_sensitivity"]
    return {"specificity": round(spec, 4), "sensitivity": round(sens, 4),
            "min": round(min(spec, sens), 4)}  # fmt: skip


def wilson(k: int, n: int) -> tuple[float, float]:
    """The Wilson 95% interval for ``k`` successes in ``n`` trials; (nan, nan) when n is 0.

    Args:
        k: Successes.
        n: Trials.

    Examples:
        >>> [round(x, 3) for x in wilson(8, 10)]
        [0.49, 0.943]
    """
    if n == 0:
        return math.nan, math.nan
    p, z2 = k / n, Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def summary(rows: list[dict]) -> list[str]:
    """The report lines: how often each first status holds on the new set.

    A row counts only when the control run on the record's own probes reproduces the
    record's status. Rows that don't are counted on a line of their own.

    Args:
        rows: Rows written by ``measure``.
    """
    lines, kept = [], [r for r in rows if r["control"] == r["recorded"]]
    drift = len(rows) - len(kept)
    if drift:
        lines.append(f"{drift} of {len(rows)} records left out: the control doesn't reproduce")
    for status in sorted({r["recorded"] for r in kept}, reverse=True):
        group = [r for r in kept if r["recorded"] == status]
        lines.append(_share(f"{status}: same status on the new set", group))
        if status == "VERIFIED":
            near = [r for r in group if r["margin"]["min"] < 0.1]
            far = [r for r in group if r["margin"]["min"] >= 0.1]
            lines.append(_share("  first-set margin < 0.1", near))
            lines.append(_share("  first-set margin >= 0.1", far))
    return lines


def _share(label: str, group: list[dict]) -> str:
    """One report line: the share of ``group`` whose new status equals its recorded one.

    Args:
        label: The line's label.
        group: Rows to count.
    """
    k = sum(r["new"] == r["recorded"] for r in group)
    lo, hi = wilson(k, len(group))
    if not group:
        return f"{label}: no records"
    return f"{label}: {k}/{len(group)} = {k / len(group):.0%} (95% CI {lo:.0%}–{hi:.0%})"


@click.group()
def cli():
    """Measure whether verdicts hold on a new probe set (#10661)."""


@cli.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option("--verified", default=40, show_default=True)
@click.option("--rejected", default=20, show_default=True)
@click.option("--seed", default=SEED, show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def sample(wiki_dir, verified, rejected, seed, out):
    """Draw the records to re-probe and write their slugs and paths to OUT.

    Args:
        wiki_dir: Registry root that holds ``experiments/``.
        verified: How many VERIFIED records to draw.
        rejected: How many REJECTED records to draw.
        seed: Seed of the random generator.
        out: JSON file to write.
    """
    newest = newest_records(wiki_dir)
    pool: dict[str, list[str]] = {}
    for slug, path in newest.items():
        record = json.loads(path.read_text(encoding="utf-8"))
        if eligible(record):
            pool.setdefault(record["verdict"]["status"], []).append(slug)
    chosen = draw(pool, {"VERIFIED": verified, "REJECTED": rejected}, seed)
    entries = [{"slug": s, "record": str(newest[s].relative_to(wiki_dir.parent)),
                "probes": probe_file(s)} for s in chosen]  # fmt: skip
    pools = {status: len(slugs) for status, slugs in sorted(pool.items())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": seed, "reviewer": REVIEWER, "protocols": PROTOCOLS,
                               "pools": pools, "records": entries}, indent=2) + "\n")  # fmt: skip
    click.echo(f"{len(entries)} records from pools {pools} → {out}")


def review(record_path: Path, probes_path: Path, device: str, runners: dict) -> dict:
    """One row: the record's status, and the decision on its own probes and on the new set.

    Args:
        record_path: The record's JSON file.
        probes_path: The new ProbeSet JSON file.
        device: Compute device name.
        runners: Loaded runners by (model, revision, dtype), reused across records.
    """
    from openinterpretability.agents.reviewer import (
        ProbeSet,
        evaluate_submission,
        probes_from_verdict,
    )
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.reproduce import pinned_environment

    record = AuditRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
    revision, dtype = pinned_environment(record)
    key = (record.submission.identifier.model_name, revision, dtype)
    if key not in runners:
        runners.clear()  # one model in memory at a time
        runners[key] = _load_runner(key[0], device, dtype, revision)
    runner, verdict = runners[key], record.verdict
    new_probes = ProbeSet.model_validate_json(probes_path.read_text(encoding="utf-8")).probes

    def decide(probes):
        """The decision, metrics and policy of one review run on ``probes``.

        Args:
            probes: Adversarial probes to measure.
        """
        model = verdict.reviewer_agent_model
        return evaluate_submission(record.submission, runner, probes, model, verdict.policy,
                                   wire=False)  # fmt: skip

    control, new = decide(probes_from_verdict(verdict)), decide(new_probes)
    policy = verdict.policy.model_dump(mode="json")
    first = verdict.metrics.model_dump(mode="json")
    second = new.metrics.model_dump(mode="json")
    return {
        "record": str(record_path), "recorded": verdict.status,
        "control": control.status, "new": new.status, "dtype": dtype,
        "margin": margins(first, policy), "new_margin": margins(second, policy),
        "new_failed": sorted(g for g, ok in new.metrics.gates.items() if not ok),
        "n_probes": [len(probes_from_verdict(verdict)), len(new_probes)],
    }  # fmt: skip


@cli.command()
@click.option("--sample", "sample_file", type=click.Path(dir_okay=False, exists=True,
              path_type=Path), required=True)  # fmt: skip
@click.option("--probes", type=click.Path(file_okay=False, exists=True, path_type=Path),
              required=True)  # fmt: skip
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def measure(sample_file, probes, device, out):
    """Decide each sampled record on its own probes and on its new set; rows go to OUT.

    A record with no ProbeSet file is left out. Rows already in OUT are kept, so a stopped
    run can go on.

    Args:
        sample_file: JSON file written by ``sample``.
        probes: Folder of new ProbeSet files.
        device: Compute device name.
        out: JSONL file to write the rows to.
    """
    done = {}
    if out.is_file():
        done = {(row := json.loads(line))["slug"]: row for line in out.read_text().splitlines()}
    entries = json.loads(sample_file.read_text(encoding="utf-8"))["records"]
    # Group by model so that each model loads once.
    entries.sort(key=lambda e: e["slug"].split("/")[0])
    runners: dict = {}
    for entry in entries:
        path = probes / entry["probes"]
        if entry["slug"] in done or not path.is_file():
            continue
        row = {"slug": entry["slug"], **review(Path(entry["record"]), path, device, runners)}
        done[entry["slug"]] = row
        click.echo(f"{entry['slug']}: {row['recorded']} → control {row['control']}, "
                   f"new {row['new']}")  # fmt: skip
        out.write_text("".join(json.dumps(r) + "\n" for r in done.values()))


@cli.command()
@click.argument("rows_file", type=click.Path(dir_okay=False, exists=True, path_type=Path))
def report(rows_file):
    """Print how often verdicts hold on the new probe set.

    Args:
        rows_file: JSONL file written by ``measure``.
    """
    rows = [json.loads(line) for line in rows_file.read_text().splitlines() if line]
    for line in summary(rows):
        click.echo(line)


if __name__ == "__main__":
    cli()
