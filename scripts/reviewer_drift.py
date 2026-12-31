"""Reviewer drift: does the same reviewer, on a frozen panel, judge as it did before?

Issue #3199, docs/analyses/reviewer-drift.md. A provider can update a model behind the
same name, so the reviewer can get stricter or more lenient with no change in this repo.
Once a month a reviewer agent reviews a frozen panel again:

- known-good units: neuron poles whose every record is VERIFIED, with at least two
  records. The review must give VERIFIED.
- known-bad units: swapped-unit nulls (``docs/analyses/null-calibration.md``), neuron A's
  hypothesis on neuron B's scan. The hypothesis is wrong by construction, so the review
  must not give VERIFIED.

Every run's probe sets are measured again under the current code, so a change of code or
policy moves all runs alike. A difference between runs then comes from the reviews only.

    uv run python scripts/reviewer_drift.py panel                     # once: the frozen panel
    uv run python scripts/reviewer_drift.py prepare --run 2026-12-02 --agent-model <reviewer>
    # a neuron-reviewer subagent answers each exchange/reviewer-drift/<run>/<unit>.prompt.md
    uv run python scripts/reviewer_drift.py measure
    uv run python scripts/reviewer_drift.py report --out docs/analyses/reviewer-drift.jsonl
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR, REVIEWER_DRIFT_DIR  # noqa: E402

WORK = REVIEWER_DRIFT_DIR  # blocked for the reviewer: it says which units are known-good
EXCHANGE = DEFAULT_EXCHANGE_DIR / "reviewer-drift"  # the reviewer's prompts and answers
PANEL = WORK / "panel.jsonl"
RUNS = WORK / "runs"
RESULTS = "results.jsonl"
RUN_FILE = "run.json"
# The same-reviewer variance of a review's balanced accuracy, from issue #3509.
STABILITY = Path("docs/analyses/verdict-stability-30.json")
GOOD, BAD = "good", "bad"
PANEL_MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
ALPHA = 0.01  # McNemar's test fires below this
SIGMAS = 3  # the balanced-accuracy test fires beyond this many standard errors


@click.group()
def cli() -> None:
    """Reviewer drift."""


# --- panel --------------------------------------------------------------------------


def verified_poles(wiki_dir: Path, models=PANEL_MODELS) -> list[Path]:
    """The newest record of each pole with two or more records, all of them VERIFIED.

    Args:
        wiki_dir: The experiments folder of the wiki.
        models: The models whose poles count.

    Returns:
        The newest record's path for each such pole.
    """
    poles: dict[Path, list[Path]] = defaultdict(list)
    for path in sorted(wiki_dir.glob("*/L*/N*/*.json")):
        poles[path.parent].append(path)
    folders = {m.replace("/", "--") for m in models}
    out = []
    for pole, paths in sorted(poles.items()):
        if pole.parts[-3] not in folders or len(paths) < 2:
            continue
        if all(json.loads(p.read_text())["verdict"]["status"] == "VERIFIED" for p in paths):
            out.append(max(paths, key=lambda p: p.name))
    return out


def rejected_swaps(fresh_rows: list[dict], models=PANEL_MODELS) -> list[dict]:
    """The swapped-unit nulls that the fresh review REJECTED, on the panel's models.

    Args:
        fresh_rows: The rows of ``null-calibration-fresh.jsonl``.
        models: The models whose swaps count.

    Returns:
        The rows that are kept.
    """
    return [r for r in fresh_rows if r["model"] in models and r["fresh"]["outcome"] == "REJECTED"]


@cli.command()
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
@click.option(
    "--fresh",
    default="docs/analyses/null-calibration-fresh.jsonl",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(exists=True, path_type=Path))
@click.option("--n", default=10, show_default=True, help="Units of each kind.")
@click.option("--seed", default=0, show_default=True)
def panel(wiki_dir, fresh, corpus, n, seed):  # fmt: skip
    """Write the frozen panel. Refuses to overwrite it: a panel never changes.

    Args:
        wiki_dir: The experiments folder, where the known-good units come from.
        fresh: The swapped-unit nulls reviewed with fresh probes.
        corpus: The corpus file for a swap whose record scanned one.
        n: How many units of each kind.
        seed: The seed of the samples and of the units' order.
    """
    if PANEL.exists():
        raise click.ClickException(f"{PANEL} exists, and the panel is frozen")
    from openinterpretability.core.schemas import AuditRecord

    rng = random.Random(seed)
    rows = []
    for path in rng.sample(verified_poles(wiki_dir), n):
        sub = AuditRecord.model_validate_json(path.read_text()).submission
        rows.append({"kind": GOOD, "source": str(path),
                     "submission": json.loads(sub.model_dump_json())})  # fmt: skip
    swaps = rng.sample(rejected_swaps([json.loads(line) for line in fresh.open()]), n)
    for row, sub in zip(swaps, swap_submissions(swaps, corpus), strict=True):
        rows.append({"kind": BAD, "source": row["record"], "null_neuron": row["null_neuron"],
                     "submission": json.loads(sub.model_dump_json())})  # fmt: skip
    rows = opaque_ids(rows, seed)
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    PANEL.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{PANEL}: {len(rows)} units")


def opaque_ids(rows: list[dict], seed: int) -> list[dict]:
    """The rows in a seeded random order, named u00, u01 and so on.

    The reviewer sees its prompt's path. A name in the order of the kinds would tell it
    which units are known-good.

    Args:
        rows: The panel's rows, without names.
        seed: The seed of the order.

    Returns:
        The rows, shuffled, each with its ``id``.
    """
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return [{"id": f"u{i:02d}", **rows[j]} for i, j in enumerate(order)]


def swap_submissions(swaps: list[dict], corpus: Path):
    """Neuron A's submission on neuron B's scan, as ``scripts/swap_fresh.py`` builds it.

    Args:
        swaps: Rows of ``null-calibration-fresh.jsonl``: A's record and B's index.
        corpus: The corpus file for a record that scanned one.

    Yields:
        One submission for each swap, in order.
    """
    from null_calibration import _NoPartners, null_submission, scan_request, scan_texts

    import openinterpretability.harness.scan
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.auditing.cli_evidence import open_scan_cache
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.scans.evidence import read_corpus, run_scan

    # The partner search feeds only joint ablation, which the review doesn't gate.
    openinterpretability.harness.scan.PartnerSearch = _NoPartners
    builtin = read_corpus(None)[2]
    cache, samples, runners = open_scan_cache(True), {}, {}
    for row in swaps:
        record = AuditRecord.model_validate_json(Path(row["record"]).read_text())
        model = record.submission.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        run = runners[model]
        # Scan neuron B as its own audit would: same corpus, sample and windows as A's.
        null = record.submission.identifier.model_copy(update={"neuron_idx": row["null_neuron"]})
        source = None if record.submission.provenance.corpus_sha256 == builtin else corpus
        request = scan_request(record.submission, null, source)
        scan = run_scan(run, request, null, None, scan_texts(run, request, samples), cache)
        # B's scan replaces A's. Fields that A's scan alone measured are dropped.
        yield null_submission(record.submission, null, scan).model_copy(
            update={"input_attribution": None, "vocabulary_lens": None, "opposite_pole": None}
        )


def load_panel() -> list[dict]:
    """The panel's rows."""
    return [json.loads(line) for line in PANEL.open()]


def submission_of(row: dict):
    """A panel row's submission.

    Args:
        row: One row of the panel.

    Returns:
        The row's submission, validated.
    """
    from openinterpretability.core.schemas import NeuronAuditSubmission

    return NeuronAuditSubmission.model_validate(row["submission"])


# --- runs ---------------------------------------------------------------------------


@cli.command()
@click.option("--run", "name", required=True, help="The run's name, its date: 2026-12-02.")
@click.option("--agent-model", required=True,
              help="The reviewer's model ID, as the reviewer reported it.")  # fmt: skip
def prepare(name, agent_model):
    """Write one reviewer prompt per panel unit into exchange/reviewer-drift/<run>/.

    Args:
        name: The run's name, its date.
        agent_model: The reviewer's model ID, as the reviewer reported it.
    """
    from openinterpretability.cli.auditing.cli_review import write_review_prompt
    from openinterpretability.core.schemas import MAX_PROBES

    out = RUNS / name
    if (out / RUN_FILE).exists():
        raise click.ClickException(f"{out} exists")
    for row in load_panel():
        prompt = EXCHANGE / name / f"{row['id']}.prompt.md"
        write_review_prompt(submission_of(row), prompt, MAX_PROBES, False)
    out.mkdir(parents=True, exist_ok=True)
    run = {"run": name, "reviewer": agent_model, "n_probes": MAX_PROBES}
    (out / RUN_FILE).write_text(json.dumps(run, indent=1) + "\n")


@cli.command()
def measure():
    """Measure every run's probe sets under the current code (runs/<run>/results.jsonl).

    It first copies each answered probe set from the exchange into the run, which is
    committed, so later runs can measure it again.
    """
    from null_calibration import review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import PROTOCOL_VERSION

    rows, runners = load_panel(), {}
    for run_dir in sorted(p for p in RUNS.iterdir() if (p / RUN_FILE).exists()):
        reviewer = json.loads((run_dir / RUN_FILE).read_text())["reviewer"]
        collect(EXCHANGE / run_dir.name, run_dir, valid_probes)
        results = []
        for row in rows:
            answer = run_dir / f"{row['id']}.probes.json"
            if not answer.exists():
                click.echo(f"{run_dir.name}/{row['id']}: no probes, skipped", err=True)
                continue
            try:
                probes = ProbeSet.model_validate_json(answer.read_text()).probes
            except ValueError as exc:
                click.echo(f"{run_dir.name}/{row['id']}: invalid probes, skipped: {exc}", err=True)
                continue
            sub = submission_of(row)
            model = sub.identifier.model_name
            if model not in runners:
                runners[model] = _load_runner(model, "auto", "float32")
            result = review_probes(sub, runners[model], probes, reviewer)
            results.append({"id": row["id"], "kind": row["kind"], **result,
                            "protocol": PROTOCOL_VERSION})  # fmt: skip
            click.echo(f"{run_dir.name}/{row['id']} ({row['kind']}): {result['outcome']}")
        (run_dir / RESULTS).write_text("".join(json.dumps(r) + "\n" for r in results))


def collect(exchange: Path, run_dir: Path, valid) -> list[str]:
    """Copy each probe set in ``exchange`` that ``run_dir`` lacks. Returns their names.

    Only a probe set for which ``valid(text)`` is true is copied. An invalid one stays in the
    exchange, so that its reviewer can fix it there, and a copy never goes stale.

    Args:
        exchange: The run's folder in the exchange.
        run_dir: The run's committed folder.
        valid: Tells whether a probe set's text is valid.
    """
    copied = []
    for answer in sorted(exchange.glob("*.probes.json")) if exchange.is_dir() else []:
        if not (run_dir / answer.name).exists() and valid(answer.read_text()):
            (run_dir / answer.name).write_text(answer.read_text().rstrip("\n") + "\n")
            copied.append(answer.name)
    return copied


def valid_probes(text: str) -> bool:
    """Whether ``text`` is a valid ProbeSet.

    Args:
        text: The probe set's JSON.

    Returns:
        True when it validates.
    """
    from openinterpretability.agents.reviewer import ProbeSet

    try:
        ProbeSet.model_validate_json(text)
    except ValueError:
        return False
    return True


# --- report -------------------------------------------------------------------------


def mcnemar(before: list[bool], after: list[bool]) -> float:
    """The exact two-sided McNemar p-value for paired flags.

    Args:
        before: Each unit's flag in the earlier run.
        after: Each unit's flag in the later run, in the same order.

    Returns:
        The p-value, 1.0 when no pair differs.
    """
    b = sum(x and not y for x, y in zip(before, after, strict=True))
    c = sum(y and not x for x, y in zip(before, after, strict=True))
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def ba_limit(noise: float, n: int) -> float:
    """The largest change in mean balanced accuracy that review noise explains.

    Each of the ``n`` paired differences has variance ``2 * noise``, so their mean has
    standard error ``sqrt(2 * noise / n)``.

    Args:
        noise: The same-reviewer variance of one review's balanced accuracy.
        n: The number of paired units.

    Returns:
        ``SIGMAS`` standard errors of the mean difference.
    """
    return SIGMAS * math.sqrt(2 * noise / n)


def summarise(results: list[dict]) -> dict:
    """One run's verdict rates and balanced accuracies.

    Args:
        results: The run's result rows, of both kinds.

    Returns:
        The rates and means.
    """
    good = [r for r in results if r["kind"] == GOOD]
    bad = [r for r in results if r["kind"] == BAD]
    good_verified = sum(r["outcome"] == "VERIFIED" for r in good) / len(good)
    bad_rejected = sum(r["outcome"] == "REJECTED" for r in bad) / len(bad)
    bad_not_verified = sum(r["outcome"] != "VERIFIED" for r in bad) / len(bad)
    return {
        "units": len(results),
        "good_verified": good_verified,
        "bad_rejected": bad_rejected,
        "verdict_balanced_accuracy": (good_verified + bad_not_verified) / 2,
        "probe_balanced_accuracy": sum(r["balanced_accuracy"] for r in results) / len(results),
    }


def compare(before: dict, after: dict, noise: float) -> dict:
    """The drift tests of run ``after`` against run ``before``, on their shared units.

    Args:
        before: The earlier run, as :func:`load_runs` gives it.
        after: The later run.
        noise: The same-reviewer variance of one review's balanced accuracy.

    Returns:
        The tests' numbers and the alerts that they raise.
    """
    a, b = before["results"], after["results"]
    shared = sorted(set(a) & set(b))
    p = mcnemar([a[u]["outcome"] == "VERIFIED" for u in shared],
                [b[u]["outcome"] == "VERIFIED" for u in shared])  # fmt: skip
    diff = sum(b[u]["balanced_accuracy"] - a[u]["balanced_accuracy"] for u in shared)
    diff /= len(shared)
    limit = ba_limit(noise, len(shared))
    alerts = []
    if p < ALPHA:
        alerts.append(f"VERIFIED flags changed (McNemar p = {p:.3g})")
    if abs(diff) > limit:
        alerts.append(f"mean balanced accuracy moved {diff:+.3f} (noise limit ±{limit:.3f})")
    if before["reviewer"] != after["reviewer"]:
        alerts.append(f"reviewer model ID changed: {before['reviewer']} → {after['reviewer']}")
    return {"against": before["run"], "units": len(shared), "mcnemar_p": p,
            "balanced_accuracy_change": diff, "balanced_accuracy_limit": limit,
            "alerts": alerts}  # fmt: skip


def load_runs(runs_dir: Path | None = None) -> list[dict]:
    """Every measured run in ``runs_dir`` (default: RUNS), oldest first.

    Each is its run.json and its results by unit.

    Args:
        runs_dir: The folder of the runs.

    Returns:
        The runs.
    """
    out = []
    for run_dir in sorted((runs_dir or RUNS).iterdir()):
        if (run_dir / RESULTS).exists():
            run = json.loads((run_dir / RUN_FILE).read_text())
            rows = [json.loads(line) for line in (run_dir / RESULTS).open()]
            out.append(run | {"results": {r["id"]: r for r in rows}})
    return out


def drift_report(runs: list[dict], noise: float) -> list[dict]:
    """Each run's summary, compared with the first run and with the run before it.

    Args:
        runs: The runs, oldest first.
        noise: The same-reviewer variance of one review's balanced accuracy.

    Returns:
        One row for each run.
    """
    out = []
    for i, run in enumerate(runs):
        row = {"run": run["run"], "reviewer": run["reviewer"],
               **summarise(list(run["results"].values()))}  # fmt: skip
        if i:
            row["vs_baseline"] = compare(runs[0], run, noise)
            row["vs_previous"] = compare(runs[i - 1], run, noise)
        out.append(row)
    return out


def table(rows: list[dict]) -> str:
    """The Markdown table of docs/analyses/reviewer-drift.md.

    Args:
        rows: The rows of :func:`drift_report`.

    Returns:
        The table.
    """
    lines = [
        "| Run | Reviewer | Known-good VERIFIED | Known-bad REJECTED "
        "| Verdict balanced accuracy | Mean probe balanced accuracy | Alerts |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        alerts = [*r.get("vs_baseline", {}).get("alerts", []),
                  *r.get("vs_previous", {}).get("alerts", [])]  # fmt: skip
        lines.append(
            f"| {r['run']} | `{r['reviewer']}` | {r['good_verified']:.0%} "
            f"| {r['bad_rejected']:.0%} | {r['verdict_balanced_accuracy']:.2f} "
            f"| {r['probe_balanced_accuracy']:.3f} | {'; '.join(alerts) or 'none'} |"
        )
    return "\n".join(lines)


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def report(out):
    """Write one row per run to ``--out``, print the table, and exit 1 on an alert.

    Args:
        out: The JSONL file of the rows.
    """
    noise = json.loads(STABILITY.read_text())["noise"]
    rows = drift_report(load_runs(), noise)
    if not rows:
        raise click.ClickException("no run is measured yet")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(table(rows))
    alerts = rows[-1].get("vs_baseline", {}).get("alerts", [])
    alerts += rows[-1].get("vs_previous", {}).get("alerts", [])
    if alerts:
        raise click.ClickException("ALERT: " + "; ".join(alerts))


if __name__ == "__main__":
    cli()
