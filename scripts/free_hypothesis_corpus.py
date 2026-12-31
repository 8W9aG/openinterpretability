"""Whether another scan corpus changes a verdict when the hypothesis is free to change (#3682).

``corpus_stability.py`` kept each record's hypothesis and probes, and judged them again with
another corpus's scan (docs/analyses/corpus-stability.md). Here each record gets two fresh
readings by the same agents: one on its own corpus (pile-10k) and one on another corpus
(fineweb-edu). In each reading, a proposer reads the scan and writes a hypothesis, and a
reviewer writes probes for it. The probes are measured on that reading's scan.

Two fresh readings can disagree by chance, with no change of corpus. So the reading on the
record's own corpus is also compared with the stored verdict. That gives the noise of a fresh
reading. The corpus effect is the disagreement between the two readings less that noise
(docs/analyses/free-hypothesis-corpus.md).

    W=/tmp/free
    uv run python scripts/free_hypothesis_corpus.py select \\
        --sample docs/analyses/corpus-stability.jsonl --work $W
    uv run python scripts/free_hypothesis_corpus.py scan --work $W --arm pile --corpus corpus.jsonl
    # neuron-proposer on each $W/<unit>/<arm>/ev.prompt.md writes ev.hypothesis.json
    uv run python scripts/free_hypothesis_corpus.py submit --work $W --arm pile \\
        --agent-model external/<proposer>
    # neuron-reviewer on each exchange/free-hypothesis/<unit>-<arm>/review.prompt.md
    # writes review.probes.json next to it
    uv run python scripts/free_hypothesis_corpus.py measure --work $W --arm pile \\
        --agent-model external/<reviewer>
    uv run python scripts/free_hypothesis_corpus.py report --work $W \\
        --out docs/analyses/free-hypothesis-corpus.jsonl
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))
from corpus_stability import audit_args, cli_command  # noqa: E402

OWN, OTHER = "pile", "fineweb"  # the arms: the record's own corpus, and the other corpus
N_PROBES = 20  # probes a review asks for, as in reviewer-crossover.md
WORK = click.option("--work", type=click.Path(file_okay=False, path_type=Path), required=True)
ARM = click.option("--arm", type=click.Choice((OWN, OTHER)), required=True)
REVIEWS = click.option(
    "--reviews",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("exchange/free-hypothesis"),
    show_default=True,
    help="Where the reviewers' prompts and probes go. The reviewer isolation hook lets a "
    "reviewer write only in the exchange directory, and never next to a scan.",
)


def review_dir(reviews: Path, unit: str, arm: str) -> Path:
    """Return the directory of one reading's review prompt and probe set.

    Args:
        reviews: The directory of every reading's review.
        unit: The unit's name.
        arm: The arm.

    Example:
        >>> str(review_dir(Path("x"), "u03", "pile"))
        'x/u03-pile'
    """
    return reviews / f"{unit}-{arm}"


@click.group()
def cli() -> None:
    """Read records again on two corpora, with a new hypothesis on each."""


def first_of_each_cell(rows: list[dict], per_cell: int) -> list[str]:
    """Return the first ``per_cell`` records of each cell, in the sample's order.

    A cell is a model and a stored VERIFIED-or-not.

    Args:
        rows: Rows of ``corpus_stability.py judge``, each with ``record``, ``model`` and
            ``stored``.
        per_cell: Number of records to take from each cell.

    Example:
        >>> rows = [{"record": str(i), "model": "m", "stored": s}
        ...         for i, s in enumerate(["VERIFIED", "REJECTED", "VERIFIED"])]
        >>> first_of_each_cell(rows, 1)
        ['0', '1']
    """
    taken: dict[tuple[str, bool], int] = {}
    picked = []
    for row in rows:
        cell = (row["model"], row["stored"] == "VERIFIED")
        if taken.get(cell, 0) < per_cell:
            taken[cell] = taken.get(cell, 0) + 1
            picked.append(row["record"])
    return picked


def units(work: Path) -> dict[str, str]:
    """Return each unit's name and its record path, from ``work/units.json``.

    Args:
        work: The study's work directory.
    """
    return json.loads((work / "units.json").read_text())


@cli.command()
@click.option(
    "--sample",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="The rows of `corpus_stability.py judge`, in the sample's order.",
)
@WORK
@click.option("--per-cell", default=4, show_default=True)
def select(sample: Path, work: Path, per_cell: int) -> None:
    """Write ``work/units.json``: the first ``per_cell`` records of each cell.

    Args:
        sample: JSONL rows of the corpus comparison.
        work: The study's work directory.
        per_cell: Number of records per model and per stored VERIFIED-or-not.
    """
    rows = [json.loads(line) for line in sample.read_text().splitlines()]
    picked = first_of_each_cell(rows, per_cell)
    work.mkdir(parents=True, exist_ok=True)
    named = {f"u{i:02d}": record for i, record in enumerate(picked)}
    (work / "units.json").write_text(json.dumps(named, indent=1) + "\n")
    click.echo(f"{len(named)} units")


def _run(args: list[str]) -> str:
    """Run ``open-interpretability`` with ``args``, and return ``ok`` or the error's end.

    Args:
        args: The command-line arguments after the program name.
    """
    done = subprocess.run(cli_command(args), capture_output=True, text=True)
    return "ok" if done.returncode == 0 else f"failed: {done.stderr[-400:]}"


@cli.command()
@WORK
@ARM
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
def scan(work: Path, arm: str, corpus: Path, device: str) -> None:
    """Scan each unit on ``corpus`` as its record was scanned, and write the proposer's prompt.

    Args:
        work: The study's work directory.
        arm: The arm, which names the unit's subdirectory.
        corpus: Corpus JSONL path to scan.
        device: Compute device name for the audit command.
    """
    from openinterpretability.core.schemas import AuditRecord

    for unit, record_path in units(work).items():
        out = work / unit / arm / "ev.json"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        record = AuditRecord.model_validate_json(Path(record_path).read_bytes())
        status = _run([*audit_args(record, corpus, device), "--evidence-out", str(out)])
        click.echo(f"{unit}/{arm}: {status}", err=True)


@cli.command()
@WORK
@ARM
@REVIEWS
@click.option("--agent-model", required=True, help="The proposer, as it reported itself.")
def submit(work: Path, arm: str, reviews: Path, agent_model: str) -> None:
    """Make each answered hypothesis a submission, and write the reviewer's prompt.

    A unit that has a submission but no prompt gets only the prompt.

    Args:
        work: The study's work directory.
        arm: The arm, which names the unit's subdirectory.
        reviews: The directory of every reading's review.
        agent_model: The proposer's model name, recorded in the submission.
    """
    for unit in units(work):
        d, prompt = work / unit / arm, review_dir(reviews, unit, arm) / "review.prompt.md"
        if prompt.exists() or not (d / "ev.hypothesis.json").exists():
            continue
        status = "ok"
        if not (d / "submission.json").exists():  # a rerun keeps an earlier submission
            status = _run([
                "audit", "--evidence", str(d / "ev.json"), "--hypothesis",
                str(d / "ev.hypothesis.json"), "--agent-model", agent_model,
                "--out", str(d / "submission.json"),
            ])  # fmt: skip
        if status == "ok":
            prompt.parent.mkdir(parents=True, exist_ok=True)
            status = _run([
                "review", "--audit-file", str(d / "submission.json"), "--n-probes",
                str(N_PROBES), "--emit-prompt", str(prompt),
            ])  # fmt: skip
        click.echo(f"{unit}/{arm}: {status}", err=True)


@cli.command()
@WORK
@ARM
@REVIEWS
@click.option("--agent-model", required=True, help="The reviewer, as it reported itself.")
def measure(work: Path, arm: str, reviews: Path, agent_model: str) -> None:
    """Measure each answered probe set on its submission, and write ``result.json``.

    Args:
        work: The study's work directory.
        arm: The arm, which names the unit's subdirectory.
        reviews: The directory of every reading's review.
        agent_model: The reviewer's model name, for the independence check.
    """
    from null_calibration import review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import NeuronAuditSubmission

    # Load each model once: all units of one model share its runner.
    runners: dict[str, object] = {}
    for unit in units(work):
        # Skip a unit that is done, or whose reviewer has not answered yet, so a rerun resumes.
        d, answer = work / unit / arm, review_dir(reviews, unit, arm) / "review.probes.json"
        if (d / "result.json").exists() or not answer.exists():
            continue
        sub = _submission(NeuronAuditSubmission, d / "submission.json")
        probes = ProbeSet.model_validate_json(answer.read_text()).probes
        model = sub.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        result = review_probes(sub, runners[model], probes, agent_model)
        result |= {"proposer": sub.submitting_agent_model, "reviewer": agent_model}
        (d / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        click.echo(f"{unit}/{arm} {sub.identifier}: {result['outcome']}")


def _submission(schema, path: Path):
    """Return the submission in ``path``, which holds a submission or a record with one.

    Args:
        schema: The ``NeuronAuditSubmission`` class.
        path: JSON file that ``audit --out`` wrote.
    """
    data = json.loads(path.read_text())
    return schema.model_validate(data.get("submission", data))


def disagreement(pairs: list[tuple[bool, bool]]) -> dict:
    """Return how many pairs differ, their share and its Wilson 95% interval.

    Args:
        pairs: One pair of VERIFIED-or-not readings per unit.

    Example:
        >>> disagreement([(True, False), (True, True)])["k"]
        1
    """
    from openinterpretability.builder.pages.learned_baseline import wilson

    k, n = sum(a != b for a, b in pairs), len(pairs)
    low, high = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [round(low, 4), round(high, 4)]}  # fmt: skip


def paired_difference(first: list[bool], second: list[bool], n: int = 10_000) -> dict:
    """Return the mean of ``first`` less that of ``second``, with a paired bootstrap 95% interval.

    Each unit gives one item to each list, and the bootstrap resamples units.

    Args:
        first: Per unit, whether the first comparison disagrees.
        second: Per unit, whether the second comparison disagrees.
        n: Number of bootstrap resamples, drawn with seed 0.

    Example:
        >>> paired_difference([True, True], [False, False], n=10)["difference"]
        1.0
    """
    diffs = [int(a) - int(b) for a, b in zip(first, second, strict=True)]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    low, high = means[int(0.025 * n)], means[int(0.975 * n) - 1]
    return {
        "difference": round(sum(diffs) / len(diffs), 4),
        "ci95": [round(low, 4), round(high, 4)],
    }


def summary(rows: list[dict]) -> dict:
    """Return the study's statistics from its rows: the disagreements and the corpus effect.

    Args:
        rows: One row per unit with both arms measured, from ``report``.
    """
    own = [r[OWN]["outcome"] == "VERIFIED" for r in rows]
    other = [r[OTHER]["outcome"] == "VERIFIED" for r in rows]
    stored = [r["stored"] == "VERIFIED" for r in rows]
    return {
        "units": len(rows),
        "own_vs_other": disagreement(list(zip(own, other, strict=True))),
        "own_vs_stored": disagreement(list(zip(own, stored, strict=True))),
        "other_vs_stored": disagreement(list(zip(other, stored, strict=True))),
        "corpus_effect": paired_difference(
            [a != b for a, b in zip(own, other, strict=True)],
            [a != b for a, b in zip(own, stored, strict=True)],
        ),
        "verified": {"stored": sum(stored), OWN: sum(own), OTHER: sum(other)},
    }


@cli.command()
@WORK
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def report(work: Path, out: Path) -> None:
    """Write one row per unit with both arms measured, and print the statistics.

    Args:
        work: The study's work directory.
        out: Output JSONL path for the rows.
    """
    from openinterpretability.core.schemas import AuditRecord

    rows = []
    for unit, record_path in units(work).items():
        arms = {arm: work / unit / arm for arm in (OWN, OTHER)}
        if not all((d / "result.json").exists() for d in arms.values()):
            continue
        record = AuditRecord.model_validate_json(Path(record_path).read_bytes())
        row = {"unit": unit, "record": record_path, "slug": record.submission.identifier.slug,
               "model": record.submission.identifier.model_name, "stored": record.verdict.status,
               "stored_hypothesis": record.submission.natural_language_explanation}  # fmt: skip
        for arm, d in arms.items():
            result = json.loads((d / "result.json").read_text())
            hypothesis = json.loads((d / "ev.hypothesis.json").read_text())
            ev = json.loads((d / "ev.json").read_text())
            row[arm] = {
                "outcome": result["outcome"],
                "failed_gates": sorted(g for g, ok in result["gates"].items() if not ok),
                "balanced_accuracy": round(result["balanced_accuracy"], 4),
                "scale": round(max(e["max_activation"] for e in ev["top_examples"]), 6),
                "hypothesis": hypothesis["explanation"],
                "proposer": result["proposer"], "reviewer": result["reviewer"],
            }  # fmt: skip
        rows.append(row)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(json.dumps(summary(rows), indent=1))


if __name__ == "__main__":
    cli()
