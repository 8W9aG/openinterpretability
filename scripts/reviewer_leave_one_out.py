"""Which false hypotheses only one reviewer's probes catch (issue #8698).

``reviewer_false_positives.py`` could not answer the leave-one-out question. Each stored false
hypothesis has the probes of one reviewer only. Here several reviewers review every unit.
A unit is a VERIFIED hypothesis of neuron A, paired with neuron B. B is the most-correlated
partner of A in A's stored scan, with A's pole. A's hypothesis is partly right about B, so
reviewers may differ on it. Each reviewer gets A's hypothesis with B's scan and writes new
probes. The script measures them on B (``docs/analyses/reviewer-leave-one-out.md``).

    uv run python scripts/reviewer_leave_one_out.py prepare
    # each exchange/leave-one-out/sNN/<reviewer>/review.prompt.md is answered in
    # review.probes.json, by the neuron-reviewer subagent of that reviewer's model
    uv run python scripts/reviewer_leave_one_out.py measure
    uv run python scripts/reviewer_leave_one_out.py report \
        --out docs/analyses/reviewer-leave-one-out.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

WORK = Path("exchange/leave-one-out")
# The reviewers, by the name of their directory, and the model that each one records.
REVIEWERS = {
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-6",
    "haiku": "claude-haiku-5-5",
}
# The gates that a reviewer's probes decide (``reviewer-false-positives.md``). The proposer's
# gates are left out, and so is the independence gate: it depends on the proposer's name.
PROBE_GATES = ("specificity", "sensitivity", "beats_confound_baseline")
REUSED = "reused"  # the arm that measures A's own probes on B


def partner_of(submission) -> dict | None:
    """Return A's most-correlated partner with A's pole, as stored, or None if it has none.

    The scan ranks its partners by the lower bound of their co-activation lift. The first
    one with A's pole is the most correlated.

    Args:
        submission: The VERIFIED record's submission.
    """
    ident = submission.identifier
    for partner in submission.correlated_neurons:
        if partner.pole == ident.pole and partner.neuron_idx != ident.neuron_idx:
            return partner.model_dump()
    return None


def caught(row: dict, gates: tuple[str, ...] = PROBE_GATES) -> bool:
    """Return whether the reviewer's probes fail the hypothesis on B (a gate failed).

    Args:
        row: One reviewer's result on one unit, with its ``gates``.
        gates: The gates that count. Default: every probe gate.
    """
    return not all(row["gates"][g] for g in gates)


def verdicts(unit: dict, gates: tuple[str, ...] = PROBE_GATES) -> dict[str, bool]:
    """Return, for each reviewer that measured the unit, whether it caught the hypothesis.

    Args:
        unit: A unit's row, with one result per reviewer in ``arms``.
        gates: The gates that count. Default: every probe gate.
    """
    return {name: caught(arm, gates) for name, arm in unit["arms"].items()}


def leave_one_out(
    units: list[dict], reviewers: list[str], gates: tuple[str, ...] = PROBE_GATES
) -> dict:
    """Return what each reviewer alone catches, and what the others lose without it.

    Only units that every reviewer in ``reviewers`` measured count.

    Args:
        units: The unit rows.
        reviewers: The reviewers to compare.
        gates: The gates that count as a catch. Default: every probe gate.
    """
    full = [u for u in units if all(r in u["arms"] for r in reviewers)]
    flags = {u["unit"]: verdicts(u, gates) for u in full}
    out: dict = {"units": len(full), "reviewers": {}}
    for name in reviewers:
        others = [r for r in reviewers if r != name]
        only = [u for u, f in flags.items() if f[name] and not any(f[r] for r in others)]
        out["reviewers"][name] = {
            "caught": sum(f[name] for f in flags.values()),
            "only": len(only),
            "only_units": sorted(only),
        }
    out["caught_by_all"] = sum(all(f.values()) for f in flags.values())
    out["caught_by_none"] = sum(not any(f.values()) for f in flags.values())
    out["caught_by_some"] = sum(any(f.values()) for f in flags.values())
    out["pairs"] = {
        f"{a}/{b}": sum(f[a] == f[b] for f in flags.values()) for a, b in combinations(reviewers, 2)
    }
    return out


def unit_row(name: str, path: Path, sub, partner: dict, scan) -> dict:
    """Return the unit's fields: A's identity, B, and how far A's top examples and B's overlap.

    Args:
        name: The unit's directory name.
        path: The record of A's VERIFIED hypothesis.
        sub: A's submission.
        partner: B, as stored in A's scan.
        scan: The scan of B.
    """
    ident = sub.identifier
    top_a = {e.text for e in sub.top_examples}
    top_b = {e.text for e in scan.examples}
    return {
        "unit": name,
        "record": str(path),
        "model": ident.model_name,
        "layer": ident.layer,
        "neuron": ident.neuron_idx,
        "pole": ident.pole,
        "partner": partner,
        "top_example_overlap": len(top_a & top_b),
        "top_examples": len(top_b),
    }


@click.group()
def cli() -> None:
    """Leave-one-out over reviewers on partner swaps."""


@cli.command()
@click.option("--wiki", default="wiki/experiments", type=click.Path(exists=True, path_type=Path))
@click.option("--models", multiple=True, help="Models to sample from. Default: all.")
@click.option("--n", default=40, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(exists=True, path_type=Path))
@click.option("--device", default="auto", show_default=True)
def prepare(wiki, models, n, seed, corpus, device):  # long-function: one ordered pass per unit
    """Pair VERIFIED neurons with their partners, scan each partner, write the prompts.

    Args:
        wiki: Directory tree of audit records.
        models: Model names to sample from, or none for all.
        n: Number of units to keep.
        seed: Random seed for the sample.
        corpus: The corpus file for records not scanned on the built-in sample.
        device: The device the model runs on.
    """
    from null_calibration import (
        _NoPartners,
        null_submission,
        scan_request,
        scan_texts,
        verified_units,
    )

    import openinterpretability.harness.scan
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.auditing.cli_evidence import open_scan_cache
    from openinterpretability.cli.auditing.cli_review import write_review_prompt
    from openinterpretability.scans.evidence import (
        Unauditable,
        check_default_on,
        read_corpus,
        run_scan,
    )

    # A's stored partners pick B, so the scan of B must not search for partners again.
    openinterpretability.harness.scan.PartnerSearch = _NoPartners
    pairs = [(p, r) for p, r in verified_units(wiki, set(models)) if partner_of(r.submission)]
    random.Random(seed).shuffle(pairs)
    builtin = read_corpus(None)[2]
    cache, samples, runners = open_scan_cache(True), {}, {}
    kept, dropped = 0, Counter()
    for path, record in pairs:
        if kept == n:
            break
        sub = record.submission
        ident = sub.identifier
        partner = partner_of(sub)
        out = WORK / f"s{kept:02d}"
        if (out / "unit.json").exists():
            kept += 1
            continue
        if ident.model_name not in runners:
            runners[ident.model_name] = _load_runner(ident.model_name, device, "float32")
        run = runners[ident.model_name]
        null = ident.model_copy(update={"neuron_idx": partner["neuron_idx"]})
        click.echo(f"scanning {ident} -> N{null.neuron_idx}", err=True)
        source = None if sub.provenance.corpus_sha256 == builtin else corpus
        request = scan_request(sub, null, source)
        scan = run_scan(run, request, null, None, scan_texts(run, request, samples), cache)
        if not scan.examples or scan.examples[0].max_activation <= 0:
            dropped["dead"] += 1
            continue
        try:
            check_default_on(null, scan.values, scan.examples[0].max_activation)
        except Unauditable:
            dropped["default_on"] += 1
            continue
        swapped = null_submission(sub, null, scan).model_copy(
            update={"input_attribution": None, "vocabulary_lens": None, "opposite_pole": None}
        )
        out.mkdir(parents=True, exist_ok=True)
        (out / "submission.json").write_text(swapped.model_dump_json(indent=2))
        unit = unit_row(out.name, path, sub, partner, scan)
        (out / "unit.json").write_text(json.dumps(unit))
        for name in REVIEWERS:
            write_review_prompt(swapped, out / name / "review.prompt.md", 20, False)
        kept += 1
    click.echo(f"{kept} units; dropped {dict(dropped)}")


def _measure_arm(unit: dict, sub, runner, name: str, where: Path, out: Path) -> None:
    """Measure one arm of one unit on B, and write its result.

    Args:
        unit: The unit's fields.
        sub: B's submission.
        runner: The model runner.
        name: A reviewer's name, or ``REUSED`` for A's own probes.
        where: The directory of the reviewer's probes.
        out: The unit's directory.
    """
    from null_calibration import probes_from_verdict, review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core.schemas import AuditRecord

    if name == REUSED:
        record = AuditRecord.model_validate_json(Path(unit["record"]).read_text())
        probes = probes_from_verdict(record.verdict)
        model_name = record.verdict.reviewer_agent_model
        target = out / "reused.json"
    else:
        try:
            probes = ProbeSet.model_validate_json((where / "review.probes.json").read_text()).probes
        except ValueError as exc:  # left for the reviewer to fix
            click.echo(f"{out.name}/{name}: invalid probes, skipped: {exc}", err=True)
            return
        model_name = REVIEWERS[name]
        target = where / "result.json"
    result = review_probes(sub, runner, probes, model_name)
    target.write_text(json.dumps(result, indent=2))
    click.echo(f"{out.name}/{name} {sub.identifier}: {result['outcome']}")


@cli.command()
def measure():
    """Measure every answered probe set on B (result.json), and A's own probes (reused.json)."""
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import NeuronAuditSubmission

    # One runner per model, loaded on first use: a model's units share it.
    runners: dict[str, object] = {}
    for unit_file in sorted(WORK.glob("s*/unit.json")):
        out = unit_file.parent
        unit = json.loads(unit_file.read_text())
        sub = NeuronAuditSubmission.model_validate_json((out / "submission.json").read_text())
        todo = [
            (name, out / name)
            for name in REVIEWERS
            if (out / name / "review.probes.json").exists()
            and not (out / name / "result.json").exists()
        ]
        if not (out / "reused.json").exists():
            todo.append((REUSED, out))
        if not todo:
            continue
        model = sub.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        for name, where in todo:
            _measure_arm(unit, sub, runners[model], name, where, out)


def load_units() -> list[dict]:
    """Return every measured unit: its fields, its reused-probe arm and its reviewers' arms."""
    units = []
    for unit_file in sorted(WORK.glob("s*/unit.json")):
        out = unit_file.parent
        unit = json.loads(unit_file.read_text())
        arms = {
            name: json.loads((out / name / "result.json").read_text())
            for name in REVIEWERS
            if (out / name / "result.json").exists()
        }
        reused = out / "reused.json"
        units.append(
            unit
            | {"arms": arms, REUSED: json.loads(reused.read_text()) if reused.exists() else None}
        )
    return units


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def report(out):
    """Write one JSON line per unit, then the leave-one-out summary on standard output.

    Args:
        out: Output JSONL file path.
    """
    units = load_units()
    with out.open("w") as fh:
        for unit in units:
            fh.write(json.dumps(unit) + "\n")
    click.echo(f"Wrote {out}")
    summary = {"all probe gates": leave_one_out(units, list(REVIEWERS))}
    for gate in PROBE_GATES:  # a catch by one gate alone
        summary[gate] = leave_one_out(units, list(REVIEWERS), (gate,))
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli()  # pragma: no cover - the script entry point
