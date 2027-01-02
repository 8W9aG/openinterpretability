"""The untrained-model null (issue #3202, ``docs/analyses/untrained-null.md``).

Does the protocol verify units of a model that learned nothing? Each pair is one GPT-2
small positive pole, audited twice. One audit uses the trained weights. The other uses a
randomly initialised copy of the same architecture (``from_config``, seed 0). Both arms
run the whole pipeline: scan, proposer, reviewer and the measured verdict. Units are shuffled under
opaque names, and every prompt names GPT-2, so neither agent is told the arm.

    uv run python scripts/untrained_null.py plan --pairs 20 --out $S/plan.json
    # issue #3794: plan --seed 3794 --init-seed 1 --work-dir exchange/p3794
    uv run python scripts/untrained_null.py scan --plan $S/plan.json        # -> ev.prompt.md
    # a neuron-proposer answers each ev.hypothesis.json, measuring only with `strengths`
    uv run python scripts/untrained_null.py submit --plan $S/plan.json --agent-model ...
    # a neuron-reviewer answers each review.probes.json
    uv run python scripts/untrained_null.py measure --plan $S/plan.json --agent-model ...
    uv run python scripts/untrained_null.py report --plan $S/plan.json > rows.jsonl

``$S`` should be outside the repository, because the plan says which unit is in which arm.
Proposers measure with ``scripts/measure_unit.py``, whose name says nothing of the study.
"""

from __future__ import annotations

import functools
import json
import random
import sys
from pathlib import Path

import click

import openinterpretability.cli  # noqa: F401  (first: the CLI modules import each other in its order)
from openinterpretability.core.legacy_names import cache_base  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

MODEL = "openai-community/gpt2"
ARMS = ("trained", "untrained")
LAYERS, WIDTH = 12, 3072
INIT_SEED = 0  # the untrained arm's weights in #3202; a plan can name another (#3794)
CORPUS = Path("corpus.jsonl")
MAX_TOKENS = 200_000  # the scan sample of protocol 0.7 and later
N_PROBES = 30


def study_plan(unit_dir: Path) -> Path:
    """The plan of the study that holds ``unit_dir``: ``<cache>/<study dir name>/plan.json``.

    The plan is outside the repo, so a proposer's prompt need not name the file that holds
    the arms. The study directory (for example ``exchange/p3794``) gives its name.

    Args:
        unit_dir: One unit's directory, inside the study directory.
    """
    return cache_base() / unit_dir.resolve().parent.name / "plan.json"


def init_seed(plan: dict) -> int:
    """The untrained arm's init seed. A plan from before #3794 has none, so it is INIT_SEED.

    Args:
        plan: The study's plan, as ``load_plan`` reads it.
    """
    return plan.get("init_seed", INIT_SEED)


@functools.cache
def runner(arm: str, device: str = "auto", seed: int = INIT_SEED):
    """The model runner of ``arm``: GPT-2's trained weights, or fresh ones from ``seed``.

    Args:
        arm: Study arm name, either ``"trained"`` or ``"untrained"``.
        device: Torch device name or ``"auto"`` for model placement.
        seed: Random seed for initializing the untrained model weights.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.random_init import random_init_runner

    trained = _load_runner(MODEL, device, "float32")
    if arm == "trained":
        return trained
    return random_init_runner(MODEL, trained.tokenizer, seed, trained.device)


def window(model: str = MODEL) -> int | None:
    """The scan window that pyproject.toml configures for ``model``, as the registry's audits use.

    Args:
        model: The model's name. The default is GPT-2 small.
    """
    from openinterpretability.planning.planner import configured_windows

    return configured_windows().get(model)


def load_plan(path: Path) -> dict:
    """The plan file as a dict.

    Args:
        path: Path to the study plan JSON file.
    """
    return json.loads(path.read_text())


def pending(plan: dict, names, needs: str, makes: tuple[str, ...]) -> list[dict]:
    """The units named (default: all) that have ``needs`` and none of ``makes`` yet.

    Args:
        plan: Study plan dictionary loaded from JSON.
        names: Unit names to filter to, or empty to include all units.
        needs: Required input filename in each unit directory, or empty.
        makes: Output filenames whose presence marks a unit done.
    """
    units = [u for u in plan["units"] if not names or u["name"] in names]
    done = [u for u in units if any((Path(u["dir"]) / m).exists() for m in makes)]
    ready = [u for u in units if not needs or (Path(u["dir"]) / needs).exists()]
    return [u for u in ready if names or u not in done]


@click.group()
def cli() -> None:
    """The untrained-model null (docs/analyses/untrained-null.md)."""


@cli.command()
@click.option("--pairs", default=20, show_default=True)
@click.option("--seed", default=3202, show_default=True)
@click.option("--init-seed", "seed_init", default=INIT_SEED, show_default=True)
@click.option("--work-dir", default="exchange/p3202", type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def plan(pairs, seed, seed_init, work_dir, out):
    """Draw (layer, neuron) pairs and shuffle both arms into opaque unit names.

    Draws use uniform selection over layers then neurons.

    Args:
        pairs: Number of random (layer, neuron) pairs to sample.
        seed: Random seed for sampling pairs and shuffling units.
        seed_init: Random seed stored for initializing untrained arm weights.
        work_dir: Base directory for unit subdirectories.
        out: Output path for the generated plan JSON file.
    """
    rng = random.Random(seed)
    draws = sorted({(rng.randrange(LAYERS), rng.randrange(WIDTH)) for _ in range(pairs)})
    units = [{"arm": a, "layer": la, "neuron": n} for la, n in draws for a in ARMS]
    rng.shuffle(units)
    for i, unit in enumerate(units):
        unit |= {"name": f"u{i:02d}", "dir": str(work_dir / f"u{i:02d}")}
    out.write_text(json.dumps({"seed": seed, "init_seed": seed_init, "units": units}, indent=2))
    click.echo(f"Wrote {len(units)} units to {out}")


@cli.command()
@click.option("--plan", "plan_file", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
def scan(plan_file, names):
    """Scan units and write their proposer prompts (ev.prompt.md), or outcome.json on a stop.

    Args:
        plan_file: Path to the study plan JSON file.
        names: Unit names to scan, or empty for all pending units.
    """
    from openinterpretability.cli.auditing.cli_evidence import write_evidence
    from openinterpretability.scans.evidence import ScanRequest, Unauditable, scan_evidence

    plan = load_plan(plan_file)
    for unit in pending(plan, names, "", ("ev.json", "outcome.json")):
        out = Path(unit["dir"])
        out.mkdir(parents=True, exist_ok=True)
        request = ScanRequest(
            model_name=MODEL,
            layer=unit["layer"],
            neuron=unit["neuron"],
            pole="positive",
            corpus=CORPUS,
            max_tokens=MAX_TOKENS,
            dtype="float32",
            window_tokens=window(),
        )
        try:
            evidence = scan_evidence(runner(unit["arm"], "auto", init_seed(plan)), request)
        except Unauditable as exc:
            outcome = exc.draw.outcome if exc.draw else "unauditable"
            (out / "outcome.json").write_text(json.dumps({"outcome": outcome}))
            click.echo(f"{unit['name']}: {outcome}")
            continue
        write_evidence(evidence, out / "ev.json")


@cli.command()
@click.argument("unit_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("texts", nargs=-1, required=True)
@click.option(
    "--plan",
    "plan_file",
    default=None,
    help="Default: the study's plan in the cache directory (study_plan).",
    type=click.Path(exists=True, path_type=Path),
)
def strengths(unit_dir, texts, plan_file):
    """The proposer's measuring tool: each text's per-token activations and its peak.

    The peak is a fraction of the unit's own scale, from its ev.json. So it does not
    say which arm the unit is in. It runs on the CPU.

    Args:
        unit_dir: Directory for the target unit.
        texts: Input strings to measure per-token activations on.
        plan_file: Optional path to the study plan JSON file.
    """
    plan = load_plan(plan_file or study_plan(unit_dir))
    arm = next(u["arm"] for u in plan["units"] if Path(u["dir"]).resolve() == unit_dir.resolve())
    print_strengths(unit_dir, texts, runner(arm, "cpu", init_seed(plan)))


def print_strengths(unit_dir: Path, texts, run) -> None:
    """Print each text's peak and per-token values on ``run``, as fractions of the scale.

    The scale is the unit's own, from its ev.json, so the numbers do not say which model
    or arm the unit is in.

    Args:
        unit_dir: Directory containing ``ev.json`` for the target unit.
        texts: Input strings to measure per-token activations on.
        run: Loaded model runner for the unit's arm.
    """
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness.units import unit_of

    evidence = ScanEvidence.model_validate_json((unit_dir / "ev.json").read_text())
    skip = bool(evidence.first_token_floor)
    unit = unit_of(evidence.identifier, None, None, skip)
    scale = evidence.top_examples[0].max_activation
    for text in texts:
        values = unit.strengths(run, text)[0].tolist()
        tokens = [run.tokenizer.decode([i]) for i in run.tokenizer(text)["input_ids"]]
        peak = max(values[int(skip) :], default=0.0)
        click.echo(f"{peak / scale:.3f} of scale: {text!r}")
        click.echo(
            "   " + " ".join(f"{t!r}:{v / scale:.2f}" for t, v in zip(tokens, values, strict=True))
        )


@cli.command()
@click.option("--plan", "plan_file", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The proposer's model, as recorded.")
def submit(plan_file, names, agent_model):
    """Build each submission on its arm's weights, and write the reviewer's prompt.

    Args:
        plan_file: Path to the study plan JSON file.
        names: Unit names to submit, or empty for all pending units.
        agent_model: Proposer model identifier to record in the submission.
    """
    plan = load_plan(plan_file)
    for unit in pending(plan, names, "ev.hypothesis.json", ("submission.json",)):
        run = runner(unit["arm"], "auto", init_seed(plan))
        build_and_write(Path(unit["dir"]), run, agent_model)


def build_and_write(out: Path, run, agent_model: str) -> None:
    """Build the submission in ``out`` from its draft on ``run``, and write the review prompt.

    Args:
        out: Unit directory holding ``ev.json`` and ``ev.hypothesis.json``.
        run: Loaded model runner for the unit's arm.
        agent_model: Proposer model identifier to record in the submission.
    """
    from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent
    from openinterpretability.cli.auditing.cli_review import write_review_prompt
    from openinterpretability.cli.auditing.cli_submission import build_submission
    from openinterpretability.core.schemas import ScanEvidence

    evidence = ScanEvidence.model_validate_json((out / "ev.json").read_text())
    draft = HypothesisDraft.model_validate_json((out / "ev.hypothesis.json").read_text())
    submission = build_submission(ProposerAgent(agent_model), draft, run, evidence)
    (out / "submission.json").write_text(submission.model_dump_json(indent=2))
    write_review_prompt(submission, out / "review.prompt.md", N_PROBES, False)


@cli.command()
@click.option("--plan", "plan_file", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The reviewer's model, as recorded.")
def measure(plan_file, names, agent_model):
    """Run each review's probes on its arm and decide (result.json), as today's policy does.

    Args:
        plan_file: Path to the study plan JSON file.
        names: Unit names to measure, or empty for all pending units.
        agent_model: Reviewer model identifier to record in the result.
    """
    plan = load_plan(plan_file)
    for unit in pending(plan, names, "review.probes.json", ("result.json",)):
        run = runner(unit["arm"], "auto", init_seed(plan))
        outcome = measure_unit_dir(Path(unit["dir"]), run, agent_model)
        click.echo(f"{unit['name']}: {outcome}")


def measure_unit_dir(out: Path, run, agent_model: str) -> str:
    """Measure the probes in ``out`` on ``run`` and write result.json. Return the outcome.

    Invalid probes are left for the reviewer to fix, so the other units go ahead.

    Args:
        out: Unit directory holding ``submission.json`` and ``review.probes.json``.
        run: Loaded model runner for the unit's arm.
        agent_model: Reviewer model identifier to record in the result.
    """
    from null_calibration import review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core.schemas import NeuronAuditSubmission

    sub = NeuronAuditSubmission.model_validate_json((out / "submission.json").read_text())
    try:
        probes = ProbeSet.model_validate_json((out / "review.probes.json").read_text()).probes
    except ValueError as exc:
        click.echo(f"{out.name}: invalid probes, skipped: {exc}", err=True)
        return "INVALID_PROBES"
    result = review_probes(sub, run, probes, agent_model)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result["outcome"]


@cli.command()
@click.option("--plan", "plan_file", required=True, type=click.Path(exists=True, path_type=Path))
def report(plan_file):
    """One JSON line per unit: its arm, its outcome and the hypothesis.

    Args:
        plan_file: Path to the study plan JSON file.
    """
    for unit in load_plan(plan_file)["units"]:
        out = Path(unit["dir"])
        row = {k: unit[k] for k in ("name", "arm", "layer", "neuron")}
        for file in ("outcome.json", "result.json"):
            if (out / file).exists():
                row |= json.loads((out / file).read_text())
        if (out / "submission.json").exists():
            sub = json.loads((out / "submission.json").read_text())
            row["explanation"] = sub["natural_language_explanation"]
        click.echo(json.dumps(row))


def fisher_one_sided(a: int, b: int, c: int, d: int) -> float:
    """P(at least ``a`` successes in row 1) for the 2×2 table [[a, b], [c, d]], margins fixed.

    Args:
        a: Success count in row 1.
        b: Failure count in row 1.
        c: Success count in row 2.
        d: Failure count in row 2.
    """
    from math import comb

    n1, k, n = a + b, a + c, a + b + c + d
    return sum(comb(k, i) * comb(n - k, n1 - i) for i in range(a, min(n1, k) + 1)) / comb(n, n1)


@cli.command()
@click.option("--plan", "plan_file", required=True, type=click.Path(exists=True, path_type=Path))
def summary(plan_file):
    """Per arm: units, scan stops, VERIFIED and probe-verified counts, and the Fisher test.

    Args:
        plan_file: Path to the study plan JSON file.
    """
    from null_calibration import wilson

    arms: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for unit in load_plan(plan_file)["units"]:
        out = Path(unit["dir"])
        result = out / "result.json"
        row = json.loads(result.read_text()) if result.exists() else {"outcome": "UNMEASURED"}
        if (out / "outcome.json").exists():
            row = {"outcome": "STOPPED"}
        arms[unit["arm"]].append(row)
    table = {}
    for arm, rows in arms.items():
        measured = [r for r in rows if r["outcome"] not in ("STOPPED", "UNMEASURED")]
        verified = sum(r["outcome"] == "VERIFIED" for r in measured)
        probe = sum(bool(r.get("probe_verified")) for r in measured)
        accuracy = [
            r["balanced_accuracy"] for r in measured if r.get("balanced_accuracy") is not None
        ]
        table[arm] = {
            "units": len(rows),
            "measured": len(measured),
            "verified": verified,
            "verified_interval": wilson(verified, len(measured)),
            "probe_verified": probe,
            "mean_balanced_accuracy": sum(accuracy) / len(accuracy) if accuracy else None,
            "outcomes": {
                o: sum(r["outcome"] == o for r in rows) for o in {r["outcome"] for r in rows}
            },
        }
    t, u = table["trained"], table["untrained"]
    table["fisher_p_trained_more"] = fisher_one_sided(
        t["verified"], t["measured"] - t["verified"], u["verified"], u["measured"] - u["verified"]
    )
    click.echo(json.dumps(table, indent=1))


if __name__ == "__main__":
    cli()
