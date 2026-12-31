"""Injection recovery with planted neurons (issue #9045, part B of #3565).

``docs/analyses/injection-recovery-planted.md`` gives the method and the result. Part A
(``scripts/injection_recovery.py``) ran synthetic units, whose activations are programs,
so no causal measure applied. Here each plant is a real GPT-2 small neuron that two edits
change:

- Its input column becomes a logistic probe for a label rule (a rank-one edit, as in
  ``scripts/ground_truth.py``).
- Its output row is its own row times a gain ``alpha`` in [0, 1]. ``alpha`` is the largest
  gain for which the edit changes the model's loss on held-out documents by less than
  ``LOSS_TOLERANCE``. The tolerance is fixed here, before any run.

The plants are mixed with real draws under blind names, and the review runs in full,
``evaluate_submission`` with its causal readouts.

    uv run python scripts/injection_planted.py plan       # fit, edit, gate; plan goes to the cache
    uv run python scripts/injection_planted.py scan       # -> ev.json, then `ev.prompt.md`
    # a neuron-proposer answers each ev.prompt.md, measuring only with measure_unit.py
    uv run python scripts/injection_planted.py submit --agent-model ...
    # a neuron-reviewer answers each review.prompt.md, with the token check
    uv run python scripts/injection_planted.py measure --agent-model ...
    uv run python scripts/injection_planted.py judge-prompts   # a judge writes judgement.json
    uv run python scripts/injection_planted.py report > rows.jsonl
    uv run python scripts/injection_planted.py summary > counts.json

The plan is kept outside the repository (``p9045/`` in ``cache_base()``), because it
names each unit's rule.
"""

from __future__ import annotations

import functools
import json
import random
import sys
from pathlib import Path

import click
import torch

import openinterpretability.cli  # noqa: F401  (first: the CLI modules import each other in its order)
from openinterpretability.core.legacy_names import cache_base  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from ground_truth_helpers import (  # noqa: E402
    fit_plants,
    gate_plants,
    split_labels,
    unstudied,
)
from ground_truth_rules import PLANTS  # noqa: E402
from injection_planted_report import (  # noqa: E402,F401  (re-exported)
    causal_row,
    description_of,
    failed_gates,
    tables,
    unit_rows,
)
from injection_recovery import JUDGE_PROMPT  # noqa: E402
from untrained_null import CORPUS, MAX_TOKENS, MODEL, load_plan, pending, window  # noqa: E402

PLAN_DIR = cache_base() / "p9045"
DEFAULT_PLAN = PLAN_DIR / "plan.json"
WEIGHTS = "plants.pt"  # next to the plan: each plant's input column and bias
SEED = 9045
LOSS_TOLERANCE = 0.005  # nats: the largest loss change that one plant's edits may cause
LOSS_DOCUMENTS = 60  # the held-out (odd) documents that the loss is measured on
GAIN_STEPS = 8  # bisection steps of the output gain
REAL_DRAWS = 4  # real GPT-2 neurons mixed in for blinding; not part of the completeness


def choose_gain(loss_change, tolerance: float = LOSS_TOLERANCE, steps: int = GAIN_STEPS) -> float:
    """The largest gain in [0, 1] whose loss change is under ``tolerance``.

    The loss change is taken to grow with the gain, so the search is a bisection. Gain 1
    is kept when it is within the tolerance. Gain 0 is the floor, and it is returned when
    no gain that the search tries is within the tolerance.

    Args:
        loss_change: Function from a gain to the absolute change of the model's loss.
        tolerance: The loss change that a gain must stay under.
        steps: The number of bisection steps.

    Returns:
        The gain, the best one that the search found to be within the tolerance.

    Examples:
        >>> choose_gain(lambda a: 0.001 * a)
        1.0
        >>> round(choose_gain(lambda a: 0.01 * a), 3)
        0.496
        >>> choose_gain(lambda a: 1.0)
        0.0
    """
    if loss_change(1.0) < tolerance:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(steps):
        mid = (low + high) / 2
        if loss_change(mid) < tolerance:
            low = mid
        else:
            high = mid
    return low


def install_edits(run, plants: list[dict], weights: dict) -> None:
    """Write each plant's input column, bias and output gain into the model, in place.

    Args:
        run: The model runner, with GPT-2's weights (Conv1D layout).
        plants: The plants, each with ``layer``, ``neuron``, ``rule`` and ``gain``.
        weights: Each rule's ``(weight, bias)`` input tensors.
    """
    for p in plants:
        fc, out = run.mlp(p["layer"]).c_fc, run.down_proj(p["layer"])
        w, b = weights[p["rule"]]
        fc.weight.data[:, p["neuron"]] = w.to(fc.weight)
        fc.bias.data[p["neuron"]] = b.to(fc.bias)
        out.weight.data[p["neuron"]] *= p["gain"]


@torch.no_grad()
def mean_loss(run, docs) -> float:
    """The model's mean next-token loss over ``docs``, in nats per token.

    Args:
        run: The model runner.
        docs: Token id lists.

    Returns:
        The loss, each token weighted alike.
    """
    total = count = 0
    for ids in docs:
        x = torch.tensor([ids], device=run.device)
        total += float(run.model(input_ids=x, labels=x).loss) * (len(ids) - 1)
        count += len(ids) - 1
    return total / count


def edit_loss_change(run, docs, base: float, plant: dict, weights: dict) -> float:
    """The loss change of one plant's edits alone, with the model restored after.

    Args:
        run: The model runner, with no plant installed.
        docs: The held-out documents.
        base: The unedited model's loss on ``docs``.
        plant: The plant, with its ``gain`` set.
        weights: Each rule's ``(weight, bias)`` input tensors.

    Returns:
        The absolute change of the loss.
    """
    fc, out = run.mlp(plant["layer"]).c_fc, run.down_proj(plant["layer"])
    n = plant["neuron"]
    saved = fc.weight.data[:, n].clone(), fc.bias.data[n].clone(), out.weight.data[n].clone()
    try:
        install_edits(run, [plant], weights)
        return abs(mean_loss(run, docs) - base)
    finally:
        fc.weight.data[:, n], fc.bias.data[n], out.weight.data[n] = saved


@functools.cache
def planted_runner(plan_file: Path = DEFAULT_PLAN, device: str = "auto"):
    """GPT-2 small with every plant of ``plan_file`` installed.

    Args:
        plan_file: The plan file.
        device: The device to load the model on.

    Returns:
        The model runner, with the edits written in.
    """
    from openinterpretability.cli import _load_runner

    run = _load_runner(MODEL, device, "float32")
    installed = [p for p in load_plan(plan_file)["plants"] if not p.get("real")]
    install_edits(run, installed, torch.load(plan_file.parent / WEIGHTS))
    return run


def real_draws(rng: random.Random, taken: set) -> list[dict]:
    """Pick ``REAL_DRAWS`` unstudied GPT-2 neurons that no plant uses.

    Args:
        rng: The seeded generator.
        taken: The (layer, neuron) pairs in use. It grows with each pick.

    Returns:
        One plant-shaped entry per draw, marked ``real``.
    """
    draws = []
    for i in range(REAL_DRAWS):
        while (pick := (layer := rng.randrange(12), unstudied(layer, rng))) in taken:
            pass
        taken.add(pick)
        draws.append({"rule": f"real_{i}", "layer": layer, "neuron": pick[1], "passed": True,
                      "real": True})  # fmt: skip
    return draws


@click.group()
def cli() -> None:
    """Injection recovery with planted neurons (docs/analyses/injection-recovery-planted.md)."""


@cli.command()
@click.option("--out", default=DEFAULT_PLAN, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--work-dir", default="exchange/p9045", type=click.Path(path_type=Path))
def plan(out, work_dir):
    """Fit, edit and gate the plants, add real draws, and fix each unit's blind name.

    Args:
        out: The plan file to write.
        work_dir: The folder for the units' files.
    """
    from ground_truth_gate import GATE

    from openinterpretability.cli import _load_runner

    rng = random.Random(SEED)
    run = _load_runner(MODEL, "auto", "float32")
    specs = [s for s in PLANTS if s[0] not in CONTEXT_PLANTS]
    docs, fit, labels = split_labels(run, [r for r, _, _ in specs])
    plants, weights = fit_plants(run, docs, labels, fit, rng, specs)
    held = [ids for i, ids in enumerate(docs) if i % 2][:LOSS_DOCUMENTS]
    base = mean_loss(run, held)
    for p in plants:
        p["gain"] = choose_gain(
            lambda a, p=p: edit_loss_change(run, held, base, p | {"gain": a}, weights)
        )
        p["loss_change"] = edit_loss_change(run, held, base, p, weights)
        click.echo(f"{p['rule']}: gain {p['gain']:.3f}, loss change {p['loss_change']:.5f}")
    install_edits(run, plants, weights)
    joint = abs(mean_loss(run, held) - base)
    gate_plants(run, docs, labels, ~fit, plants)
    taken = {(p["layer"], p["neuron"]) for p in plants}
    plants += real_draws(rng, taken)
    audited = [p for p in plants if p["passed"]]
    rng.shuffle(audited)
    units = [
        {"name": f"u{i:02d}", "dir": str(work_dir / f"u{i:02d}")}
        | {k: p[k] for k in ("rule", "layer", "neuron")}
        for i, p in enumerate(audited)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out.parent / WEIGHTS)
    out.write_text(json.dumps({"seed": SEED, "gate": GATE, "tolerance": LOSS_TOLERANCE,
                               "joint_loss_change": joint, "plants": plants, "units": units},
                              indent=2))  # fmt: skip
    click.echo(f"Wrote {len(units)} units ({len(plants) - REAL_DRAWS} plants) to {out}")
    click.echo(f"All plants together change the loss by {joint:.5f} nats")


# The context rules did not pass #3201's gate: one linear read of one layer does not hold them.
CONTEXT_PLANTS = {"after_title", "in_quotes", "line_start"}


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
def scan(plan_file, names):
    """Scan units and write their evidence (ev.json), or outcome.json on a stop.

    Args:
        plan_file: The plan file.
        names: The units to scan.
    """
    from openinterpretability.cli.auditing.cli_evidence import write_evidence
    from openinterpretability.scans.evidence import ScanRequest, Unauditable, scan_evidence

    for unit in pending(load_plan(plan_file), names, "", ("ev.json", "outcome.json")):
        out = Path(unit["dir"])
        out.mkdir(parents=True, exist_ok=True)
        # The scan reads the planted model, so a plant's evidence shows its edited input column.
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
            evidence = scan_evidence(planted_runner(plan_file), request)
        except Unauditable as exc:
            outcome = exc.draw.outcome if exc.draw else "unauditable"
            (out / "outcome.json").write_text(json.dumps({"outcome": outcome}))
            click.echo(f"{unit['name']}: {outcome}")
            continue
        write_evidence(evidence, out / "ev.json")
        click.echo(f"{unit['name']}: scanned")


@cli.command()
@click.argument("unit_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("texts", nargs=-1, required=True)
@click.option("--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True))
def strengths(unit_dir, texts, plan_file):
    """The proposer's measuring tool: each text's per-token activations and its peak.

    Args:
        unit_dir: The unit's folder.
        texts: The texts to measure.
        plan_file: The plan file.
    """
    from untrained_null import print_strengths

    print_strengths(unit_dir, texts, planted_runner(Path(plan_file), "cpu"))


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The proposer's model, as recorded.")
def submit(plan_file, names, agent_model):
    """Build each submission on the planted model, and write the reviewer's prompt.

    Args:
        plan_file: The plan file.
        names: The units to submit.
        agent_model: The proposer's model.
    """
    from untrained_null import build_and_write

    for unit in pending(load_plan(plan_file), names, "ev.hypothesis.json", ("submission.json",)):
        build_and_write(Path(unit["dir"]), planted_runner(plan_file), agent_model)


def review_unit(out: Path, run, agent_model: str) -> str:
    """Review the unit in ``out`` in full, causal readouts included, and write result.json.

    Invalid probes are left for the reviewer to fix, so the other units go ahead.

    Args:
        out: Unit directory holding ``submission.json`` and ``review.probes.json``.
        run: The planted model runner.
        agent_model: The reviewer's model, as recorded.

    Returns:
        The outcome.
    """
    from openinterpretability.agents.reviewer import ProbeSet, evaluate_submission
    from openinterpretability.core.schemas import NeuronAuditSubmission

    # An invalid probe set is a reviewer's error, so the unit waits and the others go ahead.
    sub = NeuronAuditSubmission.model_validate_json((out / "submission.json").read_text())
    try:
        probes = ProbeSet.model_validate_json((out / "review.probes.json").read_text()).probes
    except ValueError as exc:
        click.echo(f"{out.name}: invalid probes, skipped: {exc}", err=True)
        return "INVALID_PROBES"
    verdict = evaluate_submission(sub, run, probes, agent_model, wire=False)
    metrics = verdict.metrics
    result = {
        "outcome": verdict.status,
        "failed_gates": failed_gates(metrics.gates),
        "gates": metrics.gates,
        "specificity": metrics.specificity,
        "sensitivity": metrics.sensitivity,
        "balanced_accuracy": metrics.balanced_accuracy,
    } | causal_row(verdict)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return verdict.status


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The reviewer's model, as recorded.")
def measure(plan_file, names, agent_model):
    """Review each unit in full on the planted model (result.json).

    Args:
        plan_file: The plan file.
        names: The units to review.
        agent_model: The reviewer's model.
    """
    for unit in pending(load_plan(plan_file), names, "review.probes.json", ("result.json",)):
        outcome = review_unit(Path(unit["dir"]), planted_runner(plan_file), agent_model)
        click.echo(f"{unit['name']}: {outcome}")


@cli.command("judge-prompts")
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def judge_prompts(plan_file):
    """Write judge.prompt.md for each plant with a submission and no judgement.

    Args:
        plan_file: The plan file.
    """
    for unit in load_plan(plan_file)["units"]:
        out = Path(unit["dir"])
        if unit["rule"].startswith("real_") or not (out / "submission.json").exists():
            continue
        if (out / "judgement.json").exists():
            continue
        sub = json.loads((out / "submission.json").read_text())
        (out / "judge.prompt.md").write_text(
            JUDGE_PROMPT.format(
                rule=description_of(unit["rule"]),
                explanation=sub["natural_language_explanation"],
                path=(out / "judgement.json").resolve(),
            )
        )
        click.echo(out / "judge.prompt.md")


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def report(plan_file):
    """One JSON line per unit: its plant data, outcome, causal scores and explanation.

    Args:
        plan_file: The plan file.
    """
    for row in unit_rows(load_plan(plan_file)):
        click.echo(json.dumps(row))


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def summary(plan_file):
    """Completeness by gate, with Wilson intervals, and the failed gates of each unit.

    Args:
        plan_file: The plan file.
    """
    plan = load_plan(plan_file)
    click.echo(json.dumps(tables(plan, unit_rows(plan)), indent=1))


if __name__ == "__main__":
    cli()
