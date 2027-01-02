"""Ground-truth calibration (issues #3201 and #3593, ``docs/analyses/ground-truth-calibration.md``).

Does the pipeline's explanation name a neuron's role when the role is known by
construction? Each plant is a GPT-2 small neuron whose input weights are rewritten as a
logistic probe for a label rule over tokens. Its output row is kept, so its vocabulary
lenses look like any neuron's. Every plant lives in one model copy. A plant is audited
only if, on held-out documents, it passes a gate set before any audit.

    uv run python scripts/ground_truth.py plant --out $S/plan.json   # fit, install, gate
    uv run python scripts/ground_truth.py scan --plan $S/plan.json   # -> ev.prompt.md
    # a neuron-proposer answers each ev.hypothesis.json, measuring only with measure_unit.py
    uv run python scripts/ground_truth.py submit --plan $S/plan.json --agent-model ...
    # a neuron-reviewer answers each review.probes.json
    uv run python scripts/ground_truth.py measure --plan $S/plan.json --agent-model ...
    uv run python scripts/ground_truth.py report --plan $S/plan.json > rows.jsonl

``$S`` must be outside the repository, because the plan names each unit's label rule.

The context study (#3593) first screens each context rule at every layer. Then it plants
each rule at the layer whose MLP input holds the rule linearly:

    uv run python scripts/ground_truth.py screen --out $C/screen.json
    uv run python scripts/ground_truth.py plant --study context --screen $C/screen.json \
        --out $C/plan.json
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

from untrained_null import CORPUS, MAX_TOKENS, MODEL, load_plan, pending  # noqa: E402

PLAN_DIR = cache_base() / "p3201"
DEFAULT_PLAN = PLAN_DIR / "plan.json"
WEIGHTS = "plants.pt"  # next to the plan: each plant's input column and bias
SEED = 3201
# The context studies (#3593, #9082): each has its own seed, work directory and plan directory.
STUDIES = {"tokens": ("p3201", SEED), "context": ("p3593", 3593), "context-more": ("p9082", 9082)}
# The studies whose plants are gated alone first, then together (#3593's Deviation). A
# dense plant's output row can shift a later plant's input and fail it.
ISOLATED = {"context", "context-more"}
HEAD_SEED = 9081  # the head study (#9081)

from ground_truth_gate import (  # noqa: E402
    GATE,
    SCREEN_AUROC,
    choose_layers,
    context_specs,
    gate_stable,
)
from ground_truth_head import fit_head, head_slices, probe_inputs, set_head  # noqa: E402
from ground_truth_helpers import (  # noqa: E402, F401
    TARGET_LOGIT,
    all_mlp_inputs,
    documents,
    fit_plants,
    gate_plants,
    install,
    model_score,
    split_labels,
    unstudied,
)
from ground_truth_rules import CONTEXT_STUDIES, HEAD_RULES, PLANTS  # noqa: E402


@functools.cache
def planted_runner(plan_file: Path = DEFAULT_PLAN, device: str = "auto"):
    """GPT-2 small with every plant of ``plan_file`` installed.

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
        device: Target device string for loading the model.
    """
    from openinterpretability.cli import _load_runner

    run = _load_runner(MODEL, device, "float32")
    plan = load_plan(plan_file)
    installed = [p for p in plan["plants"] if p.get("installed", True)]
    install(run, installed, torch.load(plan_file.parent / WEIGHTS))
    return run


@click.group()
def cli() -> None:
    """Ground-truth calibration (docs/analyses/ground-truth-calibration.md)."""


@cli.command()
@click.option(
    "--study",
    type=click.Choice(sorted(CONTEXT_STUDIES)),
    default="context",
    show_default=True,
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def screen(study, out):
    """Fit a probe for each context rule at each layer, and score it on odd documents (AUROC).

    Args:
        study: Context study selecting the rule set to screen.
        out: The file for the table of AUROCs, outside the repository.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.probing import auroc, fit_logistic

    run = _load_runner(MODEL, "auto", "float32")
    rules = [r for r, _ in CONTEXT_STUDIES[study]]
    docs, fit, labels = split_labels(run, rules)
    table: dict[str, list[float]] = {r: [] for r in rules}
    # Collect every layer in one forward pass, then free each layer after fitting its probes.
    xs = all_mlp_inputs(run, docs, range(run.n_layers))
    for layer in range(run.n_layers):
        x = xs.pop(layer)
        for r in rules:
            w, b = fit_logistic(x[fit], labels[r][fit])
            table[r].append(auroc(x[~fit] @ w + b, labels[r][~fit]))
        click.echo(f"L{layer}: " + " ".join(f"{r}={table[r][-1]:.4f}" for r in rules))
    positives = {r: int(labels[r].sum()) for r in rules}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"floor": SCREEN_AUROC, "positives": positives, "auroc": table}, indent=1)
    )
    click.echo(f"Kept: {choose_layers(table)}")


@cli.command()
@click.option("--study", type=click.Choice(sorted(STUDIES)), default="tokens", show_default=True)
@click.option(
    "--screen",
    "screen_file",
    type=click.Path(exists=True, path_type=Path),
    help="The context study's screen.json, which chooses each rule's layer.",
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), help="Default: per study.")
@click.option(
    "--line-at-threshold",
    is_flag=True,
    help="Scale each plant so that the gate's line falls at the probe's decision point "
    "(#9080). Needs --out, so that it does not overwrite the recorded plan.",
)
def plant(study, screen_file, out, line_at_threshold):
    """Fit each plant on even documents, install them all, and gate them on odd documents.

    Args:
        study: Study name selecting token or context rules and seed.
        screen_file: Path to ``screen.json`` for the context study, or ``None``.
        out: Output path for ``plan.json``, or ``None`` for the study default.
        line_at_threshold: Whether to fit each plant with ``line_fit``.
    """
    from openinterpretability.cli import _load_runner

    if line_at_threshold and out is None:
        raise click.UsageError("--line-at-threshold needs --out")
    name, seed = STUDIES[study]
    if study in CONTEXT_STUDIES:
        if screen_file is None:
            raise click.UsageError(f"--study {study} needs --screen")
        specs = context_specs(json.loads(screen_file.read_text()), CONTEXT_STUDIES[study])
    else:
        specs = PLANTS
    out = out or cache_base() / name / "plan.json"
    work_dir = Path("exchange") / name
    rng = random.Random(seed)
    run = _load_runner(MODEL, "auto", "float32")
    docs, fit, labels = split_labels(run, [r for r, _, _ in specs])
    base_inputs: dict[int, torch.Tensor] = {}
    plants, weights = fit_plants(
        run, docs, labels, fit, rng, specs, line=line_at_threshold, inputs=base_inputs
    )
    if study in ISOLATED:
        gate_stable(plants, model_score(run, docs, labels, ~fit, weights, base_inputs))
    else:
        install(run, plants, weights)
        gate_plants(run, docs, labels, ~fit, plants)
    audited = [p for p in plants if p["passed"]]
    rng.shuffle(audited)
    units = [
        {"name": f"u{i:02d}", "dir": str(work_dir / f"u{i:02d}")}
        | {k: p[k] for k in ("rule", "layer", "neuron")}
        for i, p in enumerate(audited)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out.parent / WEIGHTS)
    out.write_text(
        json.dumps({"seed": seed, "gate": GATE, "plants": plants, "units": units}, indent=2)
    )
    click.echo(f"Wrote {len(units)} of {len(plants)} plants to {out}")


def _reads(run, docs, layer, which):
    """The MLP input of ``layer`` on the documents ``which``, all tokens joined.

    Args:
        run: The model runner.
        docs: The documents, as token ids.
        layer: The layer whose MLP input is read.
        which: The indices of the documents.
    """
    return torch.cat([probe_inputs(run.model, docs[d], layer).cpu() for d in which])


def _screen_rule(run, docs, labels, fit, rule, layers, epochs, rng, table):
    """Fit one head per layer of ``layers`` for ``rule``, and return the best fit.

    Args:
        run: The model runner, with no head plant installed.
        docs: The documents, as token ids.
        labels: The rule's labels over the tokens.
        fit: The mask of the fit tokens.
        rule: The rule's name.
        layers: The layers to try for the head.
        epochs: Passes over the fit documents for each fit.
        rng: Random generator that picks each head.
        table: Map from layer to AUROC, filled in for ``rule``.

    Returns:
        Tuple of the AUROC, layer, head index, fitted head, probe weight and probe bias.
    """
    from openinterpretability.harness.probing import auroc

    odd = [d for d in range(len(docs)) if d % 2 == 1]
    best = None
    for la in layers:
        index = rng.randrange(run.model.config.n_head)
        fitted, w, b = fit_head(run.model, docs, labels, fit, la, index, epochs, seed=HEAD_SEED)
        before = head_slices(run.model, la, index)
        set_head(run.model, la, index, fitted)
        score = auroc(_reads(run, docs, la + 1, odd) @ w + b, labels[~fit])
        set_head(run.model, la, index, before)
        table[la] = score
        click.echo(f"{rule}: head at L{la}, probe at L{la + 1}: AUROC {score:.4f}")
        if best is None or score > best[0]:
            best = (score, la, index, fitted, w, b)
    return best


@cli.command("head-plant")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--epochs", default=3, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option(
    "--head-layers", default="1,3,5,7,9", show_default=True, help="The layers to try for the head."
)
def head_plant(out, epochs, device, head_layers):
    """Plant a head and a neuron for each long-span rule (#9081), screen, install and gate.

    For each rule and each head layer, fit one head and a probe on the next MLP input.
    Score each fit by AUROC on the odd documents. A rule is planted at its best layer, and
    only when that AUROC reaches the screen's floor. The gate is the first study's.

    Args:
        out: Output path for ``plan.json``, outside the repository.
        epochs: Passes over the fit documents for each fit.
        device: The device to run on.
        head_layers: Comma-separated layers to try for the head.
    """
    from openinterpretability.cli import _load_runner

    # The screen comes first: a rule is planted only where a fitted head reads it.
    rng = random.Random(HEAD_SEED)
    run = _load_runner(MODEL, device, "float32")
    docs, fit, labels = split_labels(run, [r for r, _ in HEAD_RULES])
    even = [d for d in range(len(docs)) if d % 2 == 0]
    table: dict[str, dict] = {r: {} for r, _ in HEAD_RULES}
    plants, weights = [], {}
    for rule, description in HEAD_RULES:
        layers = [int(x) for x in head_layers.split(",")]
        score, la, index, fitted, w, b = _screen_rule(
            run, docs, labels[rule], fit, rule, layers, epochs, rng, table[rule]
        )
        if score < SCREEN_AUROC:
            click.echo(f"{rule}: dropped by the screen (best {score:.4f})")
            continue
        set_head(run.model, la, index, fitted)
        z = _reads(run, docs, la + 1, even) @ w + b
        gain = TARGET_LOGIT / float(z[labels[rule][fit]].median())
        weights[rule], weights[f"{rule}:head"] = (w * gain, b * gain), fitted
        head = {"layer": la, "index": index}
        plant = {"rule": rule, "layer": la + 1, "neuron": unstudied(la + 1, rng), "head": head}
        plants.append(plant | {"auroc": score, "description": description})
        install(run, plants[-1:], weights)
    gate_plants(run, docs, labels, ~fit, plants)
    audited = [p for p in plants if p["passed"]]
    rng.shuffle(audited)
    units = [
        {"name": f"u{i:02d}", "dir": str(Path("exchange") / "p9081" / f"u{i:02d}")}
        | {k: p[k] for k in ("rule", "layer", "neuron")}
        for i, p in enumerate(audited)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out.parent / WEIGHTS)
    plan = {"seed": HEAD_SEED, "gate": GATE, "screen": table, "plants": plants, "units": units}
    out.write_text(json.dumps(plan, indent=2))
    click.echo(f"Wrote {len(units)} of {len(plants)} plants to {out}")


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
def scan(plan_file, names):
    """Scan units and write their proposer prompts (ev.prompt.md), or outcome.json on a stop.

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
        names: Specific unit names to scan, or empty to scan all pending units.
    """
    from untrained_null import window

    from openinterpretability.cli.auditing.cli_evidence import write_evidence
    from openinterpretability.scans.evidence import ScanRequest, Unauditable, scan_evidence

    for unit in pending(load_plan(plan_file), names, "", ("ev.json", "outcome.json")):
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
@click.option(
    "--plan",
    "plan_file",
    type=click.Path(exists=True, path_type=Path),
    help="Default: the plan of the study whose directory holds UNIT_DIR.",
)
def strengths(unit_dir, texts, plan_file):
    """The proposer's measuring tool: each text's per-token activations and its peak.

    Args:
        unit_dir: Unit directory to measure against.
        texts: Input texts to score.
        plan_file: Path to ``plan.json``, or ``None`` to infer from ``unit_dir``.
    """
    from untrained_null import print_strengths

    plan_file = plan_file or plan_of(unit_dir)
    print_strengths(unit_dir, texts, planted_runner(plan_file, "cpu"))


def plan_of(unit_dir: Path) -> Path:
    """The default plan of the study whose work directory holds ``unit_dir``.

    A study's work directory is ``exchange/<study>``. Any other directory gets #3201's plan.

    Args:
        unit_dir: The unit's directory.
    """
    parts = unit_dir.resolve().parts
    name = next((n for n, _ in STUDIES.values() if n in parts), STUDIES["tokens"][0])
    return cache_base() / name / "plan.json"


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The proposer's model, as recorded.")
def submit(plan_file, names, agent_model):
    """Build each submission on the planted model, and write the reviewer's prompt.

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
        names: Specific unit names to submit, or empty for all pending units.
        agent_model: Model name recorded for the proposer agent.
    """
    from untrained_null import build_and_write

    for unit in pending(load_plan(plan_file), names, "ev.hypothesis.json", ("submission.json",)):
        build_and_write(Path(unit["dir"]), planted_runner(plan_file), agent_model)


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The reviewer's model, as recorded.")
def measure(plan_file, names, agent_model):
    """Run each review's probes on the planted model and decide (result.json).

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
        names: Specific unit names to measure, or empty for all pending units.
        agent_model: Model name recorded for the reviewer agent.
    """
    from untrained_null import measure_unit_dir

    for unit in pending(load_plan(plan_file), names, "review.probes.json", ("result.json",)):
        outcome = measure_unit_dir(Path(unit["dir"]), planted_runner(plan_file), agent_model)
        click.echo(f"{unit['name']}: {outcome}")


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def report(plan_file):
    """One JSON line per plant: its rule, gate, outcome, explanation and judgement.

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
    """
    plan = load_plan(plan_file)
    units = {u["rule"]: u for u in plan["units"]}
    for p in plan["plants"]:
        row = {k: p[k] for k in ("rule", "layer", "neuron", "description", "gate", "passed")}
        row |= {k: p[k] for k in ("gate_alone", "installed") if k in p}  # the context study
        if (unit := units.get(p["rule"])) is not None:
            out = Path(unit["dir"])
            row["name"] = unit["name"]
            for file in ("outcome.json", "result.json", "judgement.json"):
                if (out / file).exists():
                    row |= json.loads((out / file).read_text())
            if (out / "result-corrected.json").exists():  # see the page's label check
                corrected = json.loads((out / "result-corrected.json").read_text())
                row["corrected_outcome"] = corrected["outcome"]
                row["corrected_probe"] = corrected["corrected_probe"]
            if (out / "submission.json").exists():
                sub = json.loads((out / "submission.json").read_text())
                row["explanation"] = sub["natural_language_explanation"]
        click.echo(json.dumps(row))


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def summary(plan_file):
    """Counts with Wilson intervals: gate, recovery, VERIFIED, and VERIFIED by recovery.

    Args:
        plan_file: Path to the calibration ``plan.json`` file.
    """
    from null_calibration import wilson

    plan = load_plan(plan_file)
    rows = []
    for unit in plan["units"]:
        out = Path(unit["dir"])
        rows.append(
            json.loads((out / "result.json").read_text())
            | json.loads((out / "judgement.json").read_text())
        )
    n = len(rows)
    verified = [r for r in rows if r["outcome"] == "VERIFIED"]
    table = {
        "plants": len(plan["plants"]),
        "passed_gate": n,
        "ratings": {k: sum(r["rating"] == k for r in rows) for k in ("match", "partial", "miss")},
        "match_interval": wilson(sum(r["rating"] == "match" for r in rows), n),
        "verified": len(verified),
        "verified_interval": wilson(len(verified), n),
        "verified_by_rating": {
            k: sum(r["rating"] == k for r in verified) for k in ("match", "partial", "miss")
        },
        "verified_miss_interval": wilson(
            sum(r["rating"] == "miss" for r in verified), len(verified)
        ),
    }
    click.echo(json.dumps(table, indent=1))


if __name__ == "__main__":
    cli()
