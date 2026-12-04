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
# The context study (#3593): its own seed, work directory and plan directory.
STUDIES = {"tokens": ("p3201", SEED), "context": ("p3593", 3593)}
# The studies whose plants are gated alone first, then together (#3593's Deviation). A
# dense plant's output row can shift a later plant's input and fail it.
ISOLATED = {"context"}
TARGET_LOGIT = 4.0  # the median pre-activation on labelled tokens, well into GELU's range

from ground_truth_gate import (  # noqa: E402
    GATE,
    SCREEN_AUROC,
    choose_layers,
    context_specs,
    gate_scores,
    gate_stable,
    passes,
)
from ground_truth_rules import CONTEXT_RULES, PLANTS, label  # noqa: E402


def documents(tokenizer) -> list[list[int]]:
    """The corpus's documents as token ids, cut to GPT-2's window of 1,024."""
    from openinterpretability.evidence import read_corpus

    return [ids[:1024] for t in read_corpus(CORPUS)[0] if len(ids := tokenizer.encode(t)) > 1]


@torch.no_grad()
def mlp_inputs(runner, docs, layer: int) -> torch.Tensor:
    """``[tokens, d_model]``: what ``layer``'s MLP reads, first tokens left out."""
    rows = []

    def record(_module, args):
        rows.append(args[0][0, 1:].cpu())

    handle = runner.mlp(layer).register_forward_pre_hook(record)
    try:
        for ids in docs:
            runner.forward({"input_ids": torch.tensor([ids], device=runner.device)})
    finally:
        handle.remove()
    return torch.cat(rows)


def install(runner, plants: list[dict], weights: dict) -> None:
    """Write each plant's input column and bias into the model, in place."""
    for p in plants:
        fc = runner.mlp(p["layer"]).c_fc  # GPT-2's Conv1D: weight is [d_model, d_mlp]
        w, b = weights[p["rule"]]
        fc.weight.data[:, p["neuron"]] = w.to(fc.weight)
        fc.bias.data[p["neuron"]] = b.to(fc.bias)


@functools.cache
def planted_runner(plan_file: Path = DEFAULT_PLAN, device: str = "auto"):
    """GPT-2 small with every plant of ``plan_file`` installed."""
    from openinterpretability.cli import _load_runner

    run = _load_runner(MODEL, device, "float32")
    plan = load_plan(plan_file)
    installed = [p for p in plan["plants"] if p.get("installed", True)]
    install(run, installed, torch.load(plan_file.parent / WEIGHTS))
    return run


def unstudied(layer: int, rng: random.Random) -> int:
    """A random GPT-2 neuron of ``layer`` with no experiment in the registry."""
    studied = Path("wiki/experiments/openai-community--gpt2") / f"L{layer}"
    taken = (
        {int(d.name[1:].split("-")[0]) for d in studied.glob("N*")} if studied.exists() else set()
    )
    while (n := rng.randrange(3072)) in taken:
        pass
    return n


def fit_plants(run, docs, labels: dict, fit: torch.Tensor, rng: random.Random, specs: list):
    """Fit each plant's probe on the ``fit`` tokens. Return the plants and their weights.

    ``specs`` holds one ``(rule, layer, description)`` per plant, as ``PLANTS`` does.
    """
    from openinterpretability.harness.probing import fit_logistic

    plants, weights = [], {}
    for rule, layer, description in specs:
        y, x = labels[rule], mlp_inputs(run, docs, layer)
        w, b = fit_logistic(x[fit], y[fit])
        gain = TARGET_LOGIT / float((x[fit][y[fit]] @ w + b).median())
        weights[rule] = (w * gain, b * gain)
        neuron = unstudied(layer, rng)
        plants.append({"rule": rule, "layer": layer, "neuron": neuron, "description": description})
        click.echo(f"fitted {rule} at L{layer}: {int(y.sum())} labelled tokens")
    return plants, weights


def gate_plants(run, docs, labels: dict, test: torch.Tensor, plants: list[dict]) -> None:
    """Score each installed plant on the ``test`` tokens, and mark whether it passes the gate.

    It runs on the model with every plant installed, which is the model that the audit uses.
    """
    for p in plants:
        x = mlp_inputs(run, docs, p["layer"])
        fc = run.mlp(p["layer"]).c_fc
        pre = x @ fc.weight[:, p["neuron"]].cpu() + fc.bias[p["neuron"]].cpu()
        act = torch.nn.functional.gelu(pre, approximate="tanh")
        p["gate"] = gate_scores(act, labels[p["rule"]], test, float(act.max()))
        p["passed"] = passes(p["gate"])
        click.echo(f"{p['rule']}: {p['gate']} -> {'pass' if p['passed'] else 'DROP'}")


def model_score(run, docs, labels: dict, test: torch.Tensor, weights: dict):
    """The ``score`` of ``gate_stable`` on ``run``: install the plants, read one, restore.

    Args:
        run: The model runner, with no plant installed.
        docs: The documents, as token ids.
        labels: Each rule's labels over the documents' tokens.
        test: The mask of the held-out tokens.
        weights: Each rule's planted input column and bias.
    """

    def score(installed: list[dict], plant: dict) -> dict:
        """``plant``'s gate scores with the plants of ``installed``, and only those, in place.

        Args:
            installed: The plants to install for this score.
            plant: The plant to score.
        """
        # Keep each column that the install writes over, so that the model is clean again
        # after the score, whatever happens.
        saved = []
        for p in installed:
            fc, n = run.mlp(p["layer"]).c_fc, p["neuron"]
            saved.append((fc, n, fc.weight.data[:, n].clone(), fc.bias.data[n].clone()))
        install(run, installed, weights)
        try:
            x = mlp_inputs(run, docs, plant["layer"])
            fc = run.mlp(plant["layer"]).c_fc
            pre = x @ fc.weight[:, plant["neuron"]].cpu() + fc.bias[plant["neuron"]].cpu()
            act = torch.nn.functional.gelu(pre, approximate="tanh")
            return gate_scores(act, labels[plant["rule"]], test, float(act.max()))
        finally:
            for fc, n, w, b in reversed(saved):
                fc.weight.data[:, n], fc.bias.data[n] = w, b

    return score


def split_labels(run, rules) -> tuple[list, torch.Tensor, dict]:
    """The documents, the mask of the fit (even) documents' tokens, and each rule's labels.

    First tokens are left out, as ``mlp_inputs`` leaves them out.

    Args:
        run: The model runner, for its tokenizer.
        rules: The names of the rules to label.
    """
    docs = documents(run.tokenizer)
    doc_of = torch.cat([torch.full((len(ids) - 1,), d) for d, ids in enumerate(docs)])
    labels = {
        r: torch.cat([torch.tensor(label(r, run.tokenizer, ids)[1:]) for ids in docs])
        for r in rules
    }
    return docs, doc_of % 2 == 0, labels


@click.group()
def cli() -> None:
    """Ground-truth calibration (docs/analyses/ground-truth-calibration.md)."""


@cli.command()
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def screen(out):
    """Fit a probe for each context rule at each layer, and score it on odd documents (AUROC).

    Args:
        out: The file for the table of AUROCs, outside the repository.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.probing import auroc, fit_logistic

    run = _load_runner(MODEL, "auto", "float32")
    rules = [r for r, _ in CONTEXT_RULES]
    docs, fit, labels = split_labels(run, rules)
    table: dict[str, list[float]] = {r: [] for r in rules}
    for layer in range(run.n_layers):
        x = mlp_inputs(run, docs, layer)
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
def plant(study, screen_file, out):
    """Fit each plant on even documents, install them all, and gate them on odd documents."""
    from openinterpretability.cli import _load_runner

    name, seed = STUDIES[study]
    if study == "context":
        if screen_file is None:
            raise click.UsageError("--study context needs --screen")
        specs = context_specs(json.loads(screen_file.read_text()))
    else:
        specs = PLANTS
    out = out or cache_base() / name / "plan.json"
    work_dir = Path("exchange") / name
    rng = random.Random(seed)
    run = _load_runner(MODEL, "auto", "float32")
    docs, fit, labels = split_labels(run, [r for r, _, _ in specs])
    plants, weights = fit_plants(run, docs, labels, fit, rng, specs)
    if study in ISOLATED:
        gate_stable(plants, model_score(run, docs, labels, ~fit, weights))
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


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
def scan(plan_file, names):
    """Scan units and write their proposer prompts (ev.prompt.md), or outcome.json on a stop."""
    from untrained_null import window

    from openinterpretability.cli_evidence import write_evidence
    from openinterpretability.evidence import ScanRequest, Unauditable, scan_evidence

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
    """The proposer's measuring tool: each text's per-token activations and its peak."""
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
    """Build each submission on the planted model, and write the reviewer's prompt."""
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
    """Run each review's probes on the planted model and decide (result.json)."""
    from untrained_null import measure_unit_dir

    for unit in pending(load_plan(plan_file), names, "review.probes.json", ("result.json",)):
        outcome = measure_unit_dir(Path(unit["dir"]), planted_runner(plan_file), agent_model)
        click.echo(f"{unit['name']}: {outcome}")


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def report(plan_file):
    """One JSON line per plant: its rule, gate, outcome, explanation and judgement."""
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
    """Counts with Wilson intervals: gate, recovery, VERIFIED, and VERIFIED by recovery."""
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
