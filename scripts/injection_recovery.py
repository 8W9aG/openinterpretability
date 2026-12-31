"""Injection-recovery tests with synthetic units (issue #3565, part A).

``docs/analyses/injection-recovery.md`` gives the method and the result.

The question: what is the probability that the pipeline gives a VERIFIED verdict to a
unit with a feature of a known kind and strength? Each synthetic unit is a known
program over the tokens. It lives in the slot of a GPT-2 small neuron with no experiment
in the registry. A forward pre-hook on that layer's down projection writes the program's
value over the neuron's activation. Every pipeline step reads the activation there, so
the scan, the proposer's measuring tool and the review probes run unchanged. Some real
neurons are mixed in, so the agents can't tell the synthetic units by elimination.

    uv run python scripts/injection_recovery.py plan      # fix the design, before any agent
    uv run python scripts/injection_recovery.py scan      # -> ev.json, then `ev.prompt.md`
    # a neuron-proposer answers each ev.prompt.md, measuring only with measure_unit.py
    uv run python scripts/injection_recovery.py submit --agent-model ...
    # a neuron-reviewer answers each review.prompt.md, with the token check
    uv run python scripts/injection_recovery.py measure --agent-model ...
    # a judge writes each judgement.json from judge.prompt.md
    uv run python scripts/injection_recovery.py report > rows.jsonl
    uv run python scripts/injection_recovery.py summary > counts.json

The plan is kept outside the repository (``p3565/`` in ``cache_base()``), because it
names each unit's rule.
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

from ground_truth import documents, unstudied  # noqa: E402
from ground_truth_rules import token_texts  # noqa: E402
from injection_tables import NOISE, completeness, tables  # noqa: E402, F401
from synthetic_units import RULE_OF, RULES, SyntheticUnits  # noqa: E402
from untrained_null import MODEL, load_plan, pending  # noqa: E402

PLAN_DIR = cache_base() / "p3565"
DEFAULT_PLAN = PLAN_DIR / "plan.json"
SEED = 3565
REAL_DRAWS = 4  # real GPT-2 neurons mixed in for blinding; not part of the completeness


def plan_model(plan: dict) -> str:
    """The model of a plan. A plan from before #15660 has none, so it is GPT-2 small.

    Args:
        plan: The plan, as ``load_plan`` reads it.

    Returns:
        The model's name.
    """
    return plan.get("model", MODEL)


def model_shape(model: str) -> tuple[int, int]:
    """The number of layers of a model, and the number of neurons in one layer.

    Args:
        model: The model's name.

    Returns:
        The layer count and the width of the MLP's hidden layer.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model)
    layers = config.num_hidden_layers
    return layers, getattr(config, "intermediate_size", None) or 4 * config.hidden_size


@functools.cache
def injected_runner(plan_file: Path = DEFAULT_PLAN, device: str = "auto"):
    """The plan's model with every synthetic unit of ``plan_file`` installed over its host.

    Args:
        plan_file: The plan file.
        device: The device to load the model on.

    Returns:
        The model runner, with the hooks installed.
    """
    from openinterpretability.cli import _load_runner

    plan = load_plan(plan_file)
    run = _load_runner(plan_model(plan), device, "float32")
    synthetic = [u for u in plan["units"] if u["kind"] != "real"]
    SyntheticUnits(run, synthetic)
    return run


# -- the design ----------------------------------------------------------------------------


def corpus_labels(tokenizer, rule: str) -> tuple[int, int]:
    """The rule's labelled tokens and all tokens in the corpus, first tokens left out.

    Args:
        tokenizer: The model's tokenizer.
        rule: The rule's name in ``RULE_OF``.

    Returns:
        The count of labelled tokens and the count of all tokens.
    """
    texts_of = functools.cache(lambda i: tokenizer.decode([i]))
    hits = total = 0
    for ids in documents(tokenizer):
        labels = RULE_OF[rule](token_texts(tokenizer, ids, [texts_of(i) for i in ids]))[1:]
        hits, total = hits + sum(labels), total + len(labels)
    return hits, total


def design(  # long-function: nested slot docstring
    rng: random.Random, model: str = MODEL, layers: int = 12, width: int = 3072
) -> list[dict]:
    """The synthetic units and the real draws, with noise balanced within each kind.

    Within a kind, the units alternate clean and noisy in a shuffled order. The kind's
    first noise level is drawn too, so that a kind with an odd count is not always
    clean-heavy.

    Args:
        rng: The random generator, seeded with ``SEED``.
        model: The model that hosts the units. The default is GPT-2 small.
        layers: The model's layer count.
        width: The number of neurons in one layer.

    Returns:
        One dict for each unit, synthetic units first.
    """
    # The noise levels come first, so a kind's units share σ evenly whatever their slots.
    noise_of: dict[str, str] = {}
    for kind in dict.fromkeys(k for _, k, _, _, _ in RULES):
        names = [n for n, k, _, _, _ in RULES if k == kind]
        rng.shuffle(names)
        levels = list(NOISE)
        rng.shuffle(levels)
        noise_of |= {n: levels[i % 2] for i, n in enumerate(names)}
    # Each unit, real or synthetic, gets its own host neuron, so no hook overwrites another.
    taken: set[tuple[int, int]] = set()
    units = []

    def slot() -> tuple[int, int]:
        """Pick an unstudied (layer, neuron) pair not already in ``taken``."""
        while (
            pick := (layer := rng.randrange(layers), unstudied(layer, rng, model, width))
        ) in taken:
            pass
        taken.add(pick)
        return pick

    for name, kind, conditions, _, description in RULES:
        layer, neuron = slot()
        units.append(
            {
                "rule": name,
                "kind": kind,
                "conditions": conditions,
                "noise": noise_of[name],
                "sigma": NOISE[noise_of[name]],
                "description": description,
                "layer": layer,
                "neuron": neuron,
                "seed": rng.randrange(2**31),
            }
        )
    # The real draws have no rule. They are there only so that the agents can't find the
    # synthetic units by elimination.
    for i in range(REAL_DRAWS):
        layer, neuron = slot()
        units.append({"rule": f"real_{i}", "kind": "real", "layer": layer, "neuron": neuron})
    return units


def draw_poles(units: list[dict], poles: dict[str, list[float]], rng: random.Random) -> None:
    """Give each synthetic unit the strengths of one real pole, drawn at random (#9046).

    The draw uses its own generator, so the design of the units does not change.

    Args:
        units: The units of ``design``. The synthetic ones get ``pole`` and ``pole_source``.
        poles: The shares of each real pole, by record path (``model_poles``).
        rng: The random generator for the draw.
    """
    sources = sorted(poles)
    for unit in units:
        if unit["kind"] != "real":
            unit["pole_source"] = rng.choice(sources)
            unit["pole"] = poles[unit["pole_source"]]


@click.group()
def cli() -> None:
    """Injection-recovery tests (docs/analyses/injection-recovery.md)."""


@cli.command()
@click.option("--out", default=DEFAULT_PLAN, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--work-dir", default="exchange/p3565", type=click.Path(path_type=Path))
@click.option(
    "--real-strengths",
    is_flag=True,
    help="Draw each unit's strengths from one real pole, not jitter and noise (#9046).",
)
@click.option("--model", default=MODEL, show_default=True, help="The model that hosts the units.")
def plan(out, work_dir, real_strengths, model):
    """Fix the design: each unit's rule, noise, host neuron and blind name.

    Args:
        out: The plan file to write.
        work_dir: The folder for the units' files.
        real_strengths: Give each synthetic unit a real pole's strengths.
        model: The model that hosts the units. Later steps read it from the plan.

    Raises:
        click.UsageError: ``--real-strengths`` and the model has no real pole in the registry.
    """
    from transformers import AutoTokenizer

    rng = random.Random(SEED)
    units = design(rng, model, *model_shape(model))
    # The draw comes after the design and has its own generator. A plan with real
    # strengths therefore has the same rules and slots as one without.
    if real_strengths:
        from real_pole_strengths import ROOT, model_poles

        poles = model_poles(ROOT, model.replace("/", "--"))
        if not poles:
            raise click.UsageError(f"{model} has no real pole with an activation histogram")
        draw_poles(units, poles, random.Random(SEED + 9046))
    tokenizer = AutoTokenizer.from_pretrained(model)
    for unit in units:
        if unit["kind"] != "real":
            hits, total = corpus_labels(tokenizer, unit["rule"])
            unit["labelled_tokens"], unit["sparsity"] = hits, hits / total
            click.echo(f"{unit['rule']}: {hits} of {total} tokens ({unit['noise']})")
    rng.shuffle(units)
    for i, unit in enumerate(units):
        unit["name"], unit["dir"] = f"u{i:02d}", str(work_dir / f"u{i:02d}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"seed": SEED, "model": model, "noise": NOISE, "units": units}, indent=2)
    )
    click.echo(f"Wrote {len(units)} units to {out}")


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
    from untrained_null import CORPUS, MAX_TOKENS, window

    from openinterpretability.cli.auditing.cli_evidence import write_evidence
    from openinterpretability.scans.evidence import ScanRequest, Unauditable, scan_evidence

    plan = load_plan(plan_file)
    for unit in pending(plan, names, "", ("ev.json", "outcome.json")):
        out = Path(unit["dir"])
        out.mkdir(parents=True, exist_ok=True)
        # The same request as the untrained null's (#3202), so the evidence looks the same.
        request = ScanRequest(
            model_name=plan_model(plan),
            layer=unit["layer"],
            neuron=unit["neuron"],
            pole="positive",
            corpus=CORPUS,
            max_tokens=MAX_TOKENS,
            dtype="float32",
            window_tokens=window(plan_model(plan)),
        )
        try:
            evidence = scan_evidence(injected_runner(plan_file), request)
        except Unauditable as exc:
            # A dead or unauditable unit is recorded as such: it counts as not recovered.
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
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def strengths(unit_dir, texts, plan_file):
    """The proposer's measuring tool: each text's per-token activations and its peak.

    Args:
        unit_dir: The unit's folder.
        texts: The texts to measure.
        plan_file: The plan file.
    """
    from untrained_null import print_strengths

    print_strengths(unit_dir, texts, injected_runner(plan_file, "cpu"))


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The proposer's model, as recorded.")
def submit(plan_file, names, agent_model):
    """Build each submission on the injected model, and write the reviewer's prompt.

    Args:
        plan_file: The plan file.
        names: The units to submit.
        agent_model: The proposer's model.
    """
    from untrained_null import build_and_write

    for unit in pending(load_plan(plan_file), names, "ev.hypothesis.json", ("submission.json",)):
        build_and_write(Path(unit["dir"]), injected_runner(plan_file), agent_model)


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
@click.option("--unit", "names", multiple=True, help="Default: every unit not yet done.")
@click.option("--agent-model", required=True, help="The reviewer's model, as recorded.")
def measure(plan_file, names, agent_model):
    """Run each review's probes on the injected model and decide (result.json).

    Args:
        plan_file: The plan file.
        names: The units to measure.
        agent_model: The reviewer's model.
    """
    from untrained_null import measure_unit_dir

    for unit in pending(load_plan(plan_file), names, "review.probes.json", ("result.json",)):
        outcome = measure_unit_dir(Path(unit["dir"]), injected_runner(plan_file), agent_model)
        click.echo(f"{unit['name']}: {outcome}")


JUDGE_PROMPT = """\
You compare an explanation of a unit in a language model with the rule that the unit
follows by construction. You do not see whether the explanation passed its review.

Rule: {rule}

Explanation:
{explanation}

Rate the explanation:
- "match": it names the rule. Extra detail that is true or harmless is allowed.
- "partial": it names part of the rule, or names it with a wrong extra condition, or
  names only one half of a rule that is an "or" of two halves.
- "miss": it does not name the rule.

Write only this JSON to {path}:
{{"rating": "match" | "partial" | "miss", "reason": "<one sentence>"}}
"""


@cli.command("judge-prompts")
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def judge_prompts(plan_file):
    """Write judge.prompt.md for each synthetic unit with a submission and no judgement.

    Args:
        plan_file: The plan file.
    """
    for unit in load_plan(plan_file)["units"]:
        out = Path(unit["dir"])
        if unit["kind"] == "real" or not (out / "submission.json").exists():
            continue
        if (out / "judgement.json").exists():
            continue
        sub = json.loads((out / "submission.json").read_text())
        (out / "judge.prompt.md").write_text(
            JUDGE_PROMPT.format(
                rule=unit["description"],
                explanation=sub["natural_language_explanation"],
                path=(out / "judgement.json").resolve(),
            )
        )
        click.echo(out / "judge.prompt.md")


def unit_row(unit: dict) -> dict:
    """One unit's design, outcome, explanation and judgement.

    Args:
        unit: The unit's entry in the plan.

    Returns:
        The row. Its outcome is UNMEASURED when the unit has no outcome file.
    """
    keys = ("name", "rule", "kind", "conditions", "noise", "sparsity", "layer", "neuron")
    row = {k: unit[k] for k in keys if k in unit}
    out = Path(unit["dir"])
    for file in ("outcome.json", "result.json", "judgement.json"):
        if (out / file).exists():
            row |= json.loads((out / file).read_text())
    if (out / "submission.json").exists():
        sub = json.loads((out / "submission.json").read_text())
        row["explanation"] = sub["natural_language_explanation"]
    row.setdefault("outcome", "UNMEASURED")
    return row


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def report(plan_file):
    """One JSON line per unit: its design, outcome, explanation and judgement.

    Args:
        plan_file: The plan file.
    """
    for unit in load_plan(plan_file)["units"]:
        click.echo(json.dumps(unit_row(unit)))


@cli.command()
@click.option(
    "--plan", "plan_file", default=DEFAULT_PLAN, type=click.Path(exists=True, path_type=Path)
)
def summary(plan_file):
    """Completeness with Wilson intervals by kind, noise, conditions and sparsity.

    Args:
        plan_file: The plan file.
    """
    rows = [unit_row(u) for u in load_plan(plan_file)["units"]]
    click.echo(json.dumps(tables(rows), indent=1))


if __name__ == "__main__":
    cli()
