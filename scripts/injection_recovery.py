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
from synthetic_units import RULE_OF, RULES, SyntheticUnits  # noqa: E402
from untrained_null import MODEL, load_plan, pending  # noqa: E402

PLAN_DIR = cache_base() / "p3565"
DEFAULT_PLAN = PLAN_DIR / "plan.json"
SEED = 3565
NOISE = {"clean": 0.03, "noisy": 0.12}  # σ of the half-normal background on every token
REAL_DRAWS = 4  # real GPT-2 neurons mixed in for blinding; not part of the completeness


@functools.cache
def injected_runner(plan_file: Path = DEFAULT_PLAN, device: str = "auto"):
    """GPT-2 small with every synthetic unit of ``plan_file`` installed over its host.

    Args:
        plan_file: The plan file.
        device: The device to load the model on.

    Returns:
        The model runner, with the hooks installed.
    """
    from openinterpretability.cli import _load_runner

    run = _load_runner(MODEL, device, "float32")
    synthetic = [u for u in load_plan(plan_file)["units"] if u["kind"] != "real"]
    SyntheticUnits(run, synthetic)
    return run


# -- the design ----------------------------------------------------------------------------


def corpus_labels(tokenizer, rule: str) -> tuple[int, int]:
    """The rule's labelled tokens and all tokens in the corpus, first tokens left out.

    Args:
        tokenizer: The GPT-2 tokenizer.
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


def design(rng: random.Random) -> list[dict]:  # long-function: nested slot docstring
    """The synthetic units and the real draws, with noise balanced within each kind.

    Within a kind, the units alternate clean and noisy in a shuffled order. The kind's
    first noise level is drawn too, so that a kind with an odd count is not always
    clean-heavy.

    Args:
        rng: The random generator, seeded with ``SEED``.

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
        while (pick := (layer := rng.randrange(12), unstudied(layer, rng))) in taken:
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
    help="Draw each unit's strengths from one real GPT-2 pole, not from jitter and noise (#9046).",
)
def plan(out, work_dir, real_strengths):
    """Fix the design: each unit's rule, noise, host neuron and blind name.

    Args:
        out: The plan file to write.
        work_dir: The folder for the units' files.
        real_strengths: Give each synthetic unit a real pole's strengths.
    """
    from transformers import AutoTokenizer

    rng = random.Random(SEED)
    units = design(rng)
    # The draw comes after the design and has its own generator. A plan with real
    # strengths therefore has the same rules and slots as one without.
    if real_strengths:
        from real_pole_strengths import ROOT, model_poles

        draw_poles(units, model_poles(ROOT, "openai-community--gpt2"), random.Random(SEED + 9046))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    for unit in units:
        if unit["kind"] != "real":
            hits, total = corpus_labels(tokenizer, unit["rule"])
            unit["labelled_tokens"], unit["sparsity"] = hits, hits / total
            click.echo(f"{unit['rule']}: {hits} of {total} tokens ({unit['noise']})")
    rng.shuffle(units)
    for i, unit in enumerate(units):
        unit["name"], unit["dir"] = f"u{i:02d}", str(work_dir / f"u{i:02d}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": SEED, "noise": NOISE, "units": units}, indent=2))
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

    from openinterpretability.cli_evidence import write_evidence
    from openinterpretability.evidence import ScanRequest, Unauditable, scan_evidence

    for unit in pending(load_plan(plan_file), names, "", ("ev.json", "outcome.json")):
        out = Path(unit["dir"])
        out.mkdir(parents=True, exist_ok=True)
        # The same request as the untrained null's (#3202), so the evidence looks the same.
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


def completeness(rows: list[dict]) -> dict:
    """VERIFIED, and VERIFIED with a matching explanation, as counts with Wilson intervals.

    Args:
        rows: The units' rows.

    Returns:
        The counts and their intervals.
    """
    from null_calibration import wilson

    n = len(rows)
    verified = sum(r["outcome"] == "VERIFIED" for r in rows)
    recovered = sum(r["outcome"] == "VERIFIED" and r.get("rating") == "match" for r in rows)
    return {
        "units": n,
        "verified": verified,
        "verified_interval": wilson(verified, n),
        "verified_match": recovered,
        "verified_match_interval": wilson(recovered, n),
    }


def tables(rows: list[dict]) -> dict:
    """Completeness overall, by kind, by noise, by condition count and by sparsity half.

    Args:
        rows: Every unit's row, real draws included.

    Returns:
        The completeness of each group, the P2 Fisher p, the real draws' outcomes and
        the judge's ratings.
    """
    from untrained_null import fisher_one_sided

    synthetic = [r for r in rows if r["kind"] != "real"]
    median = sorted(r["sparsity"] for r in synthetic)[len(synthetic) // 2]
    groups = {
        "all": synthetic,
        **{f"kind={k}": [r for r in synthetic if r["kind"] == k] for k in
           dict.fromkeys(r["kind"] for r in synthetic)},
        **{f"noise={k}": [r for r in synthetic if r["noise"] == k] for k in NOISE},
        "conditions=1": [r for r in synthetic if r["conditions"] == 1],
        "conditions>=2 (and)": [
            r for r in synthetic if r["conditions"] >= 2 and r["kind"] == "conjunctive"
        ],
        "conditions=3": [r for r in synthetic if r["conditions"] == 3],
        "sparser half": [r for r in synthetic if r["sparsity"] < median],
        "denser half": [r for r in synthetic if r["sparsity"] >= median],
    }  # fmt: skip
    table = {name: completeness(group) for name, group in groups.items()}
    sparse, dense = table["sparser half"], table["denser half"]
    table["p2_fisher_p_denser_more"] = fisher_one_sided(
        dense["verified"],
        dense["units"] - dense["verified"],
        sparse["verified"],
        sparse["units"] - sparse["verified"],
    )
    real = [r for r in rows if r["kind"] == "real"]
    table["real_draws"] = {o: sum(r["outcome"] == o for r in real) for o in
                           sorted({r["outcome"] for r in real})}  # fmt: skip
    table["ratings"] = {
        k: sum(r.get("rating") == k for r in synthetic) for k in ("match", "partial", "miss")
    }
    return table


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
