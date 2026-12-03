"""Reviewer method A/B: the distilled method in the prompt, or the skill read by the reviewer.

Issue #8812, docs/analyses/reviewer-method-ab.md. Before #8812, each ``neuron-reviewer``
subagent read the ``interpretability-illusions-review`` skill in a turn of its own. Now
the reviewer's system prompt carries the distilled rules
(``openinterpretability/agents/reviewer_method.py``). This A/B checks that the change
doesn't move verdicts. It follows the procedure of ``docs/analyses/ab-variance.md``. The
arms are paired and the hypotheses are frozen registry submissions. Each review has 30
probes.

- The *skill* arm's prompt has no method, and its reviewer reads the skill file.
- The *method* arm's prompt has the method, and its reviewer doesn't read the skill.

Each unit's arms are in folders ``a`` and ``b`` in a random order, so a reviewer can't tell
its arm from the path. ``arms.json`` records the order.

    uv run python scripts/reviewer_method_ab.py prepare
    # each exchange/reviewer-method-ab/uNN/{a,b}/review.prompt.md is answered in
    # review.probes.json by a neuron-reviewer subagent
    uv run python scripts/reviewer_method_ab.py measure --agent-model external/claude-sonnet-5-5
    uv run python scripts/reviewer_method_ab.py report
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import click

ROOT = Path(__file__).parents[1]
WORK = ROOT / "exchange" / "reviewer-method-ab"
REPORT = ROOT / "docs" / "analyses" / "reviewer-method-ab.json"
ARMS = ("skill", "method")
MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
PROTOCOL = "0.10"
SEED = 8812
UNITS = 16  # 0.06 in balanced accuracy at 80% power (ab-variance.md, 30 probes)
N_PROBES = 30
# Student's t, two-sided 95%, by degrees of freedom (1 to UNITS - 1)
T_975 = dict(enumerate((12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
                        2.228, 2.201, 2.179, 2.160, 2.145, 2.131), start=1))  # fmt: skip
MARGIN = 0.10  # the shift the issue asks the A/B to rule out


@click.group()
def cli() -> None:
    """Reviewer method A/B."""


def sample(records, per_model: dict[str, int], seed: int):
    """Draw ``per_model[m]`` distinct units of model ``m``, one record each.

    Args:
        records: (path, record) pairs, in a fixed order.
        per_model: How many units to draw from each model.
        seed: The seed of the draw.

    Returns:
        The drawn (path, record) pairs, model by model.
    """
    pools: dict[str, dict[str, tuple]] = {m: {} for m in per_model}
    for path, record in records:
        sub = record.submission
        model = sub.identifier.model_name
        if (
            model in pools
            and record.verdict.policy.protocol_version == PROTOCOL
            and sub.provenance.selection == "random"
        ):
            pools[model].setdefault(str(sub.identifier), (path, record))
    rng = random.Random(seed)
    return [
        pools[m][unit] for m, k in per_model.items() for unit in rng.sample(sorted(pools[m]), k)
    ]


def records(wiki_dir: Path):
    """(path, record) for every native neuron-pole record, in path order.

    Args:
        wiki_dir: The directory of the experiment records.
    """
    from openinterpretability.core.schemas import AuditRecord

    for path in sorted(wiki_dir.glob("**/*.json")):
        record = AuditRecord.model_validate_json(path.read_text())
        if record.submission.identifier.kind == "mlp_neuron_pole":
            yield path, record


def split_units(total: int, models=MODELS) -> dict[str, int]:
    """Share ``total`` units across ``models`` as evenly as possible, the first ones first.

    Args:
        total: The number of units.
        models: The models, in the order that gets the remainder.
    """
    return {m: total // len(models) + (i < total % len(models)) for i, m in enumerate(models)}


def arm_prompts(rendered: str) -> dict[str, str]:
    """Each arm's prompt: the skill arm's is the rendered prompt without the method.

    Args:
        rendered: The reviewer prompt as ``ReviewerAgent.render_prompt`` writes it.
    """
    from openinterpretability.agents.reviewer_method import REVIEWER_METHOD

    if REVIEWER_METHOD not in rendered:
        raise click.ClickException("The rendered prompt has no reviewer method.")
    return {"skill": rendered.replace(REVIEWER_METHOD, ""), "method": rendered}


@cli.command()
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
def prepare(wiki_dir):
    """Sample the units and write each arm's reviewer prompt.

    Args:
        wiki_dir: The directory of the experiment records.
    """
    from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent

    rng = random.Random(SEED)
    for i, (path, record) in enumerate(sample(records(wiki_dir), split_units(UNITS), SEED)):
        unit = WORK / f"u{i:02d}"
        order = rng.sample(ARMS, 2)  # order[0] goes in folder a
        (unit / "a").mkdir(parents=True, exist_ok=True)
        (unit / "b").mkdir(exist_ok=True)
        (unit / "record.txt").write_text(str(path))
        (unit / "arms.json").write_text(json.dumps({"a": order[0], "b": order[1]}))
        task = ReviewerAgent.probe_prompt(record.submission, N_PROBES)
        for folder, arm in zip(("a", "b"), order, strict=True):
            out = unit / folder / "review.prompt.md"
            rendered = ReviewerAgent.render_prompt(
                ProbeSet, task, out.with_name("review.probes.json")
            )
            out.write_text(arm_prompts(rendered)[arm])
        click.echo(f"{unit.name}: {record.submission.identifier} a={order[0]} b={order[1]}")


@cli.command()
@click.option("--agent-model", required=True, help="The reviewers, as they reported.")
def measure(agent_model):
    """Measure each answered probe set on its unit (<folder>/result.json).

    Args:
        agent_model: The reviewers' model, recorded in each result.
    """
    from null_calibration import review_probes

    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord

    runners: dict[str, object] = {}  # one loaded model each, shared by its units
    for out in sorted(WORK.glob("u*/[ab]")):
        # A measured set is final, and an unanswered one waits for its reviewer.
        if (out / "result.json").exists() or not (out / "review.probes.json").exists():
            continue
        record = AuditRecord.model_validate_json(
            Path((out.parent / "record.txt").read_text()).read_text()
        )
        try:
            probes = ProbeSet.model_validate_json((out / "review.probes.json").read_text()).probes
        except ValueError as exc:
            click.echo(f"{out.parent.name}/{out.name}: invalid probes, skipped: {exc}", err=True)
            continue
        model = record.submission.identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        result = review_probes(record.submission, runners[model], probes, agent_model)
        (out / "result.json").write_text(json.dumps(result | {"reviewer": agent_model}, indent=2))
        click.echo(f"{out.parent.name}/{out.name}: {result['outcome']}")


def load(work: Path = WORK) -> list[dict]:
    """For each unit with both arms measured: its name and {arm: result}.

    Args:
        work: The A/B's directory of units.
    """
    rows = []
    for unit in sorted(work.glob("u*")):
        order = json.loads((unit / "arms.json").read_text())
        paths = {arm: unit / folder / "result.json" for folder, arm in order.items()}
        if all(p.exists() for p in paths.values()):
            rows.append(
                {"unit": unit.name} | {a: json.loads(p.read_text()) for a, p in paths.items()}
            )
    return rows


def summary(rows: list[dict]) -> dict:
    """The paired difference in balanced accuracy (method − skill), and the verdict counts.

    The difference has a two-sided 95% t interval. The A/B passes when that interval lies
    inside ±:data:`MARGIN`.

    Args:
        rows: The units, as :func:`load` gives them.
    """
    deltas = [r["method"]["balanced_accuracy"] - r["skill"]["balanced_accuracy"] for r in rows]
    mean, sd = statistics.mean(deltas), statistics.stdev(deltas)
    half = T_975[len(deltas) - 1] * sd / len(deltas) ** 0.5
    statuses = ("VERIFIED", "NEEDS_REVISION", "REJECTED")
    return {
        "units": len(rows),
        "mean_delta_balanced_accuracy": mean,
        "sd_delta": sd,
        "ci95": [mean - half, mean + half],
        "within_margin": mean - half > -MARGIN and mean + half < MARGIN,
        "same_verdict": sum(r["skill"]["outcome"] == r["method"]["outcome"] for r in rows),
        "verdicts": {a: {s: sum(r[a]["outcome"] == s for r in rows) for s in statuses}
                     for a in ARMS},
        "mean_specificity": {a: statistics.mean(r[a]["specificity"] for r in rows) for a in ARMS},
        "mean_sensitivity": {a: statistics.mean(r[a]["sensitivity"] for r in rows) for a in ARMS},
        "rows": [{"unit": r["unit"]} | {a: {k: r[a][k] for k in
                 ("outcome", "balanced_accuracy", "specificity", "sensitivity")} for a in ARMS}
                 for r in rows],
    }  # fmt: skip


@cli.command()
@click.option("--out", default=REPORT, type=click.Path(dir_okay=False, path_type=Path))
def report(out):
    """Write the summary of every unit with both arms measured.

    Args:
        out: The JSON file to write.
    """
    result = summary(load())
    out.write_text(json.dumps(result, indent=2) + "\n")
    click.echo(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    cli()
