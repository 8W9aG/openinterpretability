"""Replay the #7005 pilot's draws under two ranking rules, to compare them (#7393).

The pilot ran ``explain --run`` on one prompt of pythia-70m. Each draw took the first
target, in the plan's gain order, that still needed work. #7393 ranks the targets by
expected gain instead: the gain times the chance that the next experiment verifies the
target (:mod:`openinterpretability.planning.verify_odds`). This script asks how many experiments
each rule needs to reach the coverage that the pilot reached.

The replay world:

- **Targets and gains.** ``world`` plans the prompt with today's ``explain`` analysis. It
  reads the registry as it stood when the pilot started: a copy of ``wiki/`` at that commit.
- **Outcomes.** ``outcomes`` rebuilds the pilot's targeted draws from their PRs and the
  verdicts of the records that they added. A targeted draw's PR has ``next seed: 0``, or no
  seed line. A target's k-th attempt in the replay gets the verdict of its k-th attempt in
  the pilot. Some attempts have no verdict in the pilot. One is past the pilot's last attempt
  on its target, or on a target that the pilot never tried. Such an attempt draws its
  verdict from the registry's odds before the pilot. Those draws are repeated over seeds.
- **Coverage.** The causal coverage of the explained units, measured on the model alone,
  with no random-set baseline. A target counts as explained once an attempt verifies it.

Run, in order (``$S`` is a scratch folder):

    uv run python scripts/replay_draws.py outcomes --since 2026-11-27T14:27:00Z \\
        --out $S/outcomes.json
    git archive <commit at the start> wiki | tar -x -C $S/start
    uv run python scripts/replay_draws.py world --wiki $S/start/wiki --out $S/world.json
    uv run python scripts/replay_draws.py replay --world $S/world.json \\
        --outcomes $S/outcomes.json --wiki $S/start/wiki --until 2026-11-28T14:52:00Z

Add ``--odds pilot`` to count the odds from the pilot's own draws instead.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import click
import replay_rules

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = "EleutherAI/pythia-70m"
PROMPT = "A square has four sides and a foot has five"
MEAN_TOKENS = 20000  # the pilot's record: inputs.means_tokens
MAX_ATTEMPTS = 5  # the pilot's --max-attempts
TITLE = re.compile(r"EleutherAI--pythia-70m-L(\d+)-(N\d+-(?:positive|negative)|H\d+)")
SEED = re.compile(r"open-interpretability next seed: (\d+)")


@dataclass
class Unit:
    """One target in the replay: its gain, the pilot's verdicts, and its history so far."""

    slug: str
    gain: float | None
    observed: list  # the pilot's attempts: [status, balanced accuracy, counts], in order
    history: list = field(default_factory=list)  # the unit's (status, accuracy), as it grows
    attempts: int = 0
    verified: bool = False


def outcome(unit: Unit, odds, rng: random.Random) -> tuple[str, float | None, bool]:
    """The verdict of ``unit``'s next attempt: the pilot's, else one drawn from ``odds``.

    Args:
        unit: The target.
        odds: The registry's odds before the pilot, for an attempt the pilot didn't make.
        rng: The seeded draw.

    Returns:
        ``(status, balanced accuracy, whether it counts in the unit's own history)``. An
        attempt on another pole of the unit doesn't count in its history.
    """
    if unit.attempts < len(unit.observed):
        status, accuracy, counts = unit.observed[unit.attempts]
        return status, accuracy, counts
    if rng.random() < odds.chance(unit.slug, SimpleNamespace(history=unit.history)):
        return "VERIFIED", 1.0, True
    return "NEEDS_REVISION", None, True


def simulate(  # long-function: the replay loop, one draw at a time
    units: list[Unit], rule: str, coverage: Callable, goal: float, prior: dict,
             rng: random.Random, max_attempts: int = MAX_ATTEMPTS, limit: int = 400,
             learn: bool = True, skip: Callable | None = None, score: Callable | None = None,
             stop: bool = False):  # fmt: skip
    """Run draws under ``rule`` until ``coverage`` reaches ``goal``; return the experiments.

    Args:
        units: The targets, in the plan's order. They are changed as the replay runs.
        rule: ``first`` (the first target that needs work) or ``expected`` (expected gain).
        coverage: The coverage of a set of verified slugs.
        goal: The coverage to reach.
        prior: Every registry unit's history before the pilot, by slug. The odds are
            counted from it, with the replay's attempts added, before each draw.
        rng: The seeded draw, for attempts the pilot didn't make.
        max_attempts: Attempts per target before it is dropped.
        limit: Experiments after which the replay gives up.
        learn: Count the odds again before each draw, with the replay's attempts added,
            as a run does. False keeps the odds of ``prior`` fixed.
        skip: With a unit, whether to drop it before its next attempt (#3960). A dropped
            unit costs no experiment and gets no more attempts.
        score: With ``rule="score"``, a unit's score; the highest runs first (#3960).
        stop: With ``score``, end the run when the best score is 0 or less.

    Returns:
        ``(experiments, the coverage after each)``. ``experiments`` is None if the goal
        wasn't reached.
    """
    from openinterpretability.planning.explanation_targets import Target, expected_gain
    from openinterpretability.planning.verify_odds import VerifyOdds

    start = VerifyOdds.from_states({s: SimpleNamespace(history=h) for s, h in prior.items()})
    trace = []
    for n in range(1, limit + 1):
        open_ = [u for u in units if not u.verified and u.attempts < max_attempts]
        if not open_:
            return None, trace
        if rule == "expected":
            odds = start
            if learn:
                states = {**prior, **{u.slug: u.history for u in units}}
                odds = VerifyOdds.from_states({s: SimpleNamespace(history=h)
                                               for s, h in states.items()})  # fmt: skip

            def key(u, odds=odds):
                """Return the expected gain of ``u`` under ``odds``.

                Args:
                    u: The target unit to score.
                    odds: The verification odds model for ``u``.
                """
                t = Target(u.slug, MODEL, 0, "", u.slug, gain=u.gain)
                return expected_gain(odds, t, SimpleNamespace(history=u.history))

            open_.sort(key=key)
        if rule == "score":
            open_.sort(key=lambda u: -score(u))
            if stop and score(open_[0]) <= 0:
                return None, trace
        while skip is not None and open_ and skip(open_[0]):
            open_[0].attempts = max_attempts  # dropped before it is run: it costs nothing
            open_.pop(0)
        if not open_:
            return None, trace
        unit = open_[0]
        status, accuracy, counts = outcome(unit, start, rng)
        unit.attempts += 1
        if counts:
            unit.history.append((status, accuracy))
        unit.verified = status == "VERIFIED" and counts
        trace.append(coverage(frozenset(u.slug for u in units if u.verified)))
        if trace[-1] >= goal:
            return n, trace
    return None, trace


def pilot_histories(rows: list) -> dict:
    """Each unit's history from the pilot's own draws, for ``replay --odds pilot``.

    Args:
        rows: The ``outcomes`` output.

    Returns:
        ``(status, balanced accuracy)`` of each draw with a record, by slug, in order.
    """
    out: dict = {}
    for row in rows:
        if row["status"] is not None:
            out.setdefault(row["slug"], []).append((row["status"], row["accuracy"]))
    return out


def _when(text: str) -> datetime:
    """A GitHub time stamp as a naive UTC datetime.

    Args:
        text: The stamp, such as ``2026-11-27T14:30:05Z``.
    """
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S")


@click.group()
def cli() -> None:
    """Replay the pilot's draws (module docstring)."""


@cli.command()
@click.option("--since", required=True, help="The pilot's start, as an ISO time in UTC.")
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def outcomes(since: str, wiki: Path, out: Path) -> None:
    """The pilot's targeted draws, in order, with each one's verdict and balanced accuracy.

    Args:
        since: The pilot's start.
        wiki: The registry now, which holds the records that the draws added.
        out: The JSON file to write.
    """
    query = f"experiment pythia-70m in:title created:>={since[:10]}"
    listed = subprocess.run(
        ["gh", "pr", "list", "--state", "all", "--search", query, "--limit", "500",
         "--json", "number,title,state,createdAt,mergedAt,body"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    rows = []
    for pr in sorted(json.loads(listed), key=lambda p: p["createdAt"]):
        match, seed = TITLE.search(pr["title"]), SEED.match(pr["body"] or "")
        if pr["createdAt"] < since or not match or (seed and seed[1] != "0"):
            continue  # a nonzero seed is a random draw; a targeted one has 0, or no line
        slug = f"EleutherAI--pythia-70m/L{match[1]}/{match[2]}"
        status, accuracy = None, None
        if pr["state"] == "MERGED":
            low, high = _when(pr["createdAt"]), _when(pr["mergedAt"])
            for path in sorted((wiki / "experiments" / slug).glob("*.json")):
                if low <= datetime.strptime(path.name[:15], "%Y%m%dT%H%M%S") <= high:
                    verdict = json.loads(path.read_text()).get("verdict") or {}
                    status = verdict.get("status")
                    accuracy = (verdict.get("metrics") or {}).get("balanced_accuracy")
        rows.append(dict(time=pr["createdAt"], pr=pr["number"], state=pr["state"], slug=slug,
                         status=status, accuracy=accuracy))  # fmt: skip
    out.write_text(json.dumps(rows, indent=1) + "\n")
    click.echo(f"{len(rows)} draws -> {out}")


def _analysis(wiki: Path):
    """The model, its unit means and the prompt's analysis on the registry at ``wiki``.

    Args:
        wiki: The registry.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.runs.cli_explain import Ask, _analyse, _answer, _default_corpus
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    runner = _load_runner(MODEL, "cpu", "float32")
    texts = read_corpus(_default_corpus())[0]
    means = unit_means(runner, MODEL, texts, MEAN_TOKENS)
    ask = Ask(MODEL, PROMPT, _answer(runner, None), -1, 20, 8, 0.9, 10)
    return runner, means, _analyse(runner, means, ask, wiki)


@cli.command()
@click.option("--wiki", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def world(wiki: Path, out: Path) -> None:
    """Plan the prompt on the registry at ``wiki``: the targets, their gains and the order.

    Args:
        wiki: The registry as it stood when the pilot started.
        out: The JSON file to write.
    """
    from openinterpretability.planning.explanation_targets import by_gain, targets

    _, _, found = _analysis(wiki)
    ordered = [*found.planned.experiments, *by_gain(found.planned.groups)]
    rows = [dict(slug=t.slug, label=t.label, gain=t.gain)
            for t in targets(ordered, MODEL, found.groups)]  # fmt: skip
    order = [[list(u), a, s, x] for u, a, s, x in found.result.order]
    out.write_text(json.dumps(dict(coverage=found.coverage.get("coverage"), targets=rows,
                                   order=order), indent=1) + "\n")  # fmt: skip
    click.echo(f"{len(rows)} targets, coverage {found.coverage.get('coverage'):.3f} -> {out}")


def _units(world_: dict, rows: list, prior: dict) -> list[Unit]:
    """The targets of ``world_``, each with the pilot's attempts on it.

    An attempt on the other pole of a target counts as an attempt on the target. It doesn't
    verify the target. ``TargetedDraws`` counts attempts by target in the same way.

    Args:
        world_: The ``world`` output.
        rows: The ``outcomes`` output.
        prior: Every registry unit's history before the pilot, by slug: a target's own
            history starts from it.
    """
    units = {t["slug"]: Unit(t["slug"], t["gain"], [], list(prior.get(t["slug"], [])))
             for t in world_["targets"]}  # fmt: skip
    for row in rows:
        slug = row["slug"]
        other = slug.replace("-negative", "-positive") if slug.endswith("-negative") else None
        if slug in units:  # a draw with no record (a closed draft) spends an attempt only
            counted = row["status"] is not None
            units[slug].observed.append([row["status"] or "NONE", row["accuracy"], counted])
        elif other in units:
            units[other].observed.append([row["status"] or "NONE", row["accuracy"], False])
    return list(units.values())


def _coverage(world_: dict, wiki: Path) -> Callable:
    """The coverage of the units that the pilot's start explained, plus a set of targets.

    Args:
        world_: The ``world`` output, whose order marks the units explained at the start.
        wiki: The registry at the start, for the analysis that the model runs.

    Returns:
        A function from a set of verified target slugs to the coverage, cached by set.
    """
    from openinterpretability.explain import _slug
    from openinterpretability.explain.explain_coverage import _log_prob, _share, keep_hooks

    runner, means, found = _analysis(wiki)
    token = found.result.token_id
    order = [(tuple(u), a, s, x) for u, a, s, x in world_["order"]]
    start = {u for u, _, _, explained in order if explained}
    by_slug = {_slug(MODEL, u): u for u, *_ in order}
    # The coverage is the share of the answer's log-probability that the kept units bring
    # back. It is 0 with every unit mean-ablated and 1 with none, as in prompt_coverage.
    clean = _log_prob(runner, PROMPT, token, -1)
    ablated = _log_prob(runner, PROMPT, token, -1, keep_hooks(runner, means, []))
    cache: dict = {}  # a replay meets the same set many times

    def coverage(verified: frozenset) -> float:
        """The coverage with ``verified`` explained too.

        Args:
            verified: The slugs of the targets that the replay verified.
        """
        if verified not in cache:
            keep = start | {by_slug[s] for s in verified if s in by_slug}
            kept = _log_prob(runner, PROMPT, token, -1, keep_hooks(runner, means, sorted(keep)))
            cache[verified] = _share(clean, ablated, kept) or 0.0
        return cache[verified]

    return coverage


@cli.command()
@click.option("--world", "world_file", type=click.Path(path_type=Path), required=True)
@click.option("--outcomes", "outcomes_file", type=click.Path(path_type=Path), required=True)
@click.option("--wiki", type=click.Path(path_type=Path), required=True)
@click.option("--until", required=True, help="The pilot's end, as an ISO time in UTC.")
@click.option("--seeds", type=int, default=200, show_default=True)
@click.option(
    "--odds", type=click.Choice(["registry", "pilot"]), default="registry", show_default=True,
    help="Count the odds from the registry before the pilot, or from the pilot's own draws.",
)  # fmt: skip
@click.option("--chances", type=click.Path(exists=True, path_type=Path),
              help="verdict_chances.py's output: replay the stop rule of #3960 too.")  # fmt: skip
@click.option(
    "--skip-below",
    multiple=True,
    type=float,
    help="--chances: drop a target if its next attempt's chance is below this.",
)
@click.option(
    "--calibrated",
    type=click.Path(exists=True, path_type=Path),
    help="verdict_chances.py --calibrated's output: the Kelly rules (#3960).",
)
@click.option(
    "--rate", multiple=True, type=float, help="--calibrated: dollars per unit of coverage."
)
@click.option(
    "--cost", default=1.57, show_default=True, help="--calibrated: dollars per experiment."
)
@click.option("--variant", "variants", multiple=True, type=click.Choice(replay_rules.KELLY),
              help="--calibrated: the Kelly rules to replay; all with none.")  # fmt: skip
@click.option("--out", type=click.Path(path_type=Path))
def replay(  # long-function: one argument per option, then one replay per rule
    world_file: Path, outcomes_file: Path, wiki: Path, until: str, seeds: int,
           odds: str, chances: Path | None, skip_below: tuple[float, ...],
           calibrated: Path | None, rate: tuple[float, ...], cost: float,
           variants: tuple[str, ...], out: Path | None) -> None:  # fmt: skip
    """Replay both rules on the pilot's outcomes, and print the experiments each needs.

    Args:
        world_file: The ``world`` output.
        outcomes_file: The ``outcomes`` output.
        wiki: The registry as it stood when the pilot started, for the odds.
        until: The pilot's end: the draws before it are the pilot's.
        seeds: Seeds for the attempts that the pilot didn't make.
        odds: ``registry`` or ``pilot``: what the odds are counted from. ``pilot`` is a
            check of what better-fitted odds would give, and it uses the outcomes that it
            replays.
        chances: The predicted chance of each pilot attempt, by unit (#3960).
        skip_below: The thresholds of the stop rule, one replay each.
        calibrated: The calibrated chance and Beta of each pilot attempt (#3960).
        rate: The dollars per unit of coverage, one set of Kelly replays each.
        cost: The dollars per experiment.
        variants: The Kelly rules to replay.
        out: A JSON file for the full result.
    """
    from openinterpretability.planning.planner import load_states

    world_ = json.loads(world_file.read_text())
    rows = json.loads(outcomes_file.read_text())
    coverage = _coverage(world_, wiki)
    registry = {slug: state.history for slug, state in load_states(wiki).items()}
    prior = pilot_histories(rows) if odds == "pilot" else registry
    pilot = [row for row in rows if row["time"] < until]
    pilot_units = _units(world_, pilot, registry)
    reached = {u.slug for u in pilot_units if any(o[0] == "VERIFIED" and o[2] for o in u.observed)}
    goal = coverage(frozenset(reached))
    spent = sum(len(u.observed) for u in pilot_units)
    click.echo(f"start {coverage(frozenset()):.3f}; the pilot's {spent} experiments on targets "
               f"reach {goal:.3f} ({len(reached)} targets verified)")  # fmt: skip
    result = {"goal": goal, "start": coverage(frozenset()), "pilot": spent, "odds": odds,
              "rules": {}}  # fmt: skip
    for rule in ("first", "expected"):
        counts, traces = [], []
        for seed in range(seeds):
            units = _units(world_, rows, registry)
            n, trace = simulate(units, rule, coverage, goal, prior, random.Random(seed),
                            learn=odds == "registry")  # fmt: skip
            counts.append(n)
            traces.append(trace)
        done = [n for n in counts if n is not None]
        summary = dict(median=statistics.median(done) if done else None,
                       low=min(done, default=None), high=max(done, default=None),
                       missed=len(counts) - len(done))  # fmt: skip
        result["rules"][rule] = summary | {"counts": counts, "traces": traces}
        click.echo(f"{rule}: {summary}")

    def run(seed: int, **rules):
        """One replay of the pilot under ``rules`` (``simulate``'s keywords), from ``seed``.

        Args:
            seed: The seed of the attempts that the pilot didn't make.
            **rules: ``rule``, ``skip``, ``score`` and ``stop``.
        """
        units = _units(world_, rows, registry)
        return simulate(units, rules.pop("rule", "first"), coverage, goal, prior,
                        random.Random(seed), learn=False, **rules)  # fmt: skip

    from openinterpretability.planning.verify_odds import VerifyOdds

    base = VerifyOdds.from_states({s: SimpleNamespace(history=h) for s, h in registry.items()})
    predicted = json.loads(chances.read_text()) if chances else {}
    beliefs = json.loads(calibrated.read_text()) if calibrated else {}
    replay_rules.replay_stops(result, run, predicted, skip_below, seeds)
    replay_rules.replay_kelly(result, run, beliefs, base, rate if calibrated else (), cost,
                              variants, seeds)  # fmt: skip
    if out is not None:
        out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli()
