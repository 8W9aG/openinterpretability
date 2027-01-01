"""Replay the #7005 pilot's draws under two ranking rules, to compare them (#7393).

The pilot ran ``explain --run`` on one prompt of pythia-70m. Each draw took the first
target, in the plan's gain order, that still needed work. #7393 ranks the targets by
expected gain instead: the gain times the chance that the next experiment verifies the
target (:mod:`openinterpretability.planning.verify_odds`). This script asks how many experiments
each rule needs to reach the coverage that the pilot reached.

It also replays the joint run of the #7005 family (#8049). ``world --prompts`` plans the
family with today's ``explain_family.prepare_family``, and ``outcomes --run`` reads the
run's ``slot-*.out`` files.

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
- **Joint world.** ``world --prompts FILE --target T`` builds the joint plan's targets and
  each prompt's start state. Its coverage is the lowest coverage of the prompts.
- **Joint outcomes.** ``outcomes --run DIR`` reads ``slot-*.out`` in ``DIR``: each
  experiment's target, attempt number, verdict and PR. It fills balanced accuracy from
  the merged record in ``wiki``.

Run, in order (``$S`` is a scratch folder):

    uv run python scripts/replay_draws.py outcomes --since 2026-11-27T14:27:00Z \\
        --out $S/outcomes.json
    git archive <commit at the start> wiki | tar -x -C $S/start
    uv run python scripts/replay_draws.py world --wiki $S/start/wiki --out $S/world.json
    uv run python scripts/replay_draws.py replay --world $S/world.json \\
        --outcomes $S/outcomes.json --wiki $S/start/wiki --until 2026-11-28T14:52:00Z

For a joint run:

    uv run python scripts/replay_draws.py outcomes --run logs/explain-run-<time> \\
        --wiki wiki --out $S/joint-outcomes.json
    uv run python scripts/replay_draws.py world --prompts $S/prompts.txt --target 0.9 \\
        --wiki $S/start/wiki --out $S/joint-world.json
    uv run python scripts/replay_draws.py replay --world $S/joint-world.json \\
        --outcomes $S/joint-outcomes.json --wiki $S/start/wiki --seeds 10

Add ``--odds pilot`` to count the odds from the pilot's own draws instead.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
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
ATTEMPT = re.compile(r"experiment \d+/\d+: (\S+), attempt (\d+)")
RESULT = re.compile(r"^RESULT:\s+(\S+)\s+(.*?)\s+(open|merged|closed)\s*$")
URL = re.compile(r"https?://\S+")
VERDICTS = frozenset({"VERIFIED", "NEEDS_REVISION", "REJECTED"})
RUN_DATE = re.compile(r"explain-run-(\d{4})(\d{2})(\d{2})T")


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


def _target_slug(result_slug: str, label: str) -> str:
    """The target slug of an experiment line's label, in ``result_slug``'s model.

    Args:
        result_slug: The slug of the record that the experiment's PR adds.
        label: The experiment line's label, such as ``L5/N743+`` or ``L2/H3``.

    Returns:
        The target's slug.

    Examples:
        >>> _target_slug("m/L5/N743-negative", "L5/N743+")
        'm/L5/N743-positive'
        >>> _target_slug("m/L2/H3", "L2/H3")
        'm/L2/H3'
    """
    model = result_slug.rsplit("/", 2)[0]
    if label.endswith("+"):
        return f"{model}/{label[:-1]}-positive"
    if label.endswith(("-", "−")):
        return f"{model}/{label[:-1]}-negative"
    return result_slug


def _run_rows(run_dir: Path) -> list[dict]:
    """The experiments in a run's ``slot-*.out`` files, in attempt order.

    Each experiment line gives the target and attempt number; the following ``RESULT`` line
    gives the record's slug, verdict and PR. A verdict outside :data:`VERDICTS`, such as a
    stopped scan, has no record, so its status is None. Rows are ordered by attempt number so
    each unit's attempts are in order.

    Args:
        run_dir: The run's folder, with its ``slot-<k>.out`` files.

    Returns:
        The outcome rows.
    """
    rows = []
    for path in sorted(run_dir.glob("slot-*.out")):
        label, attempt = None, None
        for line in path.read_text(encoding="utf-8").splitlines():
            found = ATTEMPT.search(line)
            if found:
                label, attempt = found.group(1), int(found.group(2))
                continue
            if not line.startswith("RESULT:"):
                continue
            matched = RESULT.match(line)
            if matched is None:
                continue
            slug, middle, state = matched.groups()
            url = URL.search(middle)
            link = url.group(0) if url else None
            pr = int(link.rstrip("/").split("/")[-1]) if link else None
            text = middle[: middle.index(link)].strip() if link else middle.strip()
            rows.append(dict(time="", pr=pr, state=state, slug=slug,
                             target=_target_slug(slug, label) if label else slug,
                             attempt=attempt if attempt is not None else 0,
                             status=text if text in VERDICTS else None, accuracy=None))
    rows.sort(key=lambda row: row["attempt"])
    return rows


def _record_between(wiki: Path, slug: str, pr: dict) -> tuple[str | None, float | None]:
    """The verdict status and balanced accuracy of the record that a merged PR added.

    Args:
        wiki: The registry, which holds the records.
        slug: The record's unit slug.
        pr: The PR's metadata, with ``state``, ``createdAt`` and ``mergedAt``.

    Returns:
        ``(status, balanced_accuracy)``, each None when no record is in the PR's window.
    """
    if pr.get("state") != "MERGED" or not pr.get("mergedAt"):
        return None, None
    low, high = _when(pr["createdAt"]), _when(pr["mergedAt"])
    for path in sorted((wiki / "experiments" / slug).glob("*.json")):
        if low <= datetime.strptime(path.name[:15], "%Y%m%dT%H%M%S") <= high:
            verdict = json.loads(path.read_text()).get("verdict") or {}
            return verdict.get("status"), (verdict.get("metrics") or {}).get("balanced_accuracy")
    return None, None


def _pr_list(query: str) -> list[dict]:
    """The GitHub PRs that match ``query``, with the fields that the outcomes need.

    Args:
        query: The pull request search query.

    Returns:
        The PR metadata dicts.
    """
    listed = subprocess.run(
        ["gh", "pr", "list", "--state", "all", "--search", query, "--limit", "500",
         "--json", "number,title,state,createdAt,mergedAt,body"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return json.loads(listed)


def _run_query(run_dir: Path, since: str | None) -> str:
    """The PR search query for a run's slot logs.

    Args:
        run_dir: The run's folder, named ``explain-run-<YYYYMMDD>T<HHMMSS>Z``.
        since: The known start, if the folder's name has no date.

    Returns:
        The query.
    """
    dates = RUN_DATE.search(run_dir.name)
    start = (
        f"{dates.group(1)}-{dates.group(2)}-{dates.group(3)}"
        if dates
        else (since or "")[:10]
    )
    files = list(run_dir.glob("slot-*.out"))
    latest = max((path.stat().st_mtime for path in files), default=None)
    end = (
        (datetime.fromtimestamp(latest, UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        if latest is not None
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    return f"experiment pythia-70m in:title created:{start}..{end}" if start else (
        "experiment pythia-70m in:title"
    )


@cli.command()
@click.option("--since", default=None, help="The pilot's start, as an ISO time in UTC.")
@click.option(
    "--run",
    "run_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="A run's folder with slot-*.out files, instead of the pilot's PRs.",
)
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def outcomes(since: str | None, run_dir: Path | None, wiki: Path, out: Path) -> None:
    """The pilot's or a joint run's draws, in order, with each one's verdict and accuracy.

    Args:
        since: The pilot's start.
        run_dir: A joint run's folder, with its ``slot-*.out`` files.
        wiki: The registry now, which holds the records that the draws added.
        out: The JSON file to write.

    Raises:
        click.UsageError: Neither ``--since`` nor ``--run`` is given.
    """
    if run_dir is None and since is None:
        raise click.UsageError("give --since or --run")
    if run_dir is not None:
        rows = _run_rows(run_dir)
        prs = {pr["number"]: pr for pr in _pr_list(_run_query(run_dir, since))}
        for row in rows:
            pr = prs.get(row["pr"])
            if pr is None:
                continue
            row["time"] = pr["createdAt"]
            _, row["accuracy"] = _record_between(wiki, row["slug"], pr)
        out.write_text(json.dumps(rows, indent=1) + "\n")
        click.echo(f"{len(rows)} draws -> {out}")
        return
    since = since or ""
    query = f"experiment pythia-70m in:title created:>={since[:10]}"
    rows = []
    for pr in sorted(_pr_list(query), key=lambda p: p["createdAt"]):
        match, seed = TITLE.search(pr["title"]), SEED.match(pr["body"] or "")
        if pr["createdAt"] < since or not match or (seed and seed[1] != "0"):
            continue  # a nonzero seed is a random draw; a targeted one has 0, or no line
        slug = f"EleutherAI--pythia-70m/L{match[1]}/{match[2]}"
        status, accuracy = _record_between(wiki, slug, pr)
        rows.append(dict(time=pr["createdAt"], pr=pr["number"], state=pr["state"], slug=slug,
                         status=status, accuracy=accuracy))  # fmt: skip
    out.write_text(json.dumps(rows, indent=1) + "\n")
    click.echo(f"{len(rows)} draws -> {out}")


def _measure():
    """The model and its unit means, on the CPU with the pilot's corpus sample."""
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.runs.cli_explain import _default_corpus
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    runner = _load_runner(MODEL, "cpu", "float32")
    texts = read_corpus(_default_corpus())[0]
    means = unit_means(runner, MODEL, texts, MEAN_TOKENS)
    return runner, means


def _analysis(wiki: Path):
    """The model, its unit means and the prompt's analysis on the registry at ``wiki``.

    Args:
        wiki: The registry.
    """
    from openinterpretability.cli.runs.cli_explain import Ask, _analyse, _answer, _default_corpus

    runner, means = _measure()
    ask = Ask(MODEL, PROMPT, _answer(runner, None), -1, 20, 8, 0.9, 10)
    return runner, means, _analyse(runner, means, ask, wiki)


def joint_world(founds, asks, prepared) -> dict:
    """The joint world: each prompt's start state, and the plan's targets with their units.

    Args:
        founds: Each prompt's analysis.
        asks: Each prompt's question, in the same order.
        prepared: The prepared joint run from ``explain_family.prepare_family``.

    Returns:
        The world dict, with ``prompts`` and ``targets``. Each target gives its ``units``
        and the ``prompts`` whose coverage it can change.
    """
    from openinterpretability.circuit_draws.targets import slug_of
    from openinterpretability.explain import _slug

    units_by_slug: dict[str, list] = {}
    where: dict[str, set[int]] = defaultdict(set)
    for i, found in enumerate(founds):
        seen: set[str] = set()
        for unit, _, _, _ in found.result.order:
            slug = _slug(MODEL, unit)
            units_by_slug.setdefault(slug, [list(unit)])
            if slug not in seen:
                seen.add(slug)
                where[slug].add(i)
    group_defs = {
        g.name: (
            g.slug if g.kind == "superposition" else slug_of(MODEL, g.name),
            list(g.units),
        )
        for g in founds[0].groups
    }
    for i, found in enumerate(founds):
        for e in found.planned.groups:
            if e.target in group_defs:
                slug, units = group_defs[e.target]
                units_by_slug.setdefault(slug, units)
                where[slug].add(i)
    prompts = [
        dict(
            prompt=ask.prompt,
            token=found.result.token_id,
            position=ask.position,
            explained=[list(u) for u, _, _, done in found.result.order if done],
        )
        for found, ask in zip(founds, asks, strict=True)
    ]
    targets = [
        dict(
            slug=t.slug,
            label=t.label,
            gain=t.gain,
            units=units_by_slug.get(t.slug, []),
            prompts=sorted(where.get(t.slug, set())),
        )
        for t in prepared.chosen
    ]
    return dict(coverage=prepared.before, target=prepared.target, prompts=prompts, targets=targets)


@cli.command()
@click.option("--wiki", type=click.Path(path_type=Path), required=True)
@click.option(
    "--prompts",
    "prompts_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="A family of prompts, one per line: build the joint plan's world instead.",
)
@click.option("--target", default=0.9, show_default=True, type=click.FloatRange(0, 1),
              help="--prompts: the coverage target of the joint plan.")  # fmt: skip
@click.option("--out", type=click.Path(path_type=Path), required=True)
def world(wiki: Path, prompts_file: Path | None, target: float, out: Path) -> None:
    """Plan the prompt or prompt family on ``wiki``: the targets, gains and start state.

    Args:
        wiki: The registry as it stood when the pilot started.
        prompts_file: With it, the family's prompts, one per line.
        target: With ``prompts_file``, the coverage target of the joint plan.
        out: The JSON file to write.
    """
    if prompts_file is not None:
        from openinterpretability.cli.runs.cli_explain import Ask
        from openinterpretability.explain.explain_family import (
            analyse_family,
            prepare_family,
            read_prompts,
        )

        runner, means = _measure()
        asks = [Ask(MODEL, prompt, None, -1, 20, 8, target, 10)
                for prompt in read_prompts(prompts_file)]  # fmt: skip
        founds, scorers = analyse_family(runner, means, asks, wiki)
        prepared = prepare_family(founds, asks, (runner, means), wiki, target, scorers=scorers)
        found_world = joint_world(founds, asks, prepared)
        out.write_text(json.dumps(found_world, indent=1) + "\n")
        click.echo(f"{len(found_world['targets'])} targets for {len(asks)} prompts, lowest "
                   f"coverage {prepared.before:.3f} -> {out}")  # fmt: skip
        return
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
        target = row.get("target")
        if target is not None:
            if target in units:
                counted = row["status"] is not None and slug == target
                units[target].observed.append(
                    [row["status"] or "NONE", row["accuracy"], counted]
                )
            continue
        other = slug.replace("-negative", "-positive") if slug.endswith("-negative") else None
        if slug in units:  # a draw with no record (a closed draft) spends an attempt only
            counted = row["status"] is not None
            units[slug].observed.append([row["status"] or "NONE", row["accuracy"], counted])
        elif other in units:
            units[other].observed.append([row["status"] or "NONE", row["accuracy"], False])
    return list(units.values())


def _unit_from_slug(slug: str) -> tuple[int, int, str] | None:
    """The unit tuple of a pole or head slug, or None when the slug is not one.

    Args:
        slug: A unit slug, such as ``m/L5/N907-positive`` or ``m/L2/H3``.

    Returns:
        ``(layer, index, pole)``, or None.

    Examples:
        >>> _unit_from_slug("m/L5/N907-positive")
        (5, 907, 'positive')
        >>> _unit_from_slug("m/L2/H3")
        (2, 3, 'head')
        >>> _unit_from_slug("m/circuits/C4") is None
        True
    """
    parts = slug.rsplit("/", 2)
    if len(parts) != 3 or len(parts[1]) < 2 or not parts[1].startswith("L"):
        return None
    try:
        layer = int(parts[1][1:])
    except ValueError:
        return None
    last = parts[2]
    if last.startswith("H") and last[1:].isdigit():
        return layer, int(last[1:]), "head"
    if last.startswith("N") and last.endswith(("-positive", "-negative")):
        index, pole = last[1:].rsplit("-", 1)
        if index.isdigit():
            return layer, int(index), pole
    return None


def joint_coverage(world_: dict, scorers: list) -> Callable:
    """The lowest prompt's coverage of the world's start state, plus verified targets.

    Args:
        world_: The joint ``world`` output.
        scorers: One coverage measure per prompt, in the prompts' order.

    Returns:
        A function from a set of verified target slugs to the lowest prompt's coverage,
        cached by set.
    """
    units = {t["slug"]: [tuple(u) for u in t.get("units", [])] for t in world_["targets"]}
    where = {t["slug"]: set(t.get("prompts", [])) for t in world_["targets"]}
    cache: dict = {}  # a replay meets the same set many times

    def lookup(slug: str) -> tuple[list, set[int]]:
        """The unit or units of ``slug`` and the prompts whose coverage they can change.

        Args:
            slug: A target slug, or a run target that the world does not plan.
        """
        if slug in units:
            return units[slug], where[slug]
        unit = _unit_from_slug(slug)
        return ([unit] if unit is not None else []), set(range(len(scorers)))

    def coverage(verified: frozenset) -> float:
        """The lowest prompt's coverage with ``verified`` explained too.

        Args:
            verified: The slugs of the targets that the replay verified.
        """
        if verified not in cache:
            shares = []
            for i, sc in enumerate(scorers):
                extra = [
                    unit
                    for slug in sorted(verified)
                    if i in lookup(slug)[1]
                    for unit in lookup(slug)[0]
                ]
                raw = sc.raw([extra])[0]
                shares.append(0.0 if raw is None else min(raw, 1.0))
            cache[verified] = min(shares) if shares else 0.0
        return cache[verified]

    return coverage


def _joint_coverage(world_: dict, wiki: Path) -> Callable:
    """The joint world's lowest-prompt coverage, measured on the model.

    Args:
        world_: The joint ``world`` output.
        wiki: The registry at the start, which the coverage measures.
    """
    from openinterpretability.explain.explain_coverage import scorer

    runner, means = _measure()
    scorers = [
        scorer(
            runner,
            means,
            prompt["prompt"],
            prompt["token"],
            prompt["position"],
            [tuple(u) for u in prompt["explained"]],
        )
        for prompt in world_["prompts"]
    ]
    return joint_coverage(world_, scorers)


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


def _rules(no_expected: bool) -> tuple[str, ...]:
    """The ranking rules that ``replay`` runs.

    Args:
        no_expected: Whether to skip the expected-gain rule.

    Returns:
        The rule names, in order.

    Examples:
        >>> _rules(False), _rules(True)
        (('first', 'expected'), ('first',))
    """
    return ("first",) if no_expected else ("first", "expected")


@cli.command()
@click.option("--world", "world_file", type=click.Path(path_type=Path), required=True)
@click.option("--outcomes", "outcomes_file", type=click.Path(path_type=Path), required=True)
@click.option("--wiki", type=click.Path(path_type=Path), required=True)
@click.option("--until", default=None, help="The pilot's end, as an ISO time in UTC.")
@click.option("--no-expected", is_flag=True, help="Skip the expected-gain rule.")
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
    world_file: Path, outcomes_file: Path, wiki: Path, until: str | None, no_expected: bool,
    seeds: int,
           odds: str, chances: Path | None, skip_below: tuple[float, ...],
           calibrated: Path | None, rate: tuple[float, ...], cost: float,
           variants: tuple[str, ...], out: Path | None) -> None:  # fmt: skip
    """Replay both rules on the pilot's outcomes, and print the experiments each needs.

    Args:
        world_file: The ``world`` output.
        outcomes_file: The ``outcomes`` output.
        wiki: The registry as it stood when the pilot started, for the odds.
        until: The pilot's end: the draws before it are the pilot's. Not needed for a
            joint world, whose outcomes are all the run's draws.
        no_expected: Skip the expected-gain rule.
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
    Raises:
        click.UsageError: ``--until`` is missing for a single-prompt world.
    """
    from openinterpretability.planning.planner import load_states

    world_ = json.loads(world_file.read_text())
    rows = json.loads(outcomes_file.read_text())
    joint = "prompts" in world_
    if joint:
        coverage = _joint_coverage(world_, wiki)
        pilot = rows
    else:
        if until is None:
            raise click.UsageError("--until is needed unless the world is a joint plan")
        coverage = _coverage(world_, wiki)
        pilot = [row for row in rows if row["time"] < until]
    registry = {slug: state.history for slug, state in load_states(wiki).items()}
    prior = pilot_histories(rows) if odds == "pilot" else registry
    pilot_units = _units(world_, pilot, registry)
    reached = {u.slug for u in pilot_units if any(o[0] == "VERIFIED" and o[2] for o in u.observed)}
    if joint:  # a run target that today's planner leaves out still counts in the run's coverage
        reached |= {
            row.get("target") or row["slug"]
            for row in pilot
            if row["status"] == "VERIFIED"
        }
    goal = coverage(frozenset(reached))
    spent = len(pilot) if joint else sum(len(u.observed) for u in pilot_units)
    click.echo(f"start {coverage(frozenset()):.3f}; the {'run' if joint else 'pilot'}'s "
               f"{spent} experiments on targets reach {goal:.3f} "
               f"({len(reached)} targets verified)")  # fmt: skip
    result = {"goal": goal, "start": coverage(frozenset()), "pilot": spent, "odds": odds,
              "rules": {}}  # fmt: skip
    for rule in _rules(no_expected):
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
        if rules.get("rule") == "score":  # a target without a gain has no positive stake
            units = [u for u in units if (u.gain or 0.0) > 0]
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
