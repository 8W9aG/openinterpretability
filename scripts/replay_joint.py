"""The joint-run half of ``scripts/replay_draws.py`` (#8049).

It builds a joint plan's world with ``explain_family.prepare_family``, reads a run's
``slot-*.out`` outcomes, and measures the lowest prompt's coverage. ``replay_draws.py``
registers the ``outcomes`` and ``world`` commands from here.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click

MODEL = "EleutherAI/pythia-70m"
MEAN_TOKENS = 20000  # the pilot's record: inputs.means_tokens
MAX_ATTEMPTS = 5  # the pilot's --max-attempts
TITLE = re.compile(r"EleutherAI--pythia-70m-L(\d+)-(N\d+-(?:positive|negative)|H\d+)")
SEED = re.compile(r"open-interpretability next seed: (\d+)")
ATTEMPT = re.compile(r"experiment \d+/\d+: (\S+), attempt (\d+)")
RESULT = re.compile(r"^RESULT:\s+(\S+)\s+(.*?)\s+(open|merged|closed)\s*$")
URL = re.compile(r"https?://\S+")
VERDICTS = frozenset({"VERIFIED", "NEEDS_REVISION", "REJECTED"})
RUN_DATE = re.compile(r"explain-run-(\d{4})(\d{2})(\d{2})T")


def _when(text: str) -> datetime:
    """A GitHub time stamp as a naive UTC datetime.

    Args:
        text: The stamp, such as ``2026-11-27T14:30:05Z``.
    """
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S")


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
        # Pair each experiment line with the RESULT line that follows it.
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
            rows.append(
                dict(
                    time="",
                    pr=pr,
                    state=state,
                    slug=slug,
                    target=_target_slug(slug, label) if label else slug,
                    attempt=attempt if attempt is not None else 0,
                    status=text if text in VERDICTS else None,
                    accuracy=None,
                )
            )
    # Attempt order keeps each unit's observed outcomes in sequence.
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
    start = f"{dates.group(1)}-{dates.group(2)}-{dates.group(3)}" if dates else (since or "")[:10]
    files = list(run_dir.glob("slot-*.out"))
    latest = max((path.stat().st_mtime for path in files), default=None)
    end = (
        (datetime.fromtimestamp(latest, UTC) + timedelta(days=1)).strftime("%Y-%m-%d")
        if latest is not None
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    return (
        f"experiment pythia-70m in:title created:{start}..{end}"
        if start
        else ("experiment pythia-70m in:title")
    )


@click.command()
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


def joint_world(  # long-function: builds each prompt's start state and each target's units
    founds, asks, prepared
) -> dict:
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
    # Map each unit slug to its tuple and the prompts whose order holds it.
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
    # A planned group keeps all of its member units on the prompts that planned it.
    for i, found in enumerate(founds):
        for e in found.planned.groups:
            if e.target in group_defs:
                slug, units = group_defs[e.target]
                units_by_slug.setdefault(slug, units)
                where[slug].add(i)
    # Each prompt's start state: its token, position and explained units.
    prompts = [
        dict(
            prompt=ask.prompt,
            token=found.result.token_id,
            position=ask.position,
            explained=[list(u) for u, _, _, done in found.result.order if done],
        )
        for found, ask in zip(founds, asks, strict=True)
    ]
    # The plan's targets, in its order, with the units and prompts each one changes.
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


@click.command()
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
        from replay_draws import _measure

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
    from replay_draws import _analysis

    from openinterpretability.planning.explanation_targets import by_gain, targets

    _, _, found = _analysis(wiki)
    ordered = [*found.planned.experiments, *by_gain(found.planned.groups)]
    rows = [dict(slug=t.slug, label=t.label, gain=t.gain)
            for t in targets(ordered, MODEL, found.groups)]  # fmt: skip
    order = [[list(u), a, s, x] for u, a, s, x in found.result.order]
    out.write_text(json.dumps(dict(coverage=found.coverage.get("coverage"), targets=rows,
                                   order=order), indent=1) + "\n")  # fmt: skip
    click.echo(f"{len(rows)} targets, coverage {found.coverage.get('coverage'):.3f} -> {out}")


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


def _joint_coverage(world_: dict) -> Callable:
    """The joint world's lowest-prompt coverage, measured on the model.

    Args:
        world_: The joint ``world`` output.
    """
    from replay_draws import _measure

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
