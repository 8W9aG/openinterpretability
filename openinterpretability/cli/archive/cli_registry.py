"""Registry-maintenance commands: ``wiki``, ``stats`` and ``next``."""

from __future__ import annotations

import json
from pathlib import Path

import click
from click.core import ParameterSource

from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.cli.archive.cli_registry_helpers import (
    _describe,
    _ledger_rows,
    _newest,
    _print_next_turn,
    _print_steps,
    _refuse_while_paused,
)
from openinterpretability.core.paths import experiments_dir
from openinterpretability.planning.planner import DEFAULT_EPSILON


@cli.command()
@click.option(
    "--import-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Import loose audit records (*.json) found here as experiments.",
)
@click.option(
    "--github-wiki",
    type=click.Path(file_okay=False, path_type=Path),
    help="Also write the pages, with flat names, into this checkout of the GitHub Wiki "
    "(#3253). New experiment and stop pages are added; existing ones are not changed.",
)
@click.option(
    "--repo-url",
    help="The repository for links to files on main (default: the project's repository).",
)
@click.option(
    "--guard-edits",
    is_flag=True,
    help="Before the export, undo each change to the --github-wiki checkout after the "
    "export's newest commit, except a change to a Discussion section (#3253).",
)
@wiki_dir_option()
def wiki(import_dir, github_wiki, repo_url, guard_edits, wiki_dir):
    """Rebuild the wiki indexes, importing loose records as experiments if asked.

    \f
    Args:
        import_dir: Directory of loose audit JSON files to import, or ``None``.
        github_wiki: GitHub Wiki checkout directory to export pages into, or ``None``.
        repo_url: Repository URL for links to files on ``main``, or ``None`` for default.
        guard_edits: Undo post-export edits in ``github_wiki`` before exporting.
        wiki_dir: Registry wiki directory.

    Examples:
        >>> from click.testing import CliRunner
        >>> CliRunner().invoke(wiki, ["--guard-edits"]).output.splitlines()[-1]
        'Error: --guard-edits needs --github-wiki'
    """
    if guard_edits and github_wiki is None:
        click.get_current_context().fail("--guard-edits needs --github-wiki")
    from openinterpretability.builder.archive.wiki import backfill
    from openinterpretability.builder.compiler import load_records

    written = backfill(load_records(import_dir) if import_dir else [], wiki_dir)
    for page in written:
        click.echo(f"Wiki: {page}")
    click.echo(f"{len(written)} new experiments; indexes rebuilt in {wiki_dir}")
    if github_wiki is not None:
        from openinterpretability.builder.archive.github_wiki import export_github_wiki
        from openinterpretability.core.project import project_links

        if guard_edits:  # first, so that the write-once export never keeps a forbidden edit
            from openinterpretability.builder.archive.github_wiki_guard import guard_wiki

            undone = guard_wiki(github_wiki)
            click.echo("".join(f"GitHub Wiki: undid an edit to {p}\n" for p in undone), nl=False)
            click.echo(f"GitHub Wiki: {len(undone)} edits undone")
        result = export_github_wiki(wiki_dir, github_wiki, repo_url or project_links()["repo_url"])
        click.echo(
            f"GitHub Wiki: {len(result.created)} new pages, "
            f"{len(result.regenerated)} regenerated in {github_wiki}"
        )


def registry_stats(records, set_aside: int = 0) -> str:  # long-function: nested helper docstrings
    """Return the state of the registry.

    That is the experiments, units and models, the VERIFIED and self-reviewed shares, and
    the protocol versions that computed the verdicts. ``set_aside`` is how many records the
    errata left out of ``records``.

    Args:
        records: Audit records to count.
        set_aside: Number of records that errata excluded from ``records``.

    Returns:
        One line for the registry, one for each model, and one for the protocol versions.

    Examples:
        >>> print(registry_stats([], set_aside=1))
        Registry: 0 experiments on 0 units; VERIFIED 0/0, self-reviewed 0/0, 0 models
        Protocol versions: none
        Set aside by errata, and not counted: 1 experiments
    """
    from collections import Counter

    def share(n: int, of: int) -> str:
        """Format ``n`` out of ``of`` as a count and percentage.

        Args:
            n: Numerator count.
            of: Total count.
        """
        return f"{n}/{of} ({100 * n / of:.0f}%)" if of else "0/0"

    def summary(rs) -> str:
        """Summarise experiments, units, VERIFIED share and self-reviewed share for ``rs``.

        Args:
            rs: Audit records for one group.
        """
        units = {r.submission.identifier.slug for r in rs}
        reviewed = [r for r in rs if r.verdict is not None]
        verified = sum(r.is_verified for r in rs)
        self_reviewed = sum(r.self_reviewed for r in reviewed)
        return (
            f"{len(rs)} experiments on {len(units)} units; VERIFIED {share(verified, len(rs))}, "
            f"self-reviewed {share(self_reviewed, len(reviewed))}"
        )

    by_model: dict[str, list] = {}
    for r in records:
        by_model.setdefault(r.submission.identifier.model_name, []).append(r)
    versions = Counter(
        (r.verdict.policy.protocol_version if r.verdict.policy else "< 0.2")
        for r in records
        if r.verdict is not None
    )
    lines = [f"Registry: {summary(records)}, {len(by_model)} models"]
    lines += [f"  {model}: {summary(rs)}" for model, rs in sorted(by_model.items())]
    lines.append(
        "Protocol versions: "
        + (", ".join(f"{v} ×{n}" for v, n in sorted(versions.items(), key=_newest)) or "none")
    )
    if set_aside:
        lines.append(f"Set aside by errata, and not counted: {set_aside} experiments")
    return "\n".join(lines)


@cli.command()
@wiki_dir_option()
def stats(wiki_dir):
    """Print the state of the registry.

    It prints experiments, units, models, VERIFIED share, self-reviewed share and the
    protocol versions in use. It counts the records as the site does, with the errata's
    edits applied and the records that they set aside left out.

    \f
    Args:
        wiki_dir: Registry wiki directory.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--wiki-dir", str(getfixture("tmp_path"))]
        >>> CliRunner().invoke(stats, args).output.splitlines()[-1]
        'Protocol versions: none'
    """
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.core.errata import load_errata, standing_records

    records = load_records(experiments_dir(wiki_dir))
    counted = standing_records(records, load_errata(wiki_dir))
    click.echo(registry_stats(counted, set_aside=len(records) - len(counted)))


@cli.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--full", is_flag=True, help="Don't cut probes, examples or the Discussion.")
def show(path, full):
    """Summarise a record, submission, draft, scan evidence (ev.json) or a unit's directory.

    Read this instead of opening the JSON. For a record, it shows the verdict, failed
    gates and probes, scores and each page's Discussion. For a scan, it shows the corpus,
    peak and top examples. For a proposer's hypothesis draft, it checks the draft against
    its schema first. If the draft doesn't match, it exits 2 with the error.

    \f
    Args:
        path: Record, submission, draft, scan evidence, or unit directory path.
        full: Show full probes, examples, and Discussion without truncation.

    Raises:
        click.BadParameter: ``path`` holds nothing that this command can show.

    Examples:
        >>> from click.testing import CliRunner
        >>> path = getfixture("tmp_path") / "notes.json"
        >>> _ = path.write_text("{}")
        >>> CliRunner().invoke(show, [str(path)]).exit_code
        2
    """
    from openinterpretability.show import show as summarise

    try:
        click.echo(summarise(path, full))
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="PATH") from exc


@cli.command(name="next")
@wiki_dir_option()
@click.option("--seed", type=int, help="Reproduce a previous choice. Default: fresh randomness.")
@click.option(
    "--epsilon",
    default=DEFAULT_EPSILON,
    show_default=True,
    type=click.FloatRange(0, 1),
    help="Probability of exploring a uniformly random new neuron.",
)
@click.option(
    "--temperature",
    default=1.0,
    show_default=True,
    type=click.FloatRange(min=0.05),
    help="Higher flattens the weights (more exploration among follow-ups).",
)
@click.option(
    "--model",
    "models",
    multiple=True,
    help="Model(s) to explore. Default: [tool.openinterpretability] models in pyproject.toml.",
)
@click.option(
    "--claims/--no-claims",
    default=True,
    show_default=True,
    help="Down-weight neurons claimed by open PRs (needs `gh`).",
)
@click.option("--top", default=0, show_default=True, help="Also list the N heaviest candidates.")
@click.option("--json", "as_json", is_flag=True, help="Print the full plan as JSON.")
@click.option(
    "--steps",
    is_flag=True,
    help="Also print every step of the draw as exact commands: claim, history, run, post.",
)
@click.option(
    "--corpus",
    default="corpus.jsonl",
    show_default=True,
    help="For --steps: a fixed corpus a new scan reads (default: the model's weekly corpus).",
)
@click.option(
    "--fresh-corpus",
    is_flag=True,
    help="For --steps: build a per-draw corpus from the draw's seed instead of the weekly "
    "corpus. Not with --corpus.",
)
@click.option(
    "--proposer",
    help="For --steps: a LiteLLM model for `audit`. Default: the neuron-proposer subagent.",
)
@click.option(
    "--reviewer",
    help="For --steps: a LiteLLM model for `verify`. Default: the neuron-reviewer and "
    "explanation-judge subagents.",
)
@click.option(
    "--judge",
    default="auto",
    show_default=True,
    help="For --steps: the model that scores the explanation. 'auto' is Jev "
    "(typesafe/jev-latest) when a TypeSafe key is found, else the steps' own judges; "
    "'none' keeps those (#8425).",
)
@click.option(
    "--reviewer-provider",
    help="For --steps: a provider whose own Claude Code session reviews "
    "(`open-interpretability ask`), so the reviewer differs from the driver (#8425).",
)
@click.option(
    "--proposer-provider",
    help="For --steps: a provider whose own Claude Code session proposes "
    "(`open-interpretability ask`), for runs with no driving session (#9215).",
)
@click.option(
    "--until-verified/--no-until-verified", "until_verified", default=None,
    help="Force the draw to keep going on its unit until VERIFIED, or not. Default: a "
    "seeded chance (until_verified.UNTIL_VERIFIED_SHARE).",
)  # fmt: skip
@click.option(
    "--max-turns", default=None, type=click.IntRange(1),
    help="Turns of an until-verified draw, at most. Default: until_verified.MAX_TURNS.",
)  # fmt: skip
@click.option(
    "--continue", "continue_slug", metavar="SLUG",
    help="Print the next turn of an until-verified draw on SLUG: its steps, no claim.",
)  # fmt: skip
def next_experiment(
    wiki_dir,
    seed,
    epsilon,
    temperature,
    models,
    claims,
    top,
    as_json,
    steps,
    corpus,
    fresh_corpus,
    proposer,
    reviewer,
    judge,
    reviewer_provider,
    proposer_provider,
    until_verified,
    max_turns,
    continue_slug,
):
    """Pick the next experiment (randomised; balances exploration and follow-ups).

    While `open-interpretability pause` is in force it draws nothing and exits 75.

    \f
    Args:
        wiki_dir: Registry wiki directory.
        seed: Random seed to repeat a draw, or ``None`` for fresh randomness.
        epsilon: Probability of exploring a random new neuron.
        temperature: Softmax temperature over follow-up candidate weights.
        models: Model names to explore, or empty for the configured defaults.
        claims: Down-weight neurons that open pull requests already claim.
        top: Number of heaviest follow-up candidates to list.
        as_json: Print the draw plan as JSON.
        steps: Record the draw and print exact commands for each step.
        corpus: Fixed corpus file for a new scan under ``--steps``.
        fresh_corpus: Build a per-draw corpus from the seed under ``--steps``.
        proposer: LiteLLM model for ``audit`` steps, or ``None`` for the subagent.
        reviewer: LiteLLM model for ``verify`` steps, or ``None`` for subagents.
        judge: Judge model for ``score`` steps, ``"auto"``, or ``"none"``.
        reviewer_provider: Provider profile for an isolated reviewer session.
        proposer_provider: Provider profile for an isolated proposer session.
        until_verified: Force an until-verified draw, disable it, or ``None`` for chance.
        max_turns: Turn cap for an until-verified draw, or ``None`` for default.
        continue_slug: Unit slug to print the next until-verified turn for.

    Raises:
        click.UsageError: ``fresh_corpus`` and ``corpus`` are both set.
    """
    from openinterpretability.planning import until_verified as uv
    from openinterpretability.planning.planner import plan_next
    from openinterpretability.planning.planner_claims import lock_unclaimed, unit_claims

    _refuse_while_paused()
    max_turns = max_turns or uv.MAX_TURNS
    source = click.get_current_context().get_parameter_source("corpus")
    weekly_corpus = not fresh_corpus and source == ParameterSource.DEFAULT
    from openinterpretability.loops.experiment_run import step_providers

    if continue_slug:
        others = step_providers(judge, reviewer_provider, proposer_provider)
        _print_next_turn(continue_slug, wiki_dir, corpus, proposer, reviewer, weekly_corpus, others)
        return
    if fresh_corpus and source != ParameterSource.DEFAULT:
        raise click.UsageError("--fresh-corpus and --corpus both set the scan's corpus.")
    lock = lock_unclaimed if claims and steps else None  # only a draw that will claim (#8703)
    plan = plan_next(wiki_dir, seed=seed, epsilon=epsilon, temperature=temperature, models=models,
                     claims=unit_claims() if claims else (), lock=lock)  # fmt: skip
    keep = uv.decide(plan.seed, until_verified)
    if as_json:
        click.echo(json.dumps({**json.loads(plan.to_json()), "until_verified": keep,
                               "max_turns": max_turns}, indent=2))  # fmt: skip
        return
    _describe(plan, top)
    if keep:
        click.echo(f"Until verified: yes, at most {max_turns} turns (#4485).")
    if steps:
        turns = max_turns if keep else None
        others = step_providers(judge, reviewer_provider, proposer_provider)
        _print_steps(plan, wiki_dir, corpus, proposer, reviewer, fresh_corpus, turns,
                     weekly_corpus=weekly_corpus, others=others)  # fmt: skip


@cli.command(name="ledger")
@wiki_dir_option()
@click.option("--json", "as_json", is_flag=True, help="Print the summary as JSON.")
def ledger_report(wiki_dir, as_json):
    """Report every recorded draw's outcome, and VERIFIED rates against all draws.

    The ledger (wiki/ledger/) holds every draw that `open-interpretability next --steps` made,
    before its run. A draw with no record and no stop was dropped, or is still running.

    \f
    Args:
        wiki_dir: Registry wiki directory.
        as_json: Print the ledger summary as JSON.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--wiki-dir", str(getfixture("tmp_path"))]
        >>> CliRunner().invoke(ledger_report, args).output.strip()
        "0 draws: {...}. Explore draws: 0, 0 VERIFIED."
    """
    import json

    from openinterpretability.core.records.ledger import load_ledger, resolve, summary

    entries = load_ledger(Path(wiki_dir))
    records, stopped = _ledger_rows(Path(wiki_dir))
    resolved = [(e, *resolve(e, records, stopped)) for e in entries]
    result = summary(resolved)
    if as_json:
        click.echo(json.dumps(result, indent=1))
        return
    for e, outcome, status in resolved:
        what = e.slug or f"{e.model} (seed {e.audit_seed})"
        click.echo(f"{e.timestamp:%Y-%m-%d %H:%M} {e.kind:<18} {what}: {status or outcome}")
    n = result["explore_entries"]
    click.echo(
        f"{result['entries']} draws: {result['outcomes']}. Explore draws: {n}, "
        f"{result['explore_verified']} VERIFIED."
    )
    if n:
        share = result["verified_share_of_finished_explore"]
        click.echo(
            f"VERIFIED share of explore draws: {result['verified_share_of_all_explore']:.1%} "
            f"of all, {share:.1%} of finished."
            if share is not None
            else ""
        )


def record_draw_entry(plan, wiki_dir, turns: int | None = None) -> str:
    """Write the draw's ledger entry before any run (issue #3205), and return its path.

    Args:
        plan: Selected draw plan.
        wiki_dir: Registry wiki directory.
        turns: Maximum turns for an until-verified draw, or ``None``.

    Returns:
        The path of the new entry.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.planning.planner import Candidate
        >>> unit = Candidate("explore", "m", 1.0, "test", (), slug="m/L0/N1-positive")
        >>> plan = SimpleNamespace(choice=unit, seed=7)
        >>> path = record_draw_entry(plan, getfixture("tmp_path"))
        >>> json.loads(Path(path).read_text())["slug"]
        'm/L0/N1-positive'
    """
    from datetime import UTC, datetime

    from openinterpretability.core.records.ledger import DrawEntry, write_entry
    from openinterpretability.loops.draw_steps import draw_slug

    c = plan.choice
    options = c.audit.split() if c.audit else []
    entry = DrawEntry(
        timestamp=datetime.now(UTC).replace(microsecond=0),
        seed=plan.seed,
        kind=c.kind,
        model=c.model,
        slug=draw_slug(c),
        record=c.record,
        audit=c.audit,
        pole_forced=("--pole" in options) if "--random" in options else None,
        until_verified=bool(turns),
        max_turns=turns,
    )
    return str(write_entry(entry, Path(wiki_dir)))
