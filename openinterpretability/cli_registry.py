"""Registry-maintenance commands: ``wiki``, ``stats`` and ``next``."""

from __future__ import annotations

import json
from pathlib import Path

import click
from click.core import ParameterSource

from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.core.paths import experiments_dir
from openinterpretability.planner import DEFAULT_EPSILON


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
    """Rebuild the wiki indexes, importing loose records as experiments if asked."""
    if guard_edits and github_wiki is None:
        click.get_current_context().fail("--guard-edits needs --github-wiki")
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.builder.wiki import backfill

    written = backfill(load_records(import_dir) if import_dir else [], wiki_dir)
    for page in written:
        click.echo(f"Wiki: {page}")
    click.echo(f"{len(written)} new experiments; indexes rebuilt in {wiki_dir}")
    if github_wiki is not None:
        from openinterpretability.builder.github_wiki import export_github_wiki
        from openinterpretability.core.project import project_links

        if guard_edits:  # first, so that the write-once export never keeps a forbidden edit
            from openinterpretability.builder.github_wiki_guard import guard_wiki

            undone = guard_wiki(github_wiki)
            click.echo("".join(f"GitHub Wiki: undid an edit to {p}\n" for p in undone), nl=False)
            click.echo(f"GitHub Wiki: {len(undone)} edits undone")
        result = export_github_wiki(wiki_dir, github_wiki, repo_url or project_links()["repo_url"])
        click.echo(
            f"GitHub Wiki: {len(result.created)} new pages, "
            f"{len(result.regenerated)} regenerated in {github_wiki}"
        )


def registry_stats(records, set_aside: int = 0) -> str:
    """Return the state of the registry.

    That is the experiments, units and models, the VERIFIED and self-reviewed shares, and
    the protocol versions that computed the verdicts. ``set_aside`` is how many records the
    errata left out of ``records``.
    """
    from collections import Counter

    def share(n: int, of: int) -> str:
        return f"{n}/{of} ({100 * n / of:.0f}%)" if of else "0/0"

    def summary(rs) -> str:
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


def _newest(item) -> tuple:
    version = item[0]
    return (1,) if version == "< 0.2" else (0, *(-int(p) for p in version.split(".")))


@cli.command()
@wiki_dir_option()
def stats(wiki_dir):
    """Print the state of the registry.

    It prints experiments, units, models, VERIFIED share, self-reviewed share and the
    protocol versions in use. It counts the records as the site does, with the errata's
    edits applied and the records that they set aside left out.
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
    """
    from openinterpretability.show import show as summarise

    try:
        click.echo(summarise(path, full))
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="PATH") from exc


def _refuse_while_paused() -> None:
    """Exit 75 with the reason if `open-interpretability pause` is in force."""
    from openinterpretability.core import pause

    if paused := pause.read():
        click.echo(paused.describe(), err=True)
        raise SystemExit(pause.EXIT_PAUSED)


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
    until_verified,
    max_turns,
    continue_slug,
):
    """Pick the next experiment (randomised; balances exploration and follow-ups).

    While `open-interpretability pause` is in force it draws nothing and exits 75.
    """
    from openinterpretability import until_verified as uv
    from openinterpretability.planner import plan_next
    from openinterpretability.planner_claims import take_lock, unit_claims

    _refuse_while_paused()
    max_turns = max_turns or uv.MAX_TURNS
    source = click.get_current_context().get_parameter_source("corpus")
    weekly_corpus = not fresh_corpus and source == ParameterSource.DEFAULT
    if continue_slug:
        others = _others(judge, reviewer_provider)
        _print_next_turn(continue_slug, wiki_dir, corpus, proposer, reviewer, weekly_corpus, others)
        return
    if fresh_corpus and source != ParameterSource.DEFAULT:
        raise click.UsageError("--fresh-corpus and --corpus both set the scan's corpus.")
    lock = take_lock if claims and steps else None  # only a draw that will claim (#8703)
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
        others = _others(judge, reviewer_provider)
        _print_steps(plan, wiki_dir, corpus, proposer, reviewer, fresh_corpus, turns,
                     weekly_corpus=weekly_corpus, others=others)  # fmt: skip


def _describe(plan, top: int) -> None:
    """Print the draw: its kind, unit, reason, commands and skills, then the candidates."""
    c = plan.choice
    click.echo(f"Next experiment: {c.kind}" + (f" on {c.slug}" if c.slug else f" ({c.model})"))
    click.echo(f"Why: {c.rationale}")
    for command in c.commands:
        click.echo(f"  $ {command}")
    if any(
        cmd.startswith("open-interpretability audit") and "--neuron" in cmd for cmd in c.commands
    ):
        _scan_cache_note(c)
    if c.skills:
        click.echo(f"Skills: {', '.join(c.skills)}")
    click.echo(
        f"(seed {plan.seed}; {len(plan.candidates)} follow-up candidates; "
        f"{'explored' if plan.explored else 'exploited'})"
    )
    _list_candidates(plan, top)


def _others(judge: str, reviewer_provider: str | None) -> dict:
    """The judge and the reviewing provider for a draw's steps, and say which judge (#8425).

    Args:
        judge: ``--judge``: ``auto``, ``none`` or a model.
        reviewer_provider: ``--reviewer-provider``, or None.

    Returns:
        Keyword arguments for :func:`openinterpretability.draw_steps.steps`.
    """
    from openinterpretability.agents.jev import resolve_judge

    if reviewer_provider:
        from openinterpretability import providers

        try:
            providers.load(reviewer_provider)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--reviewer-provider") from exc
    chosen = resolve_judge(judge)
    click.echo("Judge: " + (chosen or "the subagent judges"))
    return {"judge": chosen, "reviewer_provider": reviewer_provider}


def _print_steps(
    plan, wiki_dir, corpus, proposer, reviewer, fresh_corpus, turns=None, *, weekly_corpus,
    others: dict | None = None,
) -> None:  # fmt: skip
    """Record the draw in the ledger, then print its steps, whose claim commits the entry.

    ``turns`` is an until-verified draw's turns, at most, or None for one turn.
    """
    from openinterpretability import until_verified as uv
    from openinterpretability.draw_steps import draw_slug, render
    from openinterpretability.draw_steps import steps as draw_steps

    ledger = record_draw_entry(plan, wiki_dir, turns)
    click.echo(f"\nDraw recorded in the ledger: {ledger}")
    click.echo("\nSteps:")
    click.echo(
        render(
            draw_steps(
                plan,
                corpus,
                proposer,
                reviewer,
                fresh_corpus,
                ledger,
                weekly_corpus=weekly_corpus,
                **(others or {}),
            )  # fmt: skip
        )
    )
    if turns:
        click.echo("\n" + uv.rule(draw_slug(plan.choice), turns))


def _print_next_turn(
    slug: str, wiki_dir, corpus, proposer, reviewer, weekly_corpus: bool = False,
    others: dict | None = None,
) -> None:  # fmt: skip
    """The steps of an until-verified draw's next turn on ``slug``, after its claim (#4485)."""
    from openinterpretability import until_verified as uv
    from openinterpretability.draw_steps import render
    from openinterpretability.draw_steps import steps as draw_steps

    plan = uv.next_turn(slug, Path(wiki_dir))
    if plan is None:
        from openinterpretability.planner_states import load_states

        state = load_states(Path(wiki_dir)).get(slug)
        why = f" ({state.exhausted})" if state is not None and state.exhausted else ""
        raise click.ClickException(f"{slug} has no superseding follow-up{why}: the draw ends here.")
    c = plan.choice
    click.echo(f"Next turn: {c.kind} on {slug}. Why: {c.rationale}\nSteps (no claim: same PR):")
    next_steps = draw_steps(plan, corpus, proposer, reviewer, weekly_corpus=weekly_corpus,
                            **(others or {}))  # fmt: skip
    click.echo(render(next_steps[1:]))


@cli.command(name="ledger")
@wiki_dir_option()
@click.option("--json", "as_json", is_flag=True, help="Print the summary as JSON.")
def ledger_report(wiki_dir, as_json):
    """Report every recorded draw's outcome, and VERIFIED rates against all draws.

    The ledger (wiki/ledger/) holds every draw that `open-interpretability next --steps` made,
    before its run. A draw with no record and no stop was dropped, or is still running.
    """
    import json

    from openinterpretability.core.ledger import load_ledger, resolve, summary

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


def _ledger_rows(wiki_dir: Path):
    """(slug, random seed, time, status) of every record, and of every draw or stop."""
    from openinterpretability.core.draws import load_draws, load_stops
    from openinterpretability.core.schemas import AuditRecord

    records = []
    for path in sorted(experiments_dir(wiki_dir).rglob("*.json")):
        r = AuditRecord.model_validate_json(path.read_text())
        if r.verdict is None:
            continue
        p = r.submission.provenance
        seed = p.seed if p and p.selection == "random" else None
        records.append((r.submission.identifier.slug, seed, r.verdict.timestamp, r.verdict.status))
    stopped = [
        (d.identifier.slug, d.provenance.seed, d.timestamp, None)
        for d in [*load_draws(wiki_dir), *load_stops(wiki_dir)]
    ]
    return records, stopped


def record_draw_entry(plan, wiki_dir, turns: int | None = None) -> str:
    """Write the draw's ledger entry before any run (issue #3205), and return its path."""
    from datetime import UTC, datetime

    from openinterpretability.core.ledger import DrawEntry, write_entry
    from openinterpretability.draw_steps import draw_slug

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


def _scan_cache_note(c) -> None:
    from openinterpretability.harness.layer_cache import LayerCache

    cache = LayerCache.default()
    if cache is not None and c.layer in cache.cached_layers(c.model):
        click.echo(
            f"Scan cache: layer {c.layer} is cached, so the audit replays its scan "
            "(when the corpus options match) instead of running the model."
        )


def _list_candidates(plan, top: int) -> None:
    """The ``top`` heaviest follow-ups by share of the weight, and the explore draws."""
    total = sum(x.weight for x in plan.candidates)
    for x in plan.candidates[:top]:
        share = x.weight / total if total else 0.0
        click.echo(f"  {share:6.1%}  {x.kind:18s} {x.slug}  — {x.rationale}")
    if top and len(plan.explore_models) > 1:
        click.echo("Explore draws by model (neurons covered):")
        for model, p in sorted(plan.explore_models.items(), key=lambda kv: -kv[1]):
            focus = "  ← smallest model below the verified target" if model == plan.focus else ""
            click.echo(f"  {p:6.1%}  {model}  {plan.coverage[model]}{focus}")
