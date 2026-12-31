"""Private helpers for :mod:`openinterpretability.cli.archive.cli_registry`."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.core.paths import experiments_dir


def _newest(item) -> tuple:
    """Return a sort key that orders newer protocol versions first.

    Args:
        item: ``(version, count)`` pair from the version counter.
    """
    version = item[0]
    return (1,) if version == "< 0.2" else (0, *(-int(p) for p in version.split(".")))


def _refuse_while_paused() -> None:
    """Exit 75 with the reason if `open-interpretability pause` is in force."""
    from openinterpretability.core import pause

    if paused := pause.read():
        click.echo(paused.describe(), err=True)
        raise SystemExit(pause.EXIT_PAUSED)


def _describe(plan, top: int) -> None:
    """Print the draw: its kind, unit, reason, commands and skills, then the candidates.

    Args:
        plan: Selected draw plan to print.
        top: Number of heaviest follow-up candidates to list.
    """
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


def _print_steps(
    plan, wiki_dir, corpus, proposer, reviewer, fresh_corpus, turns=None, *, weekly_corpus,
    others: dict | None = None,
) -> None:  # fmt: skip
    """Record the draw in the ledger, then print its steps, whose claim commits the entry.

    ``turns`` is an until-verified draw's turns, at most, or None for one turn.

    Args:
        plan: Selected draw plan.
        wiki_dir: Registry wiki directory.
        corpus: Corpus file path or name for scan steps.
        proposer: Proposer model override, or ``None``.
        reviewer: Reviewer model override, or ``None``.
        fresh_corpus: Build a per-draw corpus from the draw's seed.
        turns: Maximum turns for an until-verified draw, or ``None`` for one turn.
        weekly_corpus: Use the model's weekly corpus instead of a fixed path.
        others: Extra step provider options from ``step_providers``.
    """
    from openinterpretability.cli.archive.cli_registry import record_draw_entry
    from openinterpretability.loops.draw_steps import draw_slug, render
    from openinterpretability.loops.draw_steps import steps as draw_steps
    from openinterpretability.planning import until_verified as uv

    ledger = record_draw_entry(plan, wiki_dir, turns)
    click.echo(f"\nDraw recorded in the ledger: {ledger}")
    if others and others.get("proposer_provider"):
        rev = others.get("reviewer_provider")
        rev_opt = f" --ask-reviewer {rev}" if rev else ""
        click.echo(f"No-driver loop: uv run open-interpretability loop --ask "
                   f"{others['proposer_provider']}{rev_opt}")  # fmt: skip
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
    """The steps of the draw's next turn on ``slug`` (#4485); none is a normal end (#9216).

    Args:
        slug: Unit slug of the ongoing until-verified draw.
        wiki_dir: Registry wiki directory.
        corpus: Corpus file path or name for scan steps.
        proposer: Proposer model override, or ``None``.
        reviewer: Reviewer model override, or ``None``.
        weekly_corpus: Use the model's weekly corpus instead of a fixed path.
        others: Extra step provider options from ``step_providers``.
    """
    from openinterpretability.loops.draw_steps import render
    from openinterpretability.loops.draw_steps import steps as draw_steps
    from openinterpretability.planning import until_verified as uv

    slug, state = uv.known_unit(slug, Path(wiki_dir))
    if state is None:
        raise click.ClickException(f"{slug} has no records in {wiki_dir}: check the slug.")
    plan = uv.next_turn(slug, Path(wiki_dir))
    if plan is None:
        click.echo(uv.draw_end(slug, state))
        return
    c = plan.choice
    click.echo(f"Next turn: {c.kind} on {slug}. Why: {c.rationale}\nSteps (no claim: same PR):")
    next_steps = draw_steps(plan, corpus, proposer, reviewer, weekly_corpus=weekly_corpus,
                            **(others or {}))  # fmt: skip
    click.echo(render(next_steps[1:]))


def _ledger_rows(wiki_dir: Path):
    """(slug, random seed, time, status) of every record, and of every draw or stop.

    Args:
        wiki_dir: Registry wiki directory.
    """
    from openinterpretability.core.analysis.draws import load_draws, load_stops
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


def _scan_cache_note(c) -> None:
    """Print a note when the layer of ``c`` already has a cached scan.

    Args:
        c: Draw choice whose model and layer to check in the cache.
    """
    from openinterpretability.harness.layer_cache import LayerCache

    cache = LayerCache.default()
    if cache is not None and c.layer in cache.cached_layers(c.model):
        click.echo(
            f"Scan cache: layer {c.layer} is cached, so the audit replays its scan "
            "(when the corpus options match) instead of running the model."
        )


def _list_candidates(plan, top: int) -> None:
    """The ``top`` heaviest follow-ups by share of the weight, and the explore draws.

    Args:
        plan: Selected draw plan holding candidates and explore shares.
        top: Number of heaviest follow-up candidates to list.
    """
    total = sum(x.weight for x in plan.candidates)
    for x in plan.candidates[:top]:
        share = x.weight / total if total else 0.0
        click.echo(f"  {share:6.1%}  {x.kind:18s} {x.slug}  — {x.rationale}")
    if top and len(plan.explore_models) > 1:
        click.echo("Explore draws by model (neurons covered):")
        for model, p in sorted(plan.explore_models.items(), key=lambda kv: -kv[1]):
            focus = "  ← smallest model below the verified target" if model == plan.focus else ""
            click.echo(f"  {p:6.1%}  {model}  {plan.coverage[model]}{focus}")
