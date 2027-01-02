"""What other research on a unit the proposer and the reviewer see in their prompts."""

from __future__ import annotations

import click


def sisters_text(identifier, wiki_dir, role: str, exclude=()) -> str:
    """Return the agent's section on the unit's studied sister neurons.

    Returns "" if there are none. ``exclude`` leaves out the pole that a sister study tests.

    Args:
        identifier: Unit identifier whose sister neurons to fetch.
        wiki_dir: Registry wiki directory.
        role: Agent role label for the formatted section.
        exclude: Sister pole slugs to omit from the output.

    Returns:
        The section, or ``""``.

    Examples:
        With the wiki skipped, there is no registry to read:

        >>> sisters_text(None, "", "reviewer")
        ''
    """
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.crossmodel.sisters import sister_context

    if _skip_wiki(wiki_dir):
        return ""
    text = sister_context(identifier, wiki_dir, role, exclude=exclude)
    if text:
        sisters = sum(line.startswith("- ") for line in text.splitlines())
        click.echo(f"Showing the {role} {sisters} studied sister neurons", err=True)
    return text


def partners_text(evidence, wiki_dir) -> str:
    """The proposer's section on the unit's co-activating partners (#3240), or "".

    Args:
        evidence: Scan evidence containing the unit and correlated neurons.
        wiki_dir: Registry wiki directory.

    Returns:
        The section, or ``""``.
    """
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.scans.partner_context import partner_context

    wiki = None if _skip_wiki(wiki_dir) else wiki_dir
    return partner_context(evidence.identifier, evidence.correlated_neurons, wiki)


def aligned_latents_text(submission, wiki_dir) -> str:
    """The reviewer's section on aligned dictionary latents, or "" if there are none.

    Args:
        submission: Submission whose aligned dictionary latents to load.
        wiki_dir: Registry wiki directory.

    Returns:
        The section, or ``""``.

    Examples:
        A unit with no aligned latents gets a warning, and no section:

        >>> from types import SimpleNamespace
        >>> getfixture("monkeypatch").chdir(getfixture("tmp_path"))
        >>> unit = SimpleNamespace(slug="m/L0/N1-positive")
        >>> aligned_latents_text(SimpleNamespace(identifier=unit), "")
        ''
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.crossmodel.crossref import describe, format_for_reviewer, load_rows
    from openinterpretability.crossmodel.crossref import registry_explanations as explanations

    rows = load_rows().get(submission.identifier.slug)
    if not rows:
        click.echo(f"warning: no aligned latents for {submission.identifier.slug}", err=True)
        return ""
    registry = {} if _skip_wiki(wiki_dir) else explanations(load_archive(wiki_dir))
    return format_for_reviewer(describe(rows, registry))
