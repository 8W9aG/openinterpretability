"""Private helpers for CLI device setup, contributor validation, wiki output, and costs."""

from __future__ import annotations

import click

from openinterpretability.core.contributors import contributor_problem


def _attach_ane(runner) -> None:
    """Run ``runner``'s scans on Apple's Neural Engine, if it can run the model.

    Args:
        runner: Loaded model runner to configure for ANE scans.
    """
    from openinterpretability.harness import devices
    from openinterpretability.harness.ane.backend import AneScan

    backend = AneScan.for_model(runner.model, runner.model_name, runner.model_revision)
    if backend is None:
        click.echo(
            f"Scans run on {runner.device.type}: the ANE needs coremltools (Apple-silicon "
            "Macs), and a model that passed scripts/ane_qualify.py "
            "(openinterpretability/harness/ane/qualified.py).",
            err=True,
        )
        return
    runner.scan_backend = backend
    devices.take_lease("ane")


def _contributor(_ctx, _param, value):
    """Validate a contributor handle for Click and return it, or None when empty.

    Args:
        _ctx: Click context (unused).
        _param: Click parameter (unused).
        value: Contributor handle string or None.
    """
    if value and (problem := contributor_problem(value)):
        raise click.BadParameter(f"{value!r}: {problem}")
    return value or None


def _skip_wiki(wiki_dir) -> bool:
    """Return whether ``wiki_dir`` is empty or ``.`` so wiki writing is skipped.

    Args:
        wiki_dir: Configured registry root directory.
    """
    return not str(wiki_dir) or str(wiki_dir) == "."


def _write_wiki(record, wiki_dir, **kwargs) -> None:
    """Write ``record`` to the wiki archive and auto-sign it unless it is a backfill.

    Args:
        record: Audit record to archive.
        wiki_dir: Registry root directory.
        **kwargs: Extra keyword options forwarded to ``write_experiment_page``.
    """
    if _skip_wiki(wiki_dir):
        return
    from openinterpretability.builder.archive.wiki import archive_path, write_experiment_page
    from openinterpretability.checking.signing import SignatureError, auto_sign

    page = write_experiment_page(record, wiki_dir, **kwargs)
    if page is not None:
        archived = archive_path(wiki_dir, record)
        click.echo(f"Experiment: {archived}\nWiki: {page}")
        if kwargs.get("kind") == "backfill":
            return  # an imported record this run didn't produce: never vouch for it
        try:
            signer = auto_sign(archived)
        except SignatureError as exc:
            click.echo(f"warning: could not sign {archived}: {exc}", err=True)
        else:
            if signer:
                click.echo(f"Signed as {signer}: {archived}.sig (CI skips reproducing it)")


def _write_copy(record, out) -> None:
    """Write a JSON copy of ``record`` to ``out`` if ``out`` is set.

    Args:
        record: Audit record to serialize.
        out: Destination file path, or None to skip writing.
    """
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(record.model_dump_json(indent=2))
        click.echo(f"Wrote {out}")


def _clear_costs(submission):
    """``submission`` without the costs of the experiment that first audited it.

    Args:
        submission: Submission object whose prior cost record should be cleared.
    """
    prov = submission.provenance
    if prov is None or prov.costs is None:
        return submission
    return submission.model_copy(update={"provenance": prov.model_copy(update={"costs": None})})


def _add_costs(submission, *parts):
    """``submission`` with ``parts`` and everything this process measured in its costs.

    Args:
        submission: Submission object to update with provenance costs.
        *parts: Extra cost records to include alongside measured process costs.
    """
    from openinterpretability.cli.auditing.cli_evidence import with_costs
    from openinterpretability.core import costs

    provenance = with_costs(submission.provenance, *parts, costs.measured())
    return submission.model_copy(update={"provenance": provenance})
