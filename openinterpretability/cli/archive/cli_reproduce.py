"""Commands that vouch for records: ``reproduce``, ``sign`` and ``signatures``."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.cli.archive.cli_reproduce_helpers import (
    _check_all,
    _chosen_records,
    _rebuild_hint,  # noqa: F401
    _Reproducer,
    _shard,
    _step_summary,
    _summary,
    shard_of,
)
from openinterpretability.cli.cli_memory import memory_option
from openinterpretability.core.paths import experiments_dir


@cli.command()
@click.argument("records", nargs=-1, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--base-ref",
    help="Reproduce every record added or changed since this git ref (e.g. origin/main).",
)
@click.option(
    "--sample",
    type=click.IntRange(min=1),
    help="Reproduce this many records of the registry, chosen in rotation by --date. Implies "
    "--include-signed, and compares only the measurements of older protocols' records.",
)
@click.option(
    "--date",
    "sample_date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="The day that selects the --sample records (default: today, UTC).",
)
@click.option(
    "--time-budget",
    type=click.FloatRange(min=0),
    help="Minutes after which no new record is started. The records not reached are listed "
    "and don't fail the run. Leave room for the slowest record within any outer time limit.",
)
@click.option(
    "--include-signed",
    is_flag=True,
    help="Reproduce signed records too. A signature that doesn't verify still fails. A "
    "signature that landed outside its key's validity window is reproduced anyway.",
)
@wiki_dir_option()
@click.option(
    "--atol",
    default=1e-3,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Absolute tolerance, as a fraction of the neuron's max activation.",
)
@click.option("--rtol", default=1e-2, show_default=True, type=click.FloatRange(min=0))
@memory_option
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="cpu, cuda, mps or auto (CUDA, else MPS, else CPU).",
)
@click.option(
    "--corpus",
    "corpora",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A scan corpus (repeatable): re-draw the corpus sample of each record that "
    "scanned it, matched by SHA-256, and check it holds the top examples. The built-in "
    "corpus is always known. Other records get a warning.",
)
@click.option(
    "--allow-model",
    "allowed_models",
    multiple=True,
    help="Only load these Hugging Face models (repeatable); records naming any other model "
    "fail without a download. Default: any model.",
)
@click.option(
    "--model-slug",
    "model_slugs",
    multiple=True,
    help="Only reproduce records under these model directories (repeatable, for example "
    "Qwen--Qwen2.5-3B).",
)
@click.option(
    "--allowed-signers",
    default=Path(".github/allowed_signers"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Records signed by a key listed here skip reproduction. With --base-ref the file "
    "is read from that ref, so a branch can't add its own key.",
)
@click.option(
    "--shard",
    callback=lambda _ctx, _param, value: _shard(value),
    metavar="I/N",
    help="Reproduce only shard I of N: every N-th of the chosen records, in path order, "
    "from the I-th. CI splits a large pull request across runners this way (#13618).",
)
def reproduce(
    records,
    base_ref,
    sample,
    sample_date,
    time_budget,
    include_signed,
    wiki_dir,
    atol,
    rtol,
    device,
    corpora,
    allowed_models,
    model_slugs,
    allowed_signers,
    shard,
):
    """Re-run experiment, explanation and circuit records against their pinned model.

    Each experiment's scan evidence, counterfactual deltas and review are measured again
    with the model revision and dtype it pins, under its own review policy. Each
    explanation's attribution, coverage and figure data are measured again from its stored
    inputs (#4793). Each circuit's review is run again on its own probes (#4314). Exits 1
    if any number differs beyond tolerance, or any pass/fail, gate, status or conclusion
    differs.

    \f
    Args:
        records: Explicit record paths to reproduce.
        base_ref: Git ref whose added or changed records to reproduce.
        sample: Number of registry records to sample in daily rotation.
        sample_date: Date that selects the rotating ``--sample`` subset.
        time_budget: Minute limit after which no new record starts.
        include_signed: Reproduce signed records as well as unsigned ones.
        wiki_dir: Registry wiki directory.
        atol: Absolute activation tolerance as a fraction of peak activation.
        rtol: Relative activation tolerance.
        device: Compute device name (``cpu``, ``cuda``, ``mps``, or ``auto``).
        corpora: Corpus paths whose scans to check by SHA-256.
        allowed_models: Allowed Hugging Face model IDs, or empty for any model.
        model_slugs: Model-slug directory names to restrict reproduction to, or empty for all.
        allowed_signers: Path to the ``allowed_signers`` file.
        shard: ``(i, n)`` to reproduce only shard ``i`` of ``n``, or ``None`` for all.

    Raises:
        SystemExit: A record did not reproduce. The exit code is 1.

    Examples:
        >>> from click.testing import CliRunner
        >>> CliRunner().invoke(reproduce, []).output.strip()
        'No records to reproduce.'
    """
    import os

    from openinterpretability.checking.checks import changed_records
    from openinterpretability.checking.signing import allowed_signers_text, landing_times
    from openinterpretability.core.errata import load_errata
    from openinterpretability.reproduction.reproduce import Tolerance

    paths = _chosen_records(records, base_ref, sample, sample_date, wiki_dir, model_slugs)
    if shard is not None:
        paths = shard_of(paths, *shard)
        click.echo(f"Shard {shard[0]} of {shard[1]}: {len(paths)} record(s).")
    if not paths:
        click.echo("No records to reproduce.")
        return
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    reproducer = _Reproducer(
        signers=allowed_signers_text(allowed_signers, base_ref),
        landed=landing_times(base_ref or "HEAD"),
        tolerance=Tolerance(atol=atol, rtol=rtol),
        scan_corpora=scan_corpora(corpora),
        corpus_given=bool(corpora),
        allowed_models=allowed_models,
        device=device,
        include_signed=include_signed or sample is not None,
        measurements_only=sample is not None,
        errata=load_errata(wiki_dir),
        new={p.resolve() for p in changed_records(wiki_dir, base_ref)} if base_ref else set(),
        base_ref=base_ref or "HEAD",
    )
    results, unreached, signed = _check_all(reproducer, paths, in_actions, time_budget)
    failed = sum(bool(problems) for _, problems, _ in results)
    summary = _summary(len(results) - failed, len(results), len(signed))
    if unreached:
        summary += f" {len(unreached)} not reached in the {time_budget:g}-minute time budget."
    click.echo(summary)
    if in_actions and os.environ.get("GITHUB_STEP_SUMMARY"):
        _step_summary(os.environ["GITHUB_STEP_SUMMARY"], summary, results, unreached, signed)
    if failed:
        raise SystemExit(1)


def _default_key() -> Path:
    """Return the default SSH private key path for signing records."""
    from openinterpretability.checking.signing import default_key

    return default_key()


@cli.command()
@click.argument(
    "records", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--key",
    default=lambda: str(_default_key()),  # the old key file too (#4089)
    show_default="~/.ssh/openinterpretability_signing",
    envvar="OPENINTERPRETABILITY_SIGNING_KEY",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Private SSH key to sign with (or $OPENINTERPRETABILITY_SIGNING_KEY); its public key must "
    "be in --allowed-signers. Use a key kept for signing, not your login key.",
)
@click.option(
    "--allowed-signers",
    default=Path(".github/allowed_signers"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
)
def sign(records, key, allowed_signers):
    """Vouch for experiment, explanation, fix or patch records with your SSH key.

    Writes <id>.json.sig next to each record; the record itself is not changed. CI skips
    reproducing a signed experiment or explanation record. A fix or patch has no
    reproduction, so its signature is what vouches for its numbers (#13618). The verdict
    still comes from the review protocol: a signature only says you vouch that the
    record is what it claims to be. Commit the .sig files with the records.

    \f
    Args:
        records: Record JSON paths to sign.
        key: Private SSH key path for signing.
        allowed_signers: Path to the ``allowed_signers`` file.

    Raises:
        click.UsageError: A path in ``records`` is not a record that can be signed.
        SystemExit: ``allowed_signers`` doesn't trust the key now. The exit code is 1.

    Examples:
        >>> from click.testing import CliRunner
        >>> notes = getfixture("tmp_path") / "notes.json"
        >>> _ = notes.write_text("{}")
        >>> CliRunner().invoke(sign, [str(notes)]).output.splitlines()[-1]
        'Error: only records under wiki/experiments/, ... can be signed: ...notes.json'
    """
    from openinterpretability.checking.signing import (
        SignatureError,
        SignatureOutsideWindow,
        allowed_signers_text,
        sign_record,
        verify_record,
    )
    from openinterpretability.core.record_kinds import SIGNABLE, signable

    refused = [str(path) for path in records if not signable(path)]
    if refused:
        kinds = ", ".join(SIGNABLE)
        raise click.UsageError(f"only records under {kinds} can be signed: {', '.join(refused)}")
    signers = allowed_signers_text(allowed_signers)
    for path in records:
        sig = sign_record(path, key.expanduser())
        try:
            signer = verify_record(path, signers)
        except SignatureOutsideWindow as exc:
            sig.unlink()
            click.echo(f"Did not sign {path}: {exc}.", err=True)
            raise SystemExit(1) from None
        except SignatureError:
            click.echo(
                f"Wrote {sig}, but {key}.pub is not in {allowed_signers}, so CI will reject "
                "it. Add it with:\n"
                f'  echo "<your-name> namespaces=\\"openinterp-record\\" $(cat {key}.pub)" '
                f">> {allowed_signers}",
                err=True,
            )
            raise SystemExit(1) from None
        click.echo(f"Signed {path} as {signer}: {sig}")


@cli.command()
@click.argument("records", nargs=-1, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--ref",
    default="HEAD",
    show_default=True,
    help="Check each signature at the time it landed on this ref's first-parent history.",
)
@click.option(
    "--allowed-signers",
    default=Path(".github/allowed_signers"),
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
)
@click.option("--paths-only", is_flag=True, help="Print only the paths, one per line.")
@wiki_dir_option()
def signatures(records, ref, allowed_signers, paths_only, wiki_dir):
    """List signed records whose signature CI must not trust (default: every record).

    Each signature is checked at the time it landed on --ref, against the validity
    window of its key in --allowed-signers. After you revoke a key with valid-before
    (SECURITY.md), use it to find the records signed in its exposure window. Then
    reproduce them: open-interpretability reproduce --include-signed \\
    $(open-interpretability signatures --paths-only).

    \f
    Args:
        records: Record paths to check, or empty for all registry records.
        ref: Git ref whose history supplies signature landing timestamps.
        allowed_signers: Path to the ``allowed_signers`` file.
        paths_only: Print only untrusted record paths, one per line.
        wiki_dir: Registry wiki directory.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> getfixture("monkeypatch").chdir(tmp)
        >>> CliRunner().invoke(signatures, ["--wiki-dir", str(tmp)]).output.strip()
        '0 of 0 signed record(s) not trusted.'
    """
    from openinterpretability.checking.signing import (
        SignatureError,
        allowed_signers_text,
        landing_times,
        signature_path,
        verify_record,
    )

    paths = list(records) or sorted(experiments_dir(wiki_dir).rglob("*.json"))
    paths = [p for p in paths if signature_path(p).exists()]
    signers, landed = allowed_signers_text(allowed_signers), landing_times(ref)
    untrusted = 0
    for path in paths:
        at = landed.get(path.resolve())
        try:
            verify_record(path, signers, at)
        except SignatureError as exc:
            untrusted += 1
            when = "not landed" if at is None else f"landed {at:%Y-%m-%d %H:%M}Z"
            click.echo(path if paths_only else f"{path} ({when}): {exc}")
    if not paths_only:
        click.echo(f"{untrusted} of {len(paths)} signed record(s) not trusted.")


def scan_corpora(paths) -> dict[str, list[str]]:
    """Documents by the SHA-256 of their corpus file: the built-in corpus and ``paths``.

    Args:
        paths: Extra corpus file paths to index alongside the built-in corpus.

    Returns:
        Each corpus's documents, keyed by the SHA-256 of its file.

    Examples:
        >>> corpus = getfixture("tmp_path") / "corpus.txt"
        >>> _ = corpus.write_text("one\\ntwo")
        >>> list(scan_corpora([corpus]).values())[1:]  # the built-in corpus is first
        [['one', 'two']]
    """
    from openinterpretability.cli.auditing.cli_evidence import read_corpus

    corpora = {}
    for path in (None, *paths):
        texts, _, sha, _ = read_corpus(path)
        corpora[sha] = texts
    return corpora
