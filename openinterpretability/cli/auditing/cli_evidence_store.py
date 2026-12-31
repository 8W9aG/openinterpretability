"""``open-interpretability evidence``: move slim records' blobs to the dataset (issue #3254).

``push`` runs where the experiment ran. It pushes the blobs of the records that the branch
adds to ``evidence/<branch>``. A pull request's CI runs ``load``, then ``verify``. After the
merge, the deploy on ``main`` runs ``publish`` with ``HF_EVIDENCE_TOKEN``.
:mod:`openinterpretability.scans.evidence_branch` explains why the blobs ride on their own branch.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import click

from openinterpretability.cli import cli, wiki_dir_option

base_ref_option = click.option(
    "--base-ref", default="origin/main", show_default=True, help="The branch the PR merges into."
)
ref_option = click.option(
    "--ref", required=True, help="The evidence branch, for example FETCH_HEAD after a fetch."
)


def _added(wiki_dir: Path, base_ref: str) -> list[Path]:
    """The experiment records added since ``base_ref``: only they have evidence blobs.

    Args:
        wiki_dir: Registry root directory containing experiment records.
        base_ref: Git base ref to diff against for added records.
    """
    from openinterpretability.checking.checks import changed_records
    from openinterpretability.reproduction.reproduce_explanation import is_explanation
    from openinterpretability.reproduction.reproduce_fix import is_fix

    # Explanation and fix records are reproducible too (#13621), but they have no blobs.
    changed = changed_records(wiki_dir, base_ref)
    return [p for p in changed if not is_explanation(p) and not is_fix(p)]


def _added_patches(wiki_dir: Path, base_ref: str) -> list[Path]:
    """The patch records added or changed since ``base_ref``: their tensors ride too (#13495).

    Args:
        wiki_dir: Registry root directory.
        base_ref: Git base ref to diff against.

    Returns:
        The paths of the patch records.
    """
    from openinterpretability.patches.store import patches_dir

    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=AMT", f"{base_ref}...HEAD",
         "--", str(patches_dir(wiki_dir))],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return [Path(name) for name in diff.splitlines() if name.endswith(".json")]


@cli.group()
def evidence() -> None:
    """Carry slim records' evidence blobs to the public dataset (docs/analyses/repo-size.md).

    \f
    Examples:
        >>> from click.testing import CliRunner
        >>> "verify" in CliRunner().invoke(evidence, ["--help"]).output
        True
    """


@evidence.command()
@wiki_dir_option()
@base_ref_option
@click.option("--remote", default="origin", show_default=True)
def push(wiki_dir: Path, base_ref: str, remote: str) -> None:
    """Push the blobs of the records and patches this branch adds to evidence/<branch>.

    \f
    Args:
        wiki_dir: Registry root directory containing experiment records.
        base_ref: Git base ref used to find records added on this branch.
        remote: Git remote name to push the evidence branch to.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.cli.auditing import cli_evidence_store
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(cli_evidence_store, "_added", lambda wiki, base: [])
        >>> patch.setattr(cli_evidence_store, "_added_patches", lambda wiki, base: [])
        >>> CliRunner().invoke(push, []).output
        'No slim record or patch on this branch: nothing to push.\\n'
    """
    from openinterpretability.patches.tensors import patch_refs
    from openinterpretability.scans.evidence_branch import push as push_blobs
    from openinterpretability.scans.evidence_branch import record_refs

    shas = record_refs(_added(wiki_dir, base_ref))
    tensors = patch_refs(_added_patches(wiki_dir, base_ref))
    if not shas and not tensors:
        click.echo("No slim record or patch on this branch: nothing to push.")
        return
    branch = subprocess.run(
        ["git", "branch", "--show-current"], capture_output=True, text=True, check=True
    ).stdout.strip()
    target = push_blobs(branch, shas, remote, tensors)
    click.echo(
        f"Pushed {len(shas)} evidence blobs and {len(tensors)} tensors to {remote}/{target}."
    )


@evidence.command()
@ref_option
def load(ref: str) -> None:
    """Copy an evidence branch's blobs into the local store, checking each hash.

    \f
    Args:
        ref: Git ref of the evidence branch to load blobs from.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.scans import evidence_branch
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(evidence_branch, "load_branch", lambda ref: ["a" * 64])
        >>> CliRunner().invoke(load, ["--ref", "FETCH_HEAD"]).output
        'Loaded 1 evidence blobs from FETCH_HEAD.\\n'
    """
    from openinterpretability.scans.evidence_branch import load_branch

    click.echo(f"Loaded {len(load_branch(ref))} evidence blobs from {ref}.")


@evidence.command(name="load-all")
@click.option("--remote", default="origin", show_default=True)
def load_all(remote: str) -> None:
    """Copy the blobs of every evidence branch of ``--remote`` into the local store.

    CI runs it before ``check``. A record that has just merged refers to blobs that the
    deploy may not have published yet, and its evidence branch still holds them.

    \f
    Args:
        remote: Git remote name whose evidence branches to fetch and load.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.scans import evidence_branch
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(evidence_branch, "fetch_branches", lambda remote: None)
        >>> patch.setattr(evidence_branch, "_git", lambda *args: b"refs/a refs/b")
        >>> patch.setattr(evidence_branch, "load_branch", lambda ref: ["a" * 64])
        >>> CliRunner().invoke(load_all, []).output
        'Loaded 2 evidence blobs from 2 evidence branches.\\n'
    """
    from openinterpretability.scans.evidence_branch import (
        LOCAL_REFS,
        _git,
        fetch_branches,
        load_branch,
    )

    fetch_branches(remote)
    refs = _git("for-each-ref", "--format=%(refname)", LOCAL_REFS).decode().split()
    count = sum(len(load_branch(ref)) for ref in refs)
    click.echo(f"Loaded {count} evidence blobs from {len(refs)} evidence branches.")


@evidence.command()
@wiki_dir_option()
@click.option("--remote", default="origin", show_default=True)
def publish(wiki_dir: Path, remote: str) -> None:
    """Upload the blobs that this checkout's records need and the dataset lacks.

    Run it on ``main`` after a merge (the deploy does), with a write token. It reads the
    blobs from the remote's evidence branches. It fails if a record's blob is on none.

    \f
    Args:
        wiki_dir: Registry root directory containing experiment records.
        remote: Git remote name whose evidence branches hold missing blobs.

    Raises:
        click.ClickException: A blob is on no evidence branch.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.scans import evidence_branch
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(evidence_branch, "fetch_branches", lambda remote: None)
        >>> patch.setattr(evidence_branch, "publish_missing", lambda records, patches: (0, ["a1"]))
        >>> args = ["--wiki-dir", str(getfixture("tmp_path"))]
        >>> CliRunner().invoke(publish, args).output.splitlines()[-1]
        "Error: 1 blobs are on no evidence branch: ['a1']"
    """
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.core.records.evidence import EVIDENCE_REPO
    from openinterpretability.patches.store import patches_dir
    from openinterpretability.scans.evidence_branch import fetch_branches, publish_missing

    fetch_branches(remote)
    records = sorted(experiments_dir(wiki_dir).rglob("*.json"))
    patches = sorted(patches_dir(wiki_dir).rglob("*.json"))
    uploaded, missing = publish_missing(records, patches=patches)
    click.echo(f"Uploaded {uploaded} evidence blobs to {EVIDENCE_REPO}.")
    if missing:
        raise click.ClickException(f"{len(missing)} blobs are on no evidence branch: {missing}")


@evidence.command()
@wiki_dir_option()
@base_ref_option
def verify(wiki_dir: Path, base_ref: str) -> None:
    """Fail unless each record and patch this branch adds has its blobs, with the right hashes.

    \f
    Args:
        wiki_dir: Registry root directory containing experiment records.
        base_ref: Git base ref used to find records added on this branch.

    Raises:
        click.ClickException: A record or a patch lacks a blob, or a hash is wrong.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.cli.auditing import cli_evidence_store
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(cli_evidence_store, "_added", lambda wiki, base: [])
        >>> patch.setattr(cli_evidence_store, "_added_patches", lambda wiki, base: [])
        >>> CliRunner().invoke(verify, []).output
        'Every added record and patch has its blobs.\\n'
    """
    from openinterpretability.scans.evidence_branch import unresolved, unresolved_tensors

    problems = unresolved(_added(wiki_dir, base_ref))
    problems += unresolved_tensors(_added_patches(wiki_dir, base_ref))
    for problem in problems:
        click.echo(problem, err=True)
    if problems:
        raise click.ClickException(
            f"{len(problems)} records lack their evidence. Run `open-interpretability evidence "
            "push` on the branch, then run the checks again."
        )
    click.echo("Every added record and patch has its blobs.")
