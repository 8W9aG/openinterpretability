"""The ``patch`` commands that read and change a patch store's history and branches (#5229).

:mod:`openinterpretability.cli.runs.cli_patch` holds the group, and the commands that seal, check
and export one patch.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import wiki_dir_option
from openinterpretability.cli.runs.cli_patch import model_option, patch_group
from openinterpretability.patches.history import RESOLUTIONS


def _store(wiki_dir: Path, model_name: str):
    """Open the patch store for ``model_name`` at any revision.

    Args:
        wiki_dir: Root wiki directory containing stored patches.
        model_name: Base model name for the patch store.
    """
    from openinterpretability.patches.store import PatchStore

    return PatchStore(wiki_dir, f"{model_name}@any")


@patch_group.command(name="show")
@click.argument("ref")
@model_option
@wiki_dir_option()
def show_command(ref: str, model_name: str, wiki_dir: Path) -> None:
    """Print the patch REF (an id or a unique prefix) as JSON.

    \f
    Args:
        ref: Patch id or unique prefix to display.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> shown = CliRunner().invoke(show_command, [patch.id[:8], *where]).output
        >>> json.loads(shown)["message"]
        {'text': 'scale a head'}
    """
    click.echo(_store(wiki_dir, model_name).get(ref).model_dump_json(indent=2))


@patch_group.command(name="log")
@click.argument("ref")
@model_option
@wiki_dir_option()
def log_command(ref: str, model_name: str, wiki_dir: Path) -> None:
    """List REF and its ancestors, newest first.

    \f
    Args:
        ref: Starting patch id or unique prefix.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> CliRunner().invoke(log_command, [patch.id, *where]).output.strip()
        '... -          0 ops  scale a head'
    """
    from openinterpretability.patches.history import log

    store = _store(wiki_dir, model_name)
    for patch in log(store.get(ref).id, store.get):
        what = patch.message.get("failure") or patch.message.get("text") or ""
        click.echo(f"{patch.id[:12]}  {patch.verdict or '-':9}  {len(patch.ops)} ops  {what}")


@patch_group.command(name="diff")
@click.argument("a")
@click.argument("b")
@model_option
@wiki_dir_option()
def diff_command(a: str, b: str, model_name: str, wiki_dir: Path) -> None:
    """The ops that only A applies, only B applies, and both with other parameters.

    \f
    Args:
        a: First patch id or unique prefix to compare.
        b: Second patch id or unique prefix to compare.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> found = CliRunner().invoke(diff_command, [patch.id, patch.id, *where]).output
        >>> json.loads(found)
        {'only_a': [], 'only_b': [], 'changed': []}
    """
    from openinterpretability.patches.history import diff

    store = _store(wiki_dir, model_name)
    click.echo(json.dumps(diff(store.get(a).id, store.get(b).id, store.get), indent=1))


@patch_group.command(name="branches")
@model_option
@wiki_dir_option()
def branches_command(model_name: str, wiki_dir: Path) -> None:
    """List the base model's branches and the patches they point at.

    \f
    Args:
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> store.move("dev", patch.id, create=True)
        >>> CliRunner().invoke(branches_command, where).output.split("\\t")[0]
        'dev'
    """
    for name, head in _store(wiki_dir, model_name).branches().items():
        click.echo(f"{name}\t{head[:12]}")


@patch_group.command(name="branch")
@click.argument("name")
@click.argument("ref")
@click.option("--create", is_flag=True, help="Create the branch; without it, move it.")
@model_option
@wiki_dir_option()
def branch_command(name: str, ref: str, create: bool, model_name: str, wiki_dir: Path) -> None:
    """Point branch NAME at REF.

    ``main`` only moves to a patch whose verdict is ``fixed``.

    \f
    Args:
        name: Branch name to create or move.
        ref: Target patch id or unique prefix.
        create: Create a new branch instead of moving an existing one.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Raises:
        click.ClickException: The store refuses the move.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> args = ["main", patch.id, "--create", *where]
        >>> CliRunner().invoke(branch_command, args).output.strip()
        'Error: main only moves to a fixed patch; ... is None'
    """
    from openinterpretability.patches.schema import PatchError

    store = _store(wiki_dir, model_name)
    try:
        store.move(name, store.get(ref).id, create=create)
    except PatchError as error:
        raise click.ClickException(str(error)) from error


@patch_group.command(name="delete-branch")
@click.argument("name")
@model_option
@wiki_dir_option()
def delete_branch_command(name: str, model_name: str, wiki_dir: Path) -> None:
    """Delete branch NAME while keeping its patches.

    \f
    Args:
        name: Branch name to delete.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> store.move("dev", patch.id, create=True)
        >>> _ = CliRunner().invoke(delete_branch_command, ["dev", *where])
        >>> store.branches()
        {}
    """
    _store(wiki_dir, model_name).delete(name)


def _write(patch, wiki_dir: Path) -> None:
    """Write ``patch`` to its store and print its id and path.

    Args:
        patch: Sealed patch object to save.
        wiki_dir: Root wiki directory for the patch store.
    """
    from openinterpretability.patches.store import PatchStore

    path = PatchStore(wiki_dir, patch.base).write(patch)
    click.echo(f"{patch.id} → {path}")


@patch_group.command(name="revert")
@click.argument("ref")
@click.argument("ops", nargs=-1, required=True)
@click.option("--message", required=True, help="Why the ops are reverted.")
@model_option
@wiki_dir_option()
def revert_command(ref, ops, message, model_name, wiki_dir) -> None:
    """Create a patch on REF that drops OPS.

    Each op uses ``<patch-id>:<op-id>``. The new patch needs its own evidence.

    \f
    Args:
        ref: Parent patch id or unique prefix to revert from.
        ops: Operations to drop, each as ``<patch-id>:<op-id>``.
        message: Reason for reverting the operations.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Raises:
        click.ClickException: ``ops`` can't be reverted.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> args = [patch.id, f"{patch.id}:a", "--message", "undo", *where]
        >>> CliRunner().invoke(revert_command, args).output.strip()
        "Error: nothing to revert at [...]"
    """
    from openinterpretability.patches.history import revert
    from openinterpretability.patches.schema import PatchError

    store = _store(wiki_dir, model_name)
    try:
        _write(revert(store.get(ref).id, ops, {"text": message}, store.get), wiki_dir)
    except PatchError as error:
        raise click.ClickException(str(error)) from error


@patch_group.command(name="merge")
@click.argument("refs", nargs=-1, required=True)
@click.option("--resolution", type=click.Choice(list(RESOLUTIONS)), default=None,
              help="How parameter conflicts are resolved.")  # fmt: skip
@click.option(
    "--order",
    "order",
    multiple=True,
    help="Ops (<patch-id>:<op-id>) in the order they apply at a shared hook point.",
)
@click.option("--weight", "weights", type=float, multiple=True,
              help="With weighted: the factor of each parent, in the order of REFS.")  # fmt: skip
@click.option("--keep", type=click.FloatRange(0, 1, min_open=True), default=1.0,
              show_default=True,
              help="With ties: the share of each parent's changed entries to keep.")  # fmt: skip
@click.option("--scale", type=float, default=1.0, show_default=True,
              help="With ties: the factor of the merged change.")  # fmt: skip
@click.option("--gate-corpus", default=None, type=click.Path(exists=True, path_type=Path),
              help="Corpus JSONL whose texts show which gates open together.")  # fmt: skip
@click.option("--gate-texts", default=64, show_default=True,
              help="Texts of --gate-corpus to run.")  # fmt: skip
@click.option("--message", required=True)
@model_option
@wiki_dir_option()
def merge_command(refs, resolution, order, weights, keep, scale, gate_corpus, gate_texts,
                  message, model_name, wiki_dir) -> None:  # fmt: skip
    """Merge REFS into a new patch.

    Conflicts block the merge until ``--resolution`` or ``--order`` resolves them.

    ``additive`` sums the parents' changes. ``mean`` averages them. ``weighted`` gives each one
    its ``--weight``. ``ties`` trims them, elects a sign for each weight, and averages the
    changes that agree. ``ties`` and ``--gate-corpus`` load the base model.

    \f
    Args:
        refs: Patch ids or unique prefixes to merge.
        resolution: Strategy to resolve parameter conflicts, such as ``additive``.
        order: Ordered ``<patch-id>:<op-id>`` entries for shared hook points.
        weights: The factor of each parent, for a ``weighted`` merge.
        keep: The share of each parent's changed entries that a ``ties`` merge keeps.
        scale: The factor of a ``ties`` merge's change.
        gate_corpus: Corpus file for the gate conflict check, or None to skip it.
        gate_texts: How many of its texts to run.
        message: Commit message describing the merge.
        model_name: Base model name for the patch store.
        wiki_dir: Root wiki directory containing stored patches.

    Raises:
        click.ClickException: ``refs`` can't be merged.
        click.UsageError: A setting belongs to another resolution.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> args = [patch.id, "--message", "join", *where]
        >>> CliRunner().invoke(merge_command, args).output.strip()
        'Error: a merge has two or more parents'
    """
    from openinterpretability.patches.history import merge
    from openinterpretability.patches.schema import Op, PatchError

    store = _store(wiki_dir, model_name)
    ops = [Op(op_id="order", type="order", targets=list(order))] if order else []
    text = {"text": message} | ({"resolution": resolution} if resolution else {})
    if weights and resolution != "weighted":
        raise click.UsageError("--weight needs --resolution weighted")
    if (keep, scale) != (1.0, 1.0) and resolution != "ties":
        raise click.UsageError("--keep and --scale need --resolution ties")
    try:
        parents = [store.get(r).id for r in refs]
        model = None
        # The other merges read only the records, and loading a model can take minutes.
        if resolution == "ties" or gate_corpus:
            from openinterpretability.patches.export import base_model

            model = base_model(store.get(parents[0]).base)
        if resolution == "weighted":
            text["weights"] = list(weights)
        if resolution == "ties":
            from openinterpretability.patches.ties import ties_ops

            text |= {"keep": keep, "scale": scale}
            ops += ties_ops(model, parents, store.get, keep, scale)
        patch = merge(parents, ops, text, store.get)
        if gate_corpus:
            patch = _gate_checked(model, patch, store.get, gate_corpus, gate_texts)
        _write(patch, wiki_dir)
    except PatchError as error:
        raise click.ClickException(str(error)) from error


def _gate_checked(model, patch, lookup, corpus: Path, texts: int):
    """``patch`` with the gate conflict check in its message, and print what it found.

    Args:
        model: The base model.
        patch: The sealed merge patch.
        lookup: Loads an ancestor of the merge by its id.
        corpus: Corpus JSONL file.
        texts: How many of its texts to run.
    """
    import torch
    from transformers import AutoTokenizer

    from openinterpretability.patches.gate_overlap import OVERLAP, gate_overlaps
    from openinterpretability.scans.evidence import read_corpus

    name, _, revision = patch.base.partition("@")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    encoded = [tokenizer.encode(t)[:128] for t in read_corpus(corpus)[0][:texts]]
    sample = [torch.tensor(ids) for ids in encoded if ids]
    found = gate_overlaps(model, patch, lookup, sample)
    for pair in found:
        a, b = pair["gates"]
        counts = f"{pair['together']} positions of {pair['open'][0]} and {pair['open'][1]}"
        click.echo(f"gates open together: {a[:12]}{a[64:]} and {b[:12]}{b[64:]}, at {counts}")
    check = {"texts": len(sample), "threshold": OVERLAP, "overlaps": found}
    return patch.model_copy(update={"message": {**patch.message, "gate_check": check}}).sealed()


@patch_group.command(name="rebase")
@click.argument("refs", nargs=-1, required=True)
@click.option("--onto", default=None, help="The new parent; by default the base itself.")
@click.option("--base", "new_base", required=True, help="The new base, <model>@<revision>.")
@model_option
@wiki_dir_option()
def rebase_command(refs, onto, new_base, model_name, wiki_dir) -> None:
    """Copy REFS (oldest first) onto a new parent or base.

    Their evidence must be run again.

    \f
    Args:
        refs: Patch ids or unique prefixes to copy.
        onto: Optional new parent patch id or prefix. Defaults to the base.
        new_base: Target base model string as ``<model>@<revision>``.
        model_name: Current base model name for looking up ``refs``.
        wiki_dir: Root wiki directory containing stored patches.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> from openinterpretability.patches.store import PatchStore
        >>> wiki = getfixture("tmp_path")
        >>> patch = Patch(base="m@r", message={"text": "scale a head"}).sealed()
        >>> store = PatchStore(wiki, "m@r")
        >>> _ = store.write(patch, sign=False)
        >>> where = ["--model", "m", "--wiki-dir", str(wiki)]
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")
        >>> args = [patch.id, "--base", "m@new", *where]
        >>> new = CliRunner().invoke(rebase_command, args).output.split()[0]
        >>> store.get(new).base
        'm@new'
    """
    from openinterpretability.patches.history import rebase

    store = _store(wiki_dir, model_name)
    parent = store.get(onto).id if onto else None
    for patch in rebase([store.get(r).id for r in refs], parent, new_base, store.get):
        _write(patch, wiki_dir)
