"""``open-interpretability patch``: fix patches, their history and branches (issue #5229).

A patch is a commit-like record of changes to a base model (``openinterpretability/patches``).
These commands write, read and check patches in ``wiki/patches/<model>/``. A fix's own checks
run with ``--patch`` on ``answers review`` and ``explain``, and ``seal`` folds their outputs
into the patch's evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options

model_option = click.option("--model", "model_name", required=True, help="The base model.")


def patch_options(fn):
    """``--patch`` and ``--evidence-out``: run a fix's check on the patched model (#5229).

    Args:
        fn: Click command function to wrap with patch options.

    Returns:
        The command function, with the two options added.

    Examples:
        >>> command = click.command("demo")(patch_options(lambda **options: None))
        >>> [option.name for option in command.params]
        ['patch_ref', 'evidence_out']
    """
    fn = click.option(
        "--evidence-out", type=click.Path(dir_okay=False, path_type=Path), default=None,
        help="--patch: write the result here, for `patch seal --evidence`.",
    )(fn)  # fmt: skip
    return click.option(
        "--patch", "patch_ref", default=None,
        help="Run on the base model with this patch applied (a stored id or a draft file). "
        "The result goes to --evidence-out, never to the registry.",
    )(fn)  # fmt: skip


def patch_target(patch_ref: str | None, evidence_out: Path | None, wiki_dir, model_name):
    """Return the patch that ``--patch`` names, or None.

    ``--patch`` requires ``--evidence-out``.

    Args:
        patch_ref: Patch id, unique prefix, or draft file path from ``--patch``.
        evidence_out: Output file path for check evidence, required with ``patch_ref``.
        wiki_dir: Root wiki directory containing stored patches.
        model_name: Base model name used to resolve the patch store.

    Returns:
        The :class:`~openinterpretability.patches.session.Target`, or ``None`` with no ``--patch``.

    Raises:
        click.UsageError: ``--evidence-out`` is missing, or the patch can't be read.

    Examples:
        >>> patch_target(None, None, "registry", "gpt2") is None
        True
        >>> patch_target("3f2a", None, "registry", "gpt2")
        Traceback (most recent call last):
        click.exceptions.UsageError: --patch writes its result to --evidence-out; give one
    """
    if patch_ref is None:
        return None
    if evidence_out is None:
        raise click.UsageError("--patch writes its result to --evidence-out; give one")
    from openinterpretability.patches.schema import PatchError
    from openinterpretability.patches.session import resolve

    try:
        return resolve(patch_ref, Path(wiki_dir), model_name)
    except PatchError as error:
        raise click.UsageError(str(error)) from error


@cli.group(name="patch")
def patch_group() -> None:
    """Fix patches: write, check, branch, merge, revert and rebase them (#5229).

    \f
    Examples:
        >>> {"seal", "check", "export"} <= set(patch_group.commands)
        True
    """


@patch_group.command(name="seal")
@click.argument("draft", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--evidence", "evidence", multiple=True, metavar="NAME=FILE",
              help="A check's output, kept under NAME in the evidence (repeatable).")  # fmt: skip
@click.option("--verdict", type=click.Choice(["fixed", "not fixed"]), default=None)
@wiki_dir_option()
def seal_command(draft: Path, evidence, verdict, wiki_dir) -> None:
    """Seal DRAFT with its evidence, write it to the store, sign it and print its id.

    \f
    Args:
        draft: Path to the JSON draft patch file.
        evidence: ``NAME=FILE`` pairs folded into the patch evidence.
        verdict: Optional verdict override (``fixed`` or ``not fixed``).
        wiki_dir: Root wiki directory for writing the sealed patch.

    Raises:
        click.UsageError: An ``evidence`` item is not ``NAME=FILE``.
        click.ClickException: The store refuses the patch.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.patches.schema import Patch
        >>> draft = getfixture("tmp_path") / "draft.json"
        >>> _ = draft.write_text(Patch(base="m@r").model_dump_json())
        >>> args = [str(draft), "--evidence", "answers"]
        >>> CliRunner().invoke(seal_command, args).output.splitlines()[-1]
        "Error: --evidence takes NAME=FILE, not 'answers'"
    """
    from openinterpretability.patches.schema import Patch, PatchError
    from openinterpretability.patches.store import PatchStore

    patch = Patch.model_validate_json(draft.read_text(encoding="utf-8"))
    found = dict(patch.evidence)
    for item in evidence:
        name, _, file = item.partition("=")
        if not name or not file:
            raise click.UsageError(f"--evidence takes NAME=FILE, not {item!r}")
        found[name] = json.loads(Path(file).read_text(encoding="utf-8"))
    if verdict:
        found["verdict"] = verdict
    sealed = patch.model_copy(update={"id": "", "evidence": found}).sealed()
    try:
        path = PatchStore(wiki_dir, sealed.base).write(sealed)
    except PatchError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{sealed.id} → {path}")


@patch_group.command(name="units")
@click.argument("refs", nargs=-1)
@model_option
@wiki_dir_option()
def units_command(refs: tuple[str, ...], model_name: str, wiki_dir: Path) -> None:
    """Write which heads and neurons each patch in REFS changes, for the site (#15079).

    With no REFS, do it for each patch of the model that has no summary. Sealing a patch
    does this already. Use this command for a patch that was sealed where its tensors or the
    model's config.json were missing. It downloads both.

    \f
    Args:
        refs: Patch ids or unique prefixes.
        model_name: The base model of the patches.
        wiki_dir: Root wiki directory containing stored patches.

    Raises:
        click.ClickException: A patch is not found, or its units can't be found.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["3f2a", "--model", "m", "--wiki-dir", str(getfixture("tmp_path"))]
        >>> CliRunner().invoke(units_command, args).output.strip()
        "Error: no single patch '3f2a' in ..."
    """
    from openinterpretability.core.analysis.patch_units import units_path
    from openinterpretability.patches.schema import PatchError
    from openinterpretability.patches.store import PatchStore, model_slug
    from openinterpretability.patches.units import write_units

    store = PatchStore(wiki_dir, f"{model_name}@any")
    slug = model_slug(store.base)
    stored = sorted(p.stem for p in store.folder.glob("*.json"))
    # A summary that exists stays as it is: its patch never changes.
    missing = [i for i in stored if not units_path(wiki_dir, slug, i).exists()]
    for ref in refs or missing:
        try:
            patch = store.get(ref)
        except PatchError as error:
            raise click.ClickException(str(error)) from error
        path = write_units(wiki_dir, slug, patch, store.get, download=True)
        if path is None:
            raise click.ClickException(
                f"can't read the config of {model_name} or a tensor of {patch.id[:12]}"
            )
        click.echo(f"{patch.id[:12]} → {path}")


@patch_group.command(name="check")
@click.argument("ref")
@model_option
@click.option("--corpus", default="corpus.jsonl", show_default=True,
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--texts", default=8, show_default=True, help="Corpus texts in the sample.")
@click.option("--strength", default=0.0, show_default=True,
              help="0: every output scale at zero. 1: ops that start as the identity.")  # fmt: skip
@wiki_dir_option()
@with_model_options
def check_command(ref, model_name, corpus, texts, strength, wiki_dir, device, dtype) -> None:
    """The zero-start check: REF at --strength must keep the base model's logits.

    It also fails on a weight edit with the wrong shape or a value that is not finite. It
    prints the rank of each weight edit, and its norm relative to the weights that it edits.

    \f
    Args:
        ref: Patch id, prefix, or draft file path to check.
        model_name: Base model name to load.
        corpus: Path to the corpus JSONL file for test prompts.
        texts: Number of corpus texts to sample.
        strength: Patch strength to test (0 for zero output, 1 for identity).
        wiki_dir: Root wiki directory containing stored patches.
        device: Device string for loading the model.
        dtype: Floating-point dtype name for loading the model.

    Raises:
        click.ClickException: The patch moves the base model's logits, or it can't be applied.
    """
    import torch

    from openinterpretability.patches.apply import ZeroStartError, zero_start_check
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.schema import PatchError
    from openinterpretability.patches.session import resolve
    from openinterpretability.patches.sizes import weight_sizes
    from openinterpretability.scans.evidence import read_corpus

    worst = 0.0
    try:
        target = resolve(ref, wiki_dir, model_name)
        runner = _load_runner(model_name, device, dtype)
        sample = read_corpus(corpus)[0][:texts]
        ops = replay(target.patch.id, target.lookup)
        # The sizes come first: a bad edit then fails even when the corpus sample is empty.
        for op_ref, name, rank, norm in weight_sizes(runner.model, ops):
            op_id = op_ref.split(":")[-1]
            click.echo(f"{op_id} on {name}: rank {rank}, relative Frobenius norm {norm:.3g}")
        for text in sample:
            ids = torch.tensor([runner.tokenizer.encode(text)[:128]], device=runner.device)
            worst = max(worst, zero_start_check(runner.model, ops, ids, strength))
    except (PatchError, ZeroStartError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"zero-start check passed on {len(sample)} texts: largest |Δ logit| {worst:.3g}")


@patch_group.command(name="export")
@click.argument("ref")
@model_option
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="An empty or new directory for the patched model.")  # fmt: skip
@wiki_dir_option()
def export_command(ref: str, model_name: str, out: Path, wiki_dir: Path) -> None:
    """Write the base model with REF baked in, in the Hugging Face format, to --out (#13182).

    ``AutoModelForCausalLM.from_pretrained(OUT)`` then loads the fixed model. Only a patch of
    ungated weight ops exports. For other ops, use
    ``openinterpretability.patches.export.load_patched``, which applies the patch with hooks.

    \f
    Args:
        ref: Patch id, prefix, or draft file path to export.
        model_name: The base model of the patch.
        out: The output directory.
        wiki_dir: Root wiki directory containing stored patches.

    Raises:
        click.ClickException: the patch is not found, ``out`` is not empty, or the patch
            has an op that weights can't hold.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["3f2a", "--model", "m", "--out", str(tmp / "out"), "--wiki-dir", str(tmp)]
        >>> CliRunner().invoke(export_command, args).output.strip()
        "Error: no single patch '3f2a' in ..."
    """
    from openinterpretability.patches.export import export
    from openinterpretability.patches.schema import PatchError
    from openinterpretability.patches.session import resolve

    try:
        target = resolve(ref, wiki_dir, model_name)
        export(target, out)
    except PatchError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{target.patch.id} → {out}")
