"""``open-interpretability interference``: what a model change does to its explanations (#5230).

The changed model is the base with a patch applied (``--patch``, #5229). It can also be
another model of the same architecture (``--changed``), such as an instruct model. The
report re-tests every VERIFIED pole of the base and reads every neuron's activation and
output. It also measures behaviour. Each measure runs against two noise floors
(``openinterpretability/interference``).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options
from openinterpretability.cli.runs.cli_patch import patch_options, patch_target


def _sides(base, changed: str | None, target, device: str, dtype: str, noise: Path):
    """The sides of the report, and the neurons that a patch edits directly.

    ``noise`` holds the random patch's stored tensors. The caller removes it (#7550).

    Args:
        base: Loaded runner for the base model.
        changed: Second model name to compare against, or ``None`` when using ``target``.
        target: Patch target to replay onto ``base``, or ``None`` when using ``changed``.
        device: Compute device for loading ``changed``.
        dtype: Floating-point dtype for loading ``changed``.
        noise: Directory that stores the random patch's tensors.
    """
    from openinterpretability.interference.floors import Patched, Perturbed, Plain, random_patch
    from openinterpretability.interference.report import edited
    from openinterpretability.patches.history import replay

    sides = {"base": Plain(base, "base"), "floor:self": Plain(base, "base again")}
    if target is not None:
        ops = replay(target.patch.id, target.lookup)
        random_ops, root = random_patch(ops, noise)
        sides["changed"] = Patched(base, ops, f"patch {target.patch.id[:12]}")
        sides["floor:random"] = Patched(base, random_ops, "random patch", root)
        return sides, edited(ops)
    _refuse_streamed("--model", base)  # before the second model loads
    other = _load_runner(changed, device, dtype)
    _refuse_streamed("--changed", other)
    sides["changed"] = Plain(other, changed)
    sides["floor:random"] = Perturbed(base, other, "random change")
    return sides, set()


def _refuse_streamed(option: str, runner) -> None:
    """Stop with a usage error when ``runner`` streams its weights from disk.

    The random-change floor is :class:`~openinterpretability.interference.floors.Perturbed`.
    It adds noise to each weight of the base in memory, and keeps a copy of each weight. A
    streamed model keeps its layers on disk and reads them again on each pass. So the noise
    would be lost, and the copies would need the memory that streaming saves (#13294).

    Args:
        option: The command-line option that named the model, for the message.
        runner: The loaded runner to check.
    """
    from openinterpretability.harness.memory import is_streamed

    if is_streamed(runner.model):
        raise click.UsageError(
            f"the {option} model streams from disk, and --changed can't use a streamed model: "
            "its random-change floor perturbs every weight in memory. Give it more memory, "
            "use --memory normal, or compare with --patch (#13294)."
        )


@cli.command(name="interference")
@click.option("--model", "model_name", required=True, help="The base model.")
@click.option("--changed", default=None, help="Another model of the same architecture.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True,
              help="The JSONL rows: summary, VERIFIED poles, answers, footprint.")  # fmt: skip
@click.option("--corpus", default="corpus.jsonl", show_default=True,
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--tokens", default=20_000, show_default=True, help="Corpus tokens in the sample.")
@click.option(
    "--route-sample",
    "route_sample",
    type=click.IntRange(min=1),
    default=None,
    help="Measure a seeded sample of this many explanation routes. Default: all.",
)
@patch_options
@wiki_dir_option()
@with_model_options
def interference_command(model_name, changed, out, corpus, tokens, route_sample, patch_ref,
                         evidence_out, wiki_dir, device, dtype):  # fmt: skip
    """Report how a patch or another model changes what the registry explains of MODEL.

    Give exactly one of ``--changed`` and ``--patch``. With ``--patch`` and
    ``--evidence-out``, the summary is also written for ``patch seal --evidence keep=...``.

    \f
    Args:
        model_name: Base model name or identifier.
        changed: Second model name to compare with ``model_name``, or ``None``.
        out: Output JSONL file path for report rows.
        corpus: Corpus JSONL path for sampling activation windows.
        tokens: Number of corpus tokens to sample.
        route_sample: The number of explanation routes to measure, or None for all of
            them (:func:`~openinterpretability.interference.routes.sample`).
        patch_ref: Patch reference to apply to the base model, or ``None``.
        evidence_out: Optional JSON file path for the summary row.
        wiki_dir: Registry directory path.
        device: Compute device for loading models.
        dtype: Floating-point dtype for loading models.

    Raises:
        click.UsageError: Both of ``changed`` and ``patch_ref`` are given, or neither is.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--model", "toy", "--out", "rows.jsonl"]
        >>> CliRunner().invoke(interference_command, args).output.splitlines()[-1]
        'Error: give exactly one of --changed and --patch'
    """
    from openinterpretability.interference import behaviour, keep, report, routes
    from openinterpretability.interference.run import Inputs, compact, run
    from openinterpretability.scans.evidence import read_corpus

    if (changed is None) == (patch_ref is None):
        raise click.UsageError("give exactly one of --changed and --patch")
    target = patch_target(patch_ref, evidence_out, wiki_dir, model_name) if patch_ref else None
    base = _load_runner(model_name, device, dtype)
    with tempfile.TemporaryDirectory(prefix="interference-floor-") as noise:
        sides, direct = _sides(base, changed, target, device, dtype, Path(noise))
        wiki = Path(wiki_dir)
        given = Inputs(
            records=keep.verified_records(wiki, model_name),
            batches=keep.sample_windows(base.tokenizer, tokens, corpus),
            prompts=behaviour.explained_prompts(wiki, model_name), n_layers=base.n_layers,
            known=report.studied(wiki, model_name), direct=direct,
            answers=routes.answer_records(wiki, model_name),
            explanations=routes.sample(routes.explanation_records(wiki, model_name),
                                       route_sample),
            texts=read_corpus(corpus)[0], means_tokens=tokens, key=model_name,
        )  # fmt: skip
        rows = compact(run(sides, given))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if evidence_out is not None:
        Path(evidence_out).write_text(json.dumps(rows[0], indent=1) + "\n", encoding="utf-8")
    click.echo(json.dumps(rows[0]))
