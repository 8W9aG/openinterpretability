"""Command-line interface: the `open-interpretability` group, shared options and core commands."""

from __future__ import annotations

from pathlib import Path

import click
from labinacan.cli import site_commands
from labinacan.errors import LabinacanError

from openinterpretability import DISTRIBUTION, runner_cache
from openinterpretability.cli_helpers import (
    _add_costs as _add_costs,
)
from openinterpretability.cli_helpers import (
    _attach_ane as _attach_ane,
)
from openinterpretability.cli_helpers import (
    _clear_costs as _clear_costs,
)
from openinterpretability.cli_helpers import (
    _contributor as _contributor,
)
from openinterpretability.cli_helpers import (
    _skip_wiki as _skip_wiki,
)
from openinterpretability.cli_helpers import (
    _write_copy as _write_copy,
)
from openinterpretability.cli_helpers import (
    _write_wiki as _write_wiki,
)
from openinterpretability.cli_memory import memory_option
from openinterpretability.core.contributors import CONTRIBUTOR_ENV
from openinterpretability.core.exceptions import OpenInterpretabilityError
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.project import site_url as project_site_url


@runner_cache.cached
def _load_runner(
    model_name: str,
    device: str,
    dtype: str,
    revision: str | None = None,
    attn_implementation: str | None = None,
):
    """Load ``model_name`` at ``revision``.

    Pass ``attn_implementation="eager"`` when you need attention patterns. SDPA and flash
    attention don't return them.

    Args:
        model_name: Hugging Face model ID or local model path.
        device: Target device name or ``auto`` for device selection.
        dtype: Weight precision mode such as ``float32`` or ``auto``.
        revision: Optional model branch, tag, or commit hash.
        attn_implementation: Optional attention backend name such as ``eager``.
    """
    import torch

    from openinterpretability.core import costs
    from openinterpretability.core.heavy_lock import hold_for_process

    hold_for_process()  # with OPENINTERPRETABILITY_HEAVY_LOCK=1, wait for any other heavy job first
    device = resolve_device(device)
    from openinterpretability.harness.cpu_speed import apply_cpu_threads

    if device == "cpu" and (threads := apply_cpu_threads()):
        click.echo(f"The CPU is oversubscribed, so torch uses {threads} threads.", err=True)
    torch_dtype = {
        "auto": "auto",
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype]
    click.echo(f"Loading {model_name} on {device}…", err=True)
    from openinterpretability.core.heavy_lock import memory_slot
    from openinterpretability.harness import memory

    budget = lambda: memory.load_budget(model_name, torch_dtype, revision, device)  # noqa: E731
    # With OPENINTERPRETABILITY_HEAVY_LOCK=memory, wait until the model fits in free memory.
    with memory_slot(budget, lambda: memory.available_bytes(device)), costs.stage("model_load"):
        runner = _load(model_name, device, torch_dtype, revision, attn_implementation)
    from openinterpretability.harness import devices

    if devices.scans_on_ane():
        from openinterpretability.harness.memory import is_streamed

        if is_streamed(runner.model) and (why := devices.streamed_scans_skip_ane()):
            click.echo(f"Scans run on the CPU, not the ANE, because {why}.", err=True)
            devices.note_choice(f"{devices.choice()}; scans on the cpu, because {why}")
        else:
            _attach_ane(runner)
    return runner


def resolve_device(device: str) -> str:
    """Resolve ``auto`` to a free CUDA GPU, else Apple's GPU (MPS) if it is free, else the CPU.

    The device planner (``openinterpretability/harness/devices.py``) decides if the GPU is free.
    A process that uses a GPU keeps a lease on it, so other processes see that it is busy.
    float32 activations on MPS match the CPU's to about 1e-4 of a neuron's peak. That is
    inside the tolerance of ``open-interpretability reproduce``.

    Args:
        device: Requested device string, ``ane``, or ``auto``.
    """
    from openinterpretability.harness import devices

    if devices.forced():  # a retry after a GPU failure: scans on the ANE if they can be
        if devices.ane_possible():
            devices.force_ane()
        devices.note_choice(f"{devices.forced()}: a retry after the GPU failed")
        return devices.forced()
    asked = device
    if device == "ane":  # scans on the ANE; the rest where the planner puts it
        devices.force_ane()
        device = "auto"
    if device == "auto":
        plan = devices.planned()
        if note := devices.notice():
            click.echo(note, err=True)
        device = plan.device
        rest = "scans on the ane, the rest on " if asked == "ane" else ""
        devices.note_choice(f"{asked}: {rest}{device}, because {plan.reason}")
    else:
        devices.note_choice(f"--device {device}")
    if device == "mps" and (stuck := devices.mps_stuck()):
        click.echo(f"Using the CPU, because {stuck}.", err=True)
        if devices.ane_possible():
            devices.force_ane()
        devices.note_choice(f"{asked}: cpu, because {stuck}")
        return "cpu"
    devices.take_lease(device)  # a GPU only
    return device


def _load_unit_runner(ident, device: str, dtype: str, revision: str | None = None):
    """Load the model an identifier names, with eager attention for a head.

    Args:
        ident: Unit identifier that names the model and unit kind.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.
        revision: Optional model branch, tag, or commit hash.
    """
    from openinterpretability.harness.units import attn_implementation

    attn = attn_implementation(ident)
    return _load_runner(ident.model_name, device, dtype, revision, attn)


def _load(model_name, device, torch_dtype, revision, attn_implementation):
    """Load and wrap the causal language model and tokenizer in a ``NeuronHookRunner``.

    Args:
        model_name: Hugging Face model ID or local model path.
        device: Resolved target device string.
        torch_dtype: PyTorch dtype object or ``auto``.
        revision: Optional model branch, tag, or commit hash.
        attn_implementation: Optional attention backend name, or None for default.
    """
    from transformers import AutoTokenizer

    from openinterpretability.harness.hooks import NeuronHookRunner
    from openinterpretability.harness.memory import load_causal_lm
    from openinterpretability.harness.prepare import prepare_model

    commit = _resolve_revision(model_name, revision)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=commit)
    extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = load_causal_lm(model_name, device, torch_dtype, commit, **extra)
    prepare_model(model)
    runner = NeuronHookRunner(model, tokenizer)
    runner.model_name = model_name
    runner.model_revision = commit
    return runner


def _resolve_revision(model_name: str, revision: str | None) -> str | None:
    """The commit hash of ``revision`` (default: main), so records pin exact weights.

    ``config._commit_hash`` is not set by every transformers version; the snapshot
    folder Hugging Face caches the files in is always named after the commit.

    Args:
        model_name: Hugging Face model ID or local model path.
        revision: Requested branch, tag, or commit hash, or None for default.
    """
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(model_name, revision=revision, allow_patterns=["config.json"])
        ).name
    except Exception:  # offline with nothing cached, or a local path: load as given
        return revision


dtype_option = click.option(
    "--dtype",
    type=click.Choice(["auto", "float32", "bfloat16", "float16"]),
    default="float32",
    show_default=True,
)
model_options = [
    memory_option,
    click.option(
        "--device",
        default="auto",
        show_default=True,
        help="cpu, cuda, cuda:N, mps, ane or auto: a free CUDA GPU, else MPS if it is free, "
        "else scans on the ANE (Apple's Neural Engine) and the rest on the CPU. See "
        "docs/experiments.md, Devices.",
    ),
    dtype_option,
]


def wiki_dir_option(help: str | None = None, *, exists: bool = False):
    """The ``--wiki-dir`` option that every command shares.

    It is the registry root, by default :data:`~openinterpretability.core.paths.DEFAULT_WIKI_DIR`.

    Args:
        help: Help text shown for the ``--wiki-dir`` CLI option.
        exists: If True, require the directory to exist before running the command.
    """
    return click.option(
        "--wiki-dir",
        default=DEFAULT_WIKI_DIR,
        show_default=True,
        type=click.Path(exists=exists, file_okay=False, path_type=Path),
        help=help,
    )


wiki_option = wiki_dir_option(
    "Registry root: the experiment's record and page go in experiments/<slug>/. "
    "Pass --wiki-dir '' to skip (then --out is required).",
)


explanation_scores_option = click.option(
    "--explanation-scores",
    "scores_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="ExplanationScores JSON from `open-interpretability score` for this explanation, "
    "recorded in the verdict (reported, not gated).",
)


def recorded_model_option(_ctx, _param, value):
    """Click callback for model options: return the name to record.

    The name is after ``$OPENINTERPRETABILITY_MODEL_ALIASES``
    (``openinterpretability.agents.base.recorded_model``).

    Args:
        _ctx: Click context (unused).
        _param: Click parameter (unused).
        value: Raw model option value passed on the command line.
    """
    from openinterpretability.agents.base import recorded_model

    try:
        return recorded_model(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def contributor_option(role: str):
    """``--contributor``: the human behind this step, recorded beside the agent model.

    Args:
        role: Role label shown in the option help text.
    """
    return click.option(
        "--contributor",
        envvar=CONTRIBUTOR_ENV,
        callback=_contributor,
        help=f"Your public handle (e.g. GitHub username, never an email), recorded as the "
        f"{role}'s contributor (or ${CONTRIBUTOR_ENV}). Default: none recorded.",
    )


def quiet_libraries(quiet: bool) -> None:
    """Keep Hugging Face and torch noise out of the output agents read.

    Always drop torch's macOS note about redirects; drop progress bars when stderr
    isn't a terminal or ``quiet``; with ``quiet``, also library warnings. Set before
    ``transformers`` and ``huggingface_hub`` are imported, which read the environment
    then; variables the user set win.

    Args:
        quiet: If True, silence transformers verbosity and Python warnings.
    """
    import logging
    import os
    import sys
    import warnings

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    if quiet or not sys.stderr.isatty():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if quiet:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        warnings.filterwarnings("ignore")


def with_model_options(fn):
    """Add the shared model options (:data:`model_options`) to a command.

    Args:
        fn: Click command function to decorate.
    """
    for option in reversed(model_options):
        fn = option(fn)
    return fn


@click.group()
@click.version_option(package_name=DISTRIBUTION)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    help="No progress bars or library warnings. Progress bars are already off when "
    "stderr isn't a terminal (an agent reading the output).",
)
@click.pass_context
def cli(ctx, quiet) -> None:
    """Open Interpretability: a mechanistic interpretability project and its neuron registry.

    \f
    Args:
        ctx: Click context for reading the invoked subcommand and registering cleanup.
        quiet: If True, silence library warnings and progress bars.
    """
    import time

    from openinterpretability.core import costs

    quiet_libraries(quiet)
    costs.reset()
    start = time.perf_counter()
    command = ctx.invoked_subcommand or "open-interpretability"
    # Bookkeeping, not an experiment step. The worker's forwarded commands log themselves (#8210).
    if command not in ("costs", "loop-tokens", "usage", "worker"):
        ctx.call_on_close(lambda: costs.append_ledger(command, time.perf_counter() - start))


@cli.command()
@click.option("--record", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), help="Also write the new record here.")
@explanation_scores_option
@wiki_option
@with_model_options
def reevaluate(record, out, scores_file, wiki_dir, device, dtype):
    """Re-measure a record's stored probes under the current ReviewPolicy (no LLM calls).

    The result is a new experiment; the original record is never modified.

    \f
    Args:
        record: Path to the existing experiment JSON record.
        out: Optional file path where the new record JSON is also written.
        scores_file: Optional ``ExplanationScores`` JSON file to attach to the verdict.
        wiki_dir: Registry root directory, or empty to skip archiving.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.
    """
    from openinterpretability.agents.reviewer import evaluate_submission, probes_from_verdict
    from openinterpretability.cli_score import load_scores
    from openinterpretability.core.schemas import AuditRecord

    if _skip_wiki(wiki_dir) and out is None:
        raise click.UsageError("--out is required when --wiki-dir '' skips the registry.")
    old = AuditRecord.model_validate_json(record.read_text())
    if old.verdict is None:
        raise click.ClickException(f"{record} has no verdict to re-evaluate.")
    scores = load_scores(scores_file, old.submission)
    runner = _load_unit_runner(old.submission.identifier, device, dtype)
    submission = _clear_costs(old.submission)
    verdict = evaluate_submission(
        submission, runner, probes_from_verdict(old.verdict), old.verdict.reviewer_agent_model
    )
    scored = scores and scores.costs
    scores = scores and scores.model_copy(update={"costs": None})
    # The stored probes are still the old reviewer's, so are its model and contributor.
    update = {"explanation_scores": scores, "contributor": old.verdict.contributor}
    verdict = verdict.model_copy(update=update)
    new = AuditRecord(submission=_add_costs(submission, scored), verdict=verdict)
    click.echo(f"{old.verdict.status} -> {verdict.status} — {verdict.notes}")
    _write_wiki(old, wiki_dir, kind="backfill")  # no-op when the original is already archived
    _write_copy(new, out)
    _write_wiki(new, wiki_dir, kind="reevaluation", previous_status=old.verdict.status)


# deploy and social: the commands that labinacan gives every project's site (#6628).
for _command in site_commands("OPENINTERPRETABILITY_SITE_URL", project_site_url):
    cli.add_command(_command)


# Registers the registry-maintenance commands on `cli`.
from openinterpretability import (  # noqa: E402, F401
    cli_answers,
    cli_ask,
    cli_baseline,
    cli_benchmark,
    cli_build,
    cli_check,
    cli_circuits,
    cli_claude_session,
    cli_concepts,
    cli_corpus,
    cli_costs,
    cli_coverage,
    cli_crossref,
    cli_errata,
    cli_evidence,
    cli_evidence_store,
    cli_explain,
    cli_explain_family,
    cli_fix,
    cli_fix_promote,
    cli_fix_reproduce,
    cli_head_program,
    cli_interference,
    cli_loop,
    cli_loop_tokens,
    cli_map,
    cli_measure,
    cli_model_check,
    cli_neuronpedia,
    cli_patch,
    cli_pause,
    cli_pole_effects,
    cli_priorities,
    cli_probing,
    cli_provider,
    cli_query,
    cli_registry,
    cli_reproduce,
    cli_review,
    cli_scan,
    cli_score,
    cli_sisters,
    cli_steering_effect,
    cli_superpositions,
    cli_sweep,
    cli_trajectories,
    cli_wiring,
    cli_worker,
    mcp_server,
)


def _enable_faulthandler() -> bool:
    """Enable Python's native crash traceback handler on stderr when supported.

    Returns:
        True when ``faulthandler.enable`` succeeded, else False when stderr lacks a file
        descriptor.
    """
    import faulthandler
    import io

    try:
        faulthandler.enable()
    except (AttributeError, OSError, io.UnsupportedOperation):
        return False
    return True


def main() -> None:
    """The console entry point: run the CLI, and print this repo's or labinacan's error as text.

    If the GPU (MPS or CUDA) fails, it runs the command again (``harness/devices.py``). After
    a CUDA out-of-memory error that is on the GPU with smaller batches. Else it is on the CPU.
    """
    from openinterpretability.harness import devices

    _enable_faulthandler()
    try:
        cli(standalone_mode=True)
    except (OpenInterpretabilityError, LabinacanError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    except Exception as exc:
        if gpu := devices.gpu_failed(exc):
            devices.retry(exc, gpu)
        raise


if __name__ == "__main__":
    main()
