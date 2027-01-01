"""The checks of ``open-interpretability review``: its options, isolation and probes."""

from __future__ import annotations

from pathlib import Path

import click


def check_review_options(wiki_dir, out, probes_file, agent_model, scores_file, corpus,
                         inverse: bool = False) -> None:  # fmt: skip
    """Reject review options that do not go together, before any model loads.

    An inverse claim needs no explanation scores: their judges label activity, not quiet.

    Args:
        wiki_dir: Registry wiki directory, or empty string to skip.
        out: Extra record output path, or ``None``.
        probes_file: External probes JSON path, or ``None``.
        agent_model: Reviewer model string, or ``None``.
        scores_file: Precomputed explanation scores path, or ``None``.
        corpus: Scan corpus path, or ``None``.
        inverse: Skip explanation score checks for an inverse claim.

    Raises:
        click.UsageError: An option that the others need is missing.

    Examples:
        >>> check_review_options("", None, None, None, None, None)
        Traceback (most recent call last):
        click.exceptions.UsageError: --out is required when --wiki-dir '' skips the registry.
    """
    from openinterpretability.cli import _skip_wiki

    if _skip_wiki(wiki_dir) and out is None:
        raise click.UsageError("--out is required when --wiki-dir '' skips the registry.")
    if probes_file is not None and not agent_model:
        raise click.UsageError(
            "--agent-model is required with --probes: name the model that wrote them."
        )
    if not inverse and scores_file is None and (probes_file is not None or corpus is None):
        raise click.UsageError(
            "--explanation-scores is required (from `open-interpretability score`, "
            "docs/PROTOCOL.md §4); "
            "without --probes, --corpus <the scan's corpus> also works."
        )


def refuse_unisolated(probes_file: Path) -> None:
    """Stop if the usage file of ``probes_file`` says that the reviewer read blocked paths.

    ``open-interpretability usage`` writes that list from the reviewer's transcript
    (``openinterpretability/core/isolation.py``). With no usage file, nothing is checked.

    Args:
        probes_file: External probes JSON path whose usage file to inspect.

    Raises:
        click.ClickException: The reviewer read a blocked path.

    Examples:
        With no usage file, there is nothing to check:

        >>> refuse_unisolated(getfixture("tmp_path") / "review.probes.json")
    """
    from openinterpretability.core.costs import ExternalUsage, usage_path

    if not (usage_file := usage_path(probes_file)).exists():
        return
    read = ExternalUsage.model_validate_json(usage_file.read_text()).forbidden_reads
    if read:
        raise click.ClickException(
            f"The reviewer that wrote {probes_file} read blocked paths ({', '.join(read)}). "
            "They can hold probe activations (docs/PROTOCOL.md §2). Ask a new reviewer."
        )


def warn_unwritable_answer(answer: Path) -> None:
    """Warn when the reviewer isolation hook would deny a write of ``answer`` (issue #15755).

    The hook lets a reviewer subagent write only in the exchange directory of the checkout,
    which is the working directory. A reviewer that is not a subagent can use any path, so
    this is not an error.

    Args:
        answer: The probe set path that the reviewer's prompt names.

    Examples:
        >>> warn_unwritable_answer(Path("exchange/review.probes.json"))
    """
    from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
    from openinterpretability.core.runtime.isolation_paths import (
        EXCHANGE_DIR_ENV,
        _resolve,
        allowed_write,
    )

    root = _resolve(".", Path.cwd())
    if not allowed_write(_resolve(answer, root), root):
        click.echo(
            f"warning: a reviewer subagent cannot write {answer}. Its isolation hook allows "
            f"probe sets only in {DEFAULT_EXCHANGE_DIR}/ or ${EXCHANGE_DIR_ENV} "
            "(docs/PROTOCOL.md §2). Write the prompt again with a path there, for example "
            f"--emit-prompt {DEFAULT_EXCHANGE_DIR}/<key>/review.prompt.md.",
            err=True,
        )


def warn_self_review(reviewer_model: str, submission) -> None:
    """Warn when the reviewer model also proposed the hypothesis.

    Args:
        reviewer_model: Model identifier of the reviewer.
        submission: Submission holding the proposer model name.

    Examples:
        A review by another model gets no warning:

        >>> from types import SimpleNamespace
        >>> proposed = SimpleNamespace(submitting_agent_model="external/model-a")
        >>> warn_self_review("external/model-b", proposed)
    """
    from openinterpretability.core.agent_names import same_agent

    if same_agent(reviewer_model, submission.submitting_agent_model):
        click.echo(
            f"warning: {reviewer_model} both proposed and reviewed this, so the review is not "
            "independent. It will be recorded and badged as self-reviewed; a different "
            "reviewer model is preferred (docs/PROTOCOL.md §2).",
            err=True,
        )


def warn_unequal_lengths(probes, runner, submission) -> None:
    """Warn when the probe groups differ in length, as advice and not a gate (issue #3525).

    Args:
        probes: Adversarial probes to measure token lengths on.
        runner: Model runner providing the tokenizer.
        submission: Submission under review.

    Examples:
        Without a tokenizer there are no lengths to compare:

        >>> from types import SimpleNamespace
        >>> warn_unequal_lengths([], SimpleNamespace(tokenizer=None), None)
    """
    from openinterpretability.harness.scanning.confounds import length_warning

    if runner.tokenizer is None:
        return
    unequal = length_warning(probes, runner.tokenizer, bool(submission.first_token_floor))
    if unequal:
        click.echo(f"warning: {unequal}", err=True)
