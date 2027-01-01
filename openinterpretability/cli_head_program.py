"""CLI command ``open-interpretability head-program`` (#3249).

Evaluates a Python head program against one head's attention pattern (IoU). It also
patches the pattern into the forward pass alongside zero-ablation and uniform baselines.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, with_model_options
from openinterpretability.harness.patching.head_program import (
    HeadProgramReport,
    evaluate_head_program,
)
from openinterpretability.head_program import BUILTINS, DEFAULT_MAX_STEPS

DEFAULT_TEXTS = (
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Alice gave Bob the book, and Bob thanked Alice for the book.",
    "In Python, a function starts with def and returns a value.",
    "One, two, three, four, five, six, seven, eight, nine, ten.",
)


def _load_texts(texts: tuple[str, ...], corpus: Path | None) -> list[str]:
    """Resolve evaluation texts from ``--text``, ``--corpus``, or defaults.

    Args:
        texts: Texts passed through repeated ``--text`` options.
        corpus: Optional path to a newline-delimited text file.

    Returns:
        Non-empty list of text strings to evaluate.

    Raises:
        click.UsageError: Both ``--text`` and ``--corpus`` were supplied, or ``corpus``
            contains no non-empty lines.
    """
    if texts and corpus is not None:
        raise click.UsageError("pass either --text or --corpus, not both")
    if corpus is not None:
        lines = [line.strip() for line in corpus.read_text(encoding="utf-8").splitlines()]
        loaded = [line for line in lines if line]
        if not loaded:
            raise click.UsageError(f"{corpus} has no non-empty lines")
        return loaded
    return list(texts) if texts else list(DEFAULT_TEXTS)


def _load_source(program: Path | None, builtin: str | None) -> tuple[str, str]:
    """Load program source code and display name from ``--program`` or ``--builtin``.

    Args:
        program: Path to a Python file defining ``predict_attention(tokens)``.
        builtin: Name of a canonical built-in program from :data:`BUILTINS`.

    Returns:
        Tuple of ``(program_name, source_code)``.

    Raises:
        click.UsageError: Neither or both of ``--program`` and ``--builtin`` were passed.
    """
    if program is not None and builtin is not None:
        raise click.UsageError("pass exactly one of --program or --builtin")
    if program is not None:
        return program.name, program.read_text(encoding="utf-8")
    if builtin is not None:
        return builtin, BUILTINS[builtin]
    raise click.UsageError("pass exactly one of --program or --builtin")


def _format_summary(report: HeadProgramReport) -> str:
    """Format a compact multi-line summary of ``report`` for terminal output.

    Args:
        report: Completed head-program evaluation report.

    Returns:
        Human-readable summary string.
    """
    recovery = "n/a" if report.kl_recovery is None else f"{report.kl_recovery:+.3f}"
    return "\n".join(
        [
            f"{report.model_name} L{report.layer}/H{report.head_idx} — {report.program_name}"
            f" ({report.texts_evaluated} texts)",
            f"  IoU: {report.mean_iou:.4f}"
            f" (uniform {report.mean_uniform_iou:.4f},"
            f" first_token {report.mean_first_token_iou:.4f})",
            f"  KL:  {report.mean_kl_program:.6f}"
            f" (zero-ablation {report.mean_kl_zero_ablation:.6f},"
            f" uniform {report.mean_kl_uniform:.6f}, recovery {recovery})",
            f"  PPL: {report.mean_ppl_change_pct_program:+.2f}%"
            f" (zero-ablation {report.mean_ppl_change_pct_zero_ablation:+.2f}%)",
        ]
    )


@cli.command("head-program")
@click.option("--model", required=True, help="Hugging Face model ID or local path.")
@click.option("--layer", required=True, type=int, help="Zero-based layer index.")
@click.option("--head", required=True, type=int, help="Zero-based attention head index.")
@click.option(
    "--program",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Python file defining predict_attention(tokens).",
)
@click.option(
    "--builtin",
    type=click.Choice(sorted(BUILTINS)),
    default=None,
    help="Evaluate one of the canonical built-in head programs.",
)
@click.option("--text", "texts", multiple=True, help="Held-out text to evaluate (repeatable).")
@click.option(
    "--corpus",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Text file with one held-out snippet per line.",
)
@click.option(
    "--max-steps",
    default=DEFAULT_MAX_STEPS,
    show_default=True,
    type=int,
    help="AST interpreter step budget per text.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional path to write the full JSON report.",
)
@with_model_options
def head_program(
    model: str,
    layer: int,
    head: int,
    program: Path | None,
    builtin: str | None,
    texts: tuple[str, ...],
    corpus: Path | None,
    max_steps: int,
    out: Path | None,
    device: str,
    dtype: str,
) -> None:
    """Evaluate an executable Python program on one attention head.

    \f
    Args:
        model: Hugging Face model ID or local path.
        layer: Zero-based layer index.
        head: Zero-based attention head index.
        program: Path to a Python file defining ``predict_attention(tokens)``.
        builtin: Canonical built-in head program name.
        texts: Repeatable held-out text snippets.
        corpus: Optional newline-delimited corpus file.
        max_steps: Step budget for the bounded AST interpreter.
        out: Optional JSON output path.
        device: Target device or ``auto``.
        dtype: Weight precision mode.
    """
    name, source = _load_source(program, builtin)
    snippets = _load_texts(texts, corpus)
    runner = _load_runner(model, device, dtype, attn_implementation="eager")
    report = evaluate_head_program(
        runner,
        layer,
        head,
        source,
        snippets,
        model_name=model,
        program_name=name,
        max_steps=max_steps,
    )
    click.echo(_format_summary(report))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
