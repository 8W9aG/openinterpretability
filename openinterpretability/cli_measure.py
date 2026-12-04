"""The ``measure`` command: one unit's peak strength on texts that an agent writes (#8945).

A proposer in a loop session can't run ``uv run python`` (#3258). This command lets it
measure its own near-miss and holdout texts before it answers. The direct API proposer
does the same in :mod:`openinterpretability.agents.proposer_refine`, and this command uses
its peak reading.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import cli, dtype_option
from openinterpretability.cli_memory import memory_option


def read_texts(texts: tuple[str, ...], text_file) -> list[str]:
    """Return the ``--text`` values, then the lines of ``text_file`` that are not blank.

    Args:
        texts: The ``--text`` values, in the order given.
        text_file: An open text file with one text on each line, or ``None``.

    Returns:
        The texts to measure.

    Examples:
        >>> import io
        >>> read_texts(("a b",), io.StringIO("c d\\n\\n  \\ne f\\n"))
        ['a b', 'c d', 'e f']
        >>> read_texts((), None)
        []
    """
    lines = text_file.read().splitlines() if text_file is not None else []
    return [*texts, *(line for line in lines if line.strip())]


def measure_texts(runner, evidence, texts: list[str], policy) -> dict:
    """Measure each text's peak on ``evidence``'s unit, as a fraction of its recorded max.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence that names the unit and holds its top examples.
        texts: Texts to measure.
        policy: The review policy. It gives the active line, as a fraction of the recorded
            max, and the specificity and sensitivity gates.

    Returns:
        The unit, its recorded max, the line, the gates and one reading for each text.
        A text with no measured token has ``measured`` false and no fraction. That is a
        one-token text, for a unit with a first-token floor.

    Raises:
        click.ClickException: The evidence has no positive recorded max.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> measure_texts(None, SimpleNamespace(top_examples=[]), ["a b"], ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    from openinterpretability.agents.proposer_refine import peak_reading
    from openinterpretability.harness.units import submission_unit

    threshold = policy.activation_threshold
    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    unit = submission_unit(evidence)
    readings = []
    for text in texts:
        reading = peak_reading(runner, unit, text)
        row: dict = {"text": text, "measured": reading is not None}
        if reading is not None:
            strength, token, position = reading
            fraction = strength / scale
            row |= {"fraction": round(fraction, 4), "strength": round(strength, 6),
                    "peak_token": token, "peak_position": position,
                    "active": fraction >= threshold}  # fmt: skip
        readings.append(row)
    return {
        "unit": str(evidence.identifier),
        "max_activation": scale,
        "activation_threshold": threshold,
        "min_specificity": policy.min_specificity,
        "min_sensitivity": policy.min_sensitivity,
        "first_token_floor": bool(evidence.first_token_floor),
        "texts": readings,
    }


def format_report(report: dict) -> str:
    """Return ``report`` from :func:`measure_texts` as lines of text, one for each text.

    Args:
        report: The result of :func:`measure_texts`.

    Returns:
        A header, one line for each text and a count of the active texts.

    Examples:
        >>> report = {"unit": "m L1/N2+", "max_activation": 4.0, "activation_threshold": 0.25,
        ...           "min_specificity": 0.8, "min_sensitivity": 0.6,
        ...           "first_token_floor": True, "texts": [
        ...     {"text": "the cat", "measured": True, "fraction": 0.5, "peak_token": " cat",
        ...      "peak_position": 1, "active": True},
        ...     {"text": "c", "measured": False}]}
        >>> print(format_report(report))
        m L1/N2+: recorded max 4; active at or above 0.25 × max (1).
        The first token is not measured.
        The review needs specificity >= 0.8 and sensitivity >= 0.6.
        0.500  active      ' cat'@1  'the cat'
          -    unmeasured          'c'
        1 of 1 measured texts active.
    """
    scale, line = report["max_activation"], report["activation_threshold"]
    lines = [
        f"{report['unit']}: recorded max {scale:.4g}; active at or above {line:g} × max "
        f"({line * scale:.4g})."
    ]
    if report["first_token_floor"]:
        lines.append("The first token is not measured.")
    lines.append(
        f"The review needs specificity >= {report['min_specificity']:g} and sensitivity >= "
        f"{report['min_sensitivity']:g}."
    )
    # One line for each text, in the order given, so the agent can match it to its text.
    for row in report["texts"]:
        if not row["measured"]:
            lines.append(f"  -    unmeasured          {row['text']!r}")
            continue
        state = "active" if row["active"] else "inactive"
        peak = f"{row['peak_token']!r}@{row['peak_position']}"
        lines.append(f"{row['fraction']:.3f}  {state:<10}  {peak}  {row['text']!r}")
    measured = [row for row in report["texts"] if row["measured"]]
    active = sum(row["active"] for row in measured)
    lines.append(f"{active} of {len(measured)} measured texts active.")
    return "\n".join(lines)


@cli.command()
@click.argument("evidence_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--text", "texts", multiple=True, help="A text to measure (repeat).")
@click.option(
    "--file",
    "text_file",
    type=click.File("r", encoding="utf-8"),
    help="A file with one text on each line ('-' for stdin). Blank lines are skipped.",
)
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object, for agents.")
@memory_option
@click.option(
    "--device",
    default="cpu",
    show_default=True,
    help="cpu, cuda, cuda:N, mps or auto. The default is the CPU, so it doesn't wait for a GPU.",
)
@dtype_option
def measure(evidence_file, texts, text_file, as_json, device, dtype):
    """Measure the peak strength of texts on the unit of a scan evidence file.

    EVIDENCE_FILE is the JSON that `audit --evidence-out` writes beside the proposer
    prompt. For each text, the command prints its peak strength as a fraction of the
    unit's recorded max. It also prints the peak token, its position and if the text is
    active. A text is active at or above the protocol's line (ReviewPolicy.activation_threshold).
    For a unit with a first-token floor, the first token is not measured. A proposer uses
    this to test its own near-miss and holdout texts. The reviewer never sees them.

    \f
    Args:
        evidence_file: The scan evidence file.
        texts: The ``--text`` values.
        text_file: The ``--file`` file, or ``None``.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.

    Raises:
        click.UsageError: No text was given.
    """
    from openinterpretability.cli import _load_runner  # looked up per call, so tests can swap it
    from openinterpretability.core.schemas import ReviewPolicy, ScanEvidence
    from openinterpretability.harness.units import attn_implementation

    wanted = read_texts(texts, text_file)
    if not wanted:
        raise click.UsageError("Give at least one text with --text or --file.")
    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    attn = attn_implementation(evidence.identifier)
    runner = _load_runner(evidence.identifier.model_name, device, dtype, None, attn)
    report = measure_texts(runner, evidence, wanted, ReviewPolicy())
    click.echo(json.dumps(report, ensure_ascii=False) if as_json else format_report(report))
