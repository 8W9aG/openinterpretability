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
from openinterpretability.cli.cli_memory import memory_option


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


def measure_hypothesis(runner, evidence, draft, policy):
    """Measure ``draft.self_checks`` on ``evidence``'s unit and return the self-check.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence that names the unit and holds its top examples.
        draft: Hypothesis draft carrying ``self_checks``.
        policy: Review policy giving the active line and gate thresholds.

    Returns:
        The measured :class:`~openinterpretability.core.runtime.self_check.SelfCheck`.

    Raises:
        click.ClickException: ``draft`` has no ``self_checks`` or ``evidence`` has no
            positive max activation.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> measure_hypothesis(
        ...     None, SimpleNamespace(top_examples=[]),
        ...     SimpleNamespace(self_checks=[]), ReviewPolicy(),
        ... )
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The hypothesis draft has no self_checks.
    """
    from openinterpretability.core.runtime.self_check import measure_self_checks
    from openinterpretability.harness.units import submission_unit

    if not draft.self_checks:
        raise click.ClickException("The hypothesis draft has no self_checks.")
    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    return measure_self_checks(
        runner, submission_unit(evidence), scale, draft.self_checks, policy,
        drafts_considered=draft.drafts_considered,
    )  # fmt: skip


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


def _echo_json(payload: dict) -> None:
    """Print ``payload`` as one UTF-8 JSON line.

    Args:
        payload: JSON-serializable mapping to print.
    """
    # json.dumps treats ensure_ascii=False and None alike, so skip mutating the keyword.
    line = json.dumps(payload, ensure_ascii=False)  # pragma: no mutate, equivalent: above
    click.echo(line)


def _load_evidence_runner(evidence_file: Path, device: str, dtype: str):
    """Load scan evidence and a hook runner for its model.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        device: The device to run the model on.
        dtype: The dtype to load the model in.

    Returns:
        ``(evidence, runner)`` loaded from ``evidence_file``.
    """
    from openinterpretability.cli import _load_runner  # looked up per call, so tests can swap it
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness.units import attn_implementation

    raw = evidence_file.read_text(
        encoding="utf-8"  # pragma: no mutate, equivalent: UTF-8 is case-insensitive and default
    )
    evidence = ScanEvidence.model_validate_json(raw)
    attn = attn_implementation(evidence.identifier)
    revision = evidence.provenance.model_revision if evidence.provenance else None
    runner = _load_runner(evidence.identifier.model_name, device, dtype, revision, attn)
    return evidence, runner


def _hypothesis_payload(evidence, check, policy, pairs: dict | None) -> dict:
    """Build the JSON payload for ``measure --hypothesis``.

    Args:
        evidence: Scan evidence naming the unit and floor flag.
        check: Measured :class:`~openinterpretability.core.runtime.self_check.SelfCheck`.
        policy: Review policy supplying gate thresholds.
        pairs: Measured counterfactual pair report, or ``None``.

    Returns:
        JSON-serializable dictionary combining self-check and optional pair results.
    """
    from openinterpretability.core.runtime.self_check import self_check_warnings
    from openinterpretability.scans.measure_pairs import pair_check_warnings

    warnings = list(self_check_warnings(check, policy))
    # Match measure_texts's top-level context keys so agents can parse every mode alike.
    payload = {
        "unit": str(evidence.identifier),
        "first_token_floor": bool(evidence.first_token_floor),
        "min_specificity": policy.min_specificity,
        "min_sensitivity": policy.min_sensitivity,
        "warnings": warnings,
        **check.model_dump(),
    }
    if pairs is not None:
        warnings.extend(pair_check_warnings(pairs, policy))
        payload |= {
            "min_counterfactual_reproduction": policy.min_counterfactual_reproduction,
            "delta_abs_tolerance": policy.delta_abs_tolerance,
            "delta_rel_tolerance": policy.delta_rel_tolerance,
            "counterfactuals": pairs["pairs"],
            "counterfactual_agreed": pairs["agreed"],
            "counterfactual_measured": pairs["measured"],
            "counterfactual_reproduction": pairs["reproduction"],
            "counterfactual_passed": pairs["passed"],
        }
    return payload


def _echo_hypothesis_check(
    evidence, check, policy, as_json: bool, pairs: dict | None = None
) -> None:
    """Print ``check`` and optional ``pairs`` as JSON or as a human-readable report.

    Args:
        evidence: Scan evidence naming the unit and floor flag.
        check: Measured :class:`~openinterpretability.core.runtime.self_check.SelfCheck`.
        policy: Review policy supplying gate thresholds.
        as_json: Print one JSON object when ``True``, otherwise text lines.
        pairs: Measured counterfactual pair report from
            :func:`~openinterpretability.scans.measure_pairs.measure_pairs`, or ``None``.
    """
    from openinterpretability.core.runtime.self_check import format_self_check_report
    from openinterpretability.scans.measure_pairs import format_pair_lines

    if as_json:
        _echo_json(_hypothesis_payload(evidence, check, policy, pairs))
        return
    lines = [
        format_self_check_report(
            str(evidence.identifier), bool(evidence.first_token_floor), check, policy
        )
    ]
    if pairs is not None:
        abs_tol, rel_tol = policy.delta_abs_tolerance, policy.delta_rel_tolerance
        lines.append(
            f"Counterfactuals (delta tolerance max({abs_tol:g}, {rel_tol:g} × |expected|); "
            f"need >= {policy.min_counterfactual_reproduction:g}):"
        )
        lines.extend(format_pair_lines(pairs))
    click.echo("\n".join(lines))


def _run_hypothesis_mode(
    evidence_file: Path, hypothesis_file: Path, policy, as_json: bool, device: str, dtype: str
) -> None:
    """Validate ``hypothesis_file``, measure its checks and pairs, and print the report.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        hypothesis_file: Path to the hypothesis draft JSON file.
        policy: Review policy supplying gate thresholds.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.runtime.self_check import measure_self_checks
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.scans.measure_pairs import measure_pairs

    draft = HypothesisDraft.model_validate_json(hypothesis_file.read_text(encoding="utf-8"))
    # Load the model only after the draft passes schema validation.
    evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
    draft_pairs = [
        (cf.base_prompt, cf.counterfactual_prompt, cf.expected_delta)
        for cf in draft.counterfactuals
    ]
    pair_report = measure_pairs(runner, evidence, draft_pairs, policy)
    if draft.self_checks:
        check = measure_hypothesis(runner, evidence, draft, policy)
    else:
        scale = pair_report["max_activation"]
        check = measure_self_checks(
            runner, submission_unit(evidence), scale, (), policy,
            drafts_considered=draft.drafts_considered,
        )  # fmt: skip
    _echo_hypothesis_check(evidence, check, policy, as_json, pair_report)


def _validate_modes(
    hypothesis_files: tuple[Path, ...],
    pairs: tuple[tuple[str, str, float], ...],
    probes_file: Path | None,
    simulate: str | None,
    has_texts: bool,
    use_jev: bool,
    disagreements: Path | None = None,
) -> None:
    """Ensure exactly one measure mode is requested and ``--jev`` has multiple drafts.

    ``--disagreements`` is a mode that also reads ``--probes``, ``--pair`` and the texts.

    Args:
        hypothesis_files: One or more hypothesis draft paths.
        pairs: Counterfactual ``--pair`` triples.
        probes_file: Mock-reviewer probe file, or ``None``.
        simulate: Explanation string for ``--simulate``, or ``None``.
        has_texts: Whether ``--text`` or ``--file`` was passed.
        use_jev: Whether ``--jev`` was passed.
        disagreements: Draft path for ``--disagreements``, or ``None``.
    """
    if disagreements is not None:
        if hypothesis_files or simulate is not None or use_jev:
            raise click.UsageError(
                "--disagreements takes --probes, --pair, --text and --file, "
                "not --hypothesis, --simulate or --jev."
            )
        return
    modes = (
        bool(hypothesis_files), bool(pairs), probes_file is not None,
        simulate is not None, has_texts,
    )  # fmt: skip
    if sum(modes) > 1:
        raise click.UsageError(
            "Use --simulate, --hypothesis, --probes, --pair, or --text / --file alone, "
            "not together."
        )
    if use_jev and len(hypothesis_files) < 2:
        raise click.UsageError("--jev requires two or more --hypothesis files.")


@cli.command()
@click.argument("evidence_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--text", "texts", multiple=True, help="A text to measure (repeat).")
@click.option(
    "--file", "text_file", type=click.File("r", encoding="utf-8"),
    help="A file with one text on each line ('-' for stdin). Blank lines are skipped.",
)  # fmt: skip
@click.option(
    "--pair", "pairs", nargs=3, type=(str, str, float), multiple=True,
    metavar="BASE COUNTERFACTUAL EXPECTED_DELTA",
    help="A counterfactual pair to check: base, counterfactual and expected delta (repeat).",
)  # fmt: skip
@click.option(
    "--hypothesis", "hypothesis_files", multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Draft JSON: measure self_checks and counterfactuals; repeat to compare drafts.",
)  # fmt: skip
@click.option(
    "--probes", "probes_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Mock-reviewer ProbeSet JSON: measure probes against specificity and sensitivity gates.",
)  # fmt: skip
@click.option(
    "--disagreements", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Draft JSON: rank with Jev where its claim and the unit disagree (#9221). Add "
    "--probes, --pair, --text or --file for more candidates.",
)  # fmt: skip
@click.option(
    "--simulate", default=None,
    help="Draft explanation text to score with Jev on held-in scan windows (#9220).",
)  # fmt: skip
@click.option(
    "--jev", "use_jev", is_flag=True,
    help="Also score candidate drafts with Jev when repeating --hypothesis.",
)  # fmt: skip
@click.option(
    "--corpus", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
    help="Scan corpus for --simulate or --jev (default: weekly or built-in corpus).",
)  # fmt: skip
@click.option(
    "--windows", default=100, show_default=True, type=click.IntRange(4, 200),
    help="Target held-in scan windows for --simulate or --jev.",
)  # fmt: skip
@click.option("--seed", default=0, show_default=True, type=int, help="Window sampling seed.")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object, for agents.")
@memory_option
@click.option(
    "--device", default="cpu", show_default=True,
    help="cpu, cuda, cuda:N, mps or auto. The default is the CPU, so it doesn't wait for a GPU.",
)  # fmt: skip
@dtype_option
def measure(  # long-function: a click command; one branch for each mode
    evidence_file, texts, text_file, pairs, hypothesis_files, probes_file,
    disagreements, simulate, use_jev, corpus, windows, seed, as_json, device, dtype,
):  # fmt: skip
    """Measure texts, pairs, drafts, probes or Jev simulation on a scan evidence file.

    EVIDENCE_FILE is the JSON that `audit --evidence-out` writes beside the proposer
    prompt. Use one of ``--text`` / ``--file``, ``--pair``, ``--hypothesis`` (repeat to
    compare drafts, optionally with ``--jev``), ``--probes``, ``--disagreements``, or
    ``--simulate``. The real reviewer never sees these runs.

    \f
    Args:
        evidence_file: Scan evidence JSON file.
        texts: Texts passed with ``--text``.
        text_file: Open file passed with ``--file``, or ``None``.
        pairs: Counterfactual triples passed with ``--pair``.
        hypothesis_files: One or more draft JSON paths passed with ``--hypothesis``.
        probes_file: Mock-reviewer ProbeSet JSON path, or ``None``.
        disagreements: Draft JSON path whose claim Jev reads, or ``None``.
        simulate: Draft explanation string for Jev simulation, or ``None``.
        use_jev: Score multi-draft candidates with Jev when repeating ``--hypothesis``.
        corpus: Optional scan corpus path for ``--simulate`` or ``--jev``.
        windows: Target held-in scan window count.
        seed: Window sampling seed.
        as_json: Print JSON instead of text lines.
        device: Device for loading the model.
        dtype: Dtype for loading the model.

    Raises:
        click.UsageError: Inputs are missing, mixed across modes, or invalid.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.scans.measure_disagreements import _run_disagreements_mode
    from openinterpretability.scans.measure_drafts import _run_drafts_mode
    from openinterpretability.scans.measure_pairs import _run_pairs_mode
    from openinterpretability.scans.measure_simulate import _run_simulate_mode
    from openinterpretability.sessions.mock_review import _run_probes_mode

    policy = ReviewPolicy()
    _validate_modes(
        hypothesis_files, pairs, probes_file, simulate,
        bool(texts) or text_file is not None, use_jev, disagreements,
    )  # fmt: skip
    if disagreements is not None:
        _run_disagreements_mode(
            evidence_file, disagreements, probes_file, read_texts(texts, text_file), pairs,
            policy, as_json, device, dtype,
        )  # fmt: skip
    elif simulate is not None:
        _run_simulate_mode(
            evidence_file, simulate, policy, as_json, device, dtype, corpus, windows, seed
        )
    elif probes_file is not None:
        _run_probes_mode(evidence_file, probes_file, policy, as_json, device, dtype)
    elif len(hypothesis_files) == 1:
        _run_hypothesis_mode(evidence_file, hypothesis_files[0], policy, as_json, device, dtype)
    elif len(hypothesis_files) > 1:
        _run_drafts_mode(
            evidence_file, hypothesis_files, policy, as_json, device, dtype,
            use_jev=use_jev, corpus=corpus, windows=windows, seed=seed,
        )  # fmt: skip
    elif pairs:
        _run_pairs_mode(evidence_file, pairs, policy, as_json, device, dtype)
    else:
        wanted = read_texts(texts, text_file)
        if not wanted:
            raise click.UsageError(
                "Give at least one text with --text or --file, a pair with --pair, "
                "pass --hypothesis, pass --probes, or pass --simulate."
            )
        evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
        report = measure_texts(runner, evidence, wanted, policy)
        _echo_json(report) if as_json else click.echo(format_report(report))
