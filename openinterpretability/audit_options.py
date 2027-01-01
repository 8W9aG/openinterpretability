"""Options that ``open-interpretability audit`` and ``scan`` share, and how unit options resolve.

The shared ones are the scan cache and ``--selection``. The checks of ``audit``'s options
that go together, or apart, are here too.

``--selection`` says how a chosen unit was selected, as its provenance records it.

A ``--random`` draw records ``random`` and counts towards the registry statistics. A
unit given by layer and index records ``manual``, unless ``--selection`` says otherwise.
The planner's effect-weighted explore draws (issue #3486) pass ``attribution``. They are
drawn in proportion to an attribution-patching estimate, so they must not count as random.
Queued random priority units (issue #13045) pass ``random`` (#13402).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import click

from openinterpretability.inverse_claims import inverse_preamble  # noqa: F401  (re-exported)

DEFAULT_TOP_K = 20
"""Top examples that a scan keeps by default (``audit --top-k``)."""

scan_cache_option = click.option(
    "--scan-cache/--no-scan-cache",
    "use_scan_cache",
    default=True,
    show_default=True,
    help="Replay a cached scan of the layer, or store this one "
    "(see `open-interpretability scan-cache`).",
)


reuse_scan_option = click.option(
    "--reuse-scan",
    "reuse_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Archived record of this unit (wiki/experiments/<slug>/<id>.json): reuse its scan "
    "instead of scanning again, if the model revision, corpus and scan options are the same. "
    "Otherwise scan as usual. A revise draw passes the record it revises.",
)
top_k_option = click.option(
    "--top-k", default=DEFAULT_TOP_K, show_default=True, help="Examples shown to the proposer."
)


def open_scan_cache(enabled: bool):
    """The default layer-scan cache, or ``None`` when ``enabled`` is false.

    Args:
        enabled: Whether to open and return the default layer-scan cache.

    Returns:
        The default :class:`~openinterpretability.harness.scanning.layer_cache.LayerCache`, or
        ``None`` when caching is off.

    Examples:
        >>> open_scan_cache(False) is None
        True
    """
    from openinterpretability.harness.scanning.layer_cache import LayerCache

    return LayerCache.default() if enabled else None


# Selections a unit given by layer and index may record; matches core.schemas.SelectionMethod.
CHOSEN = ("manual", "attribution", "steered", "random")

selection_option = click.option(
    "--selection",
    type=click.Choice(CHOSEN),
    help="How a unit given by layer and index was chosen (default manual). Effect-weighted "
    "draws pass attribution; draws by the verify predictor's ranking pass steered; queued "
    "random priority units pass random. Ignored with --random.",
)


def selection(random_pick: bool, chosen: str | None) -> str:
    """The ``provenance.selection`` of a scan.

    Args:
        random_pick: Whether the unit was drawn at random with ``--random``.
        chosen: Explicit ``--selection`` value for a non-random unit, or ``None``.

    Returns:
        ``"random"`` for a random draw, else ``chosen`` or ``"manual"``.

    Examples:
        >>> (selection(True, "attribution"), selection(False, None))
        ('random', 'manual')
        >>> selection(False, "attribution")
        'attribution'
    """
    return "random" if random_pick else chosen or "manual"


def read_superposition(path: Path, unit: str):
    """(unit, model, layer, profile) from a superposition's definition file.

    Args:
        path: JSON file defining the superposition's model, layer, and profile.
        unit: Value passed to ``--unit``; must stay at its default ``"neuron"``.

    Returns:
        A tuple ``("superposition", model, layer, profile)`` parsed from ``path``.

    Raises:
        click.UsageError: When ``unit`` is not ``"neuron"``.
        click.BadParameter: When ``path`` lacks ``model`` or ``layer``, or fails validation.

    Examples:
        >>> p = getfixture("tmp_path") / "sup.json"
        >>> _ = p.write_text(json.dumps({
        ...     "model": "m", "layer": 1, "method": "circuit", "source": "s",
        ...     "members": [{"neuron_idx": 0, "weight": 1.0}, {"neuron_idx": 2, "weight": -0.5}],
        ... }))
        >>> kind, model, layer, profile = read_superposition(p, "neuron")
        >>> (kind, model, layer, profile.neurons)
        ('superposition', 'm', 1, [0, 2])
    """
    from pydantic import ValidationError

    from openinterpretability.core.profiles import SuperpositionProfile

    if unit != "neuron":
        raise click.UsageError("--superposition is a unit of its own; don't combine it.")
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        model, layer = data.pop("model"), data.pop("layer")
        return "superposition", model, layer, SuperpositionProfile.model_validate(data)
    except (KeyError, ValidationError) as exc:
        raise click.BadParameter(str(exc), param_hint="--superposition") from exc


def resolve_unit(unit, neuron, pole, head, feature, dictionary) -> str:
    """The unit ``--unit`` names, or the one the other options imply.

    Args:
        unit: Explicit ``--unit`` choice, or ``None`` to infer it from the other options.
        neuron: Neuron index from ``--neuron``, or ``None``.
        pole: Pole side from ``--pole``, or ``None``.
        head: Attention head index from ``--head``, or ``None``.
        feature: Dictionary feature index from ``--feature``, or ``None``.
        dictionary: Dictionary name from ``--dictionary``, or ``None``.

    Returns:
        The resolved unit kind: ``"neuron"``, ``"head"``, or ``"feature"``.

    Raises:
        click.UsageError: When unit-specific options conflict with the resolved unit kind.

    Examples:
        >>> resolve_unit(None, 3, "positive", None, None, None)
        'neuron'
        >>> resolve_unit(None, None, None, 2, None, None)
        'head'
    """
    if unit is None:
        unit = "head" if head is not None else "neuron"
        unit = "feature" if feature is not None or dictionary is not None else unit
    if unit != "neuron" and (neuron is not None or pole is not None):
        raise click.UsageError(f"--neuron and --pole are for neurons; a {unit} has neither.")
    if head is not None and unit != "head":
        raise click.UsageError("--head needs --unit head (or no --unit).")
    if unit != "feature" and (feature is not None or dictionary is not None):
        raise click.UsageError("--feature and --dictionary need --unit feature (or no --unit).")
    return unit


inverse_option = click.option(
    "--inverse",
    is_flag=True,
    help="Audit a default-on neuron pole with an inverse claim: when it goes quiet. "
    "Reviewed with the gates' sides swapped (docs/PROTOCOL.md, Inverse claims, #4951).",
)


def mock_review_options(command):
    """Attach ``--mock-probes`` and ``--mock-reviewer-model`` options to ``command`` (#9212).

    Args:
        command: Click command function to decorate.

    Returns:
        The decorated Click command function.

    Examples:
        >>> cmd = mock_review_options(click.command()(lambda **kw: kw))
        >>> sorted(p.name for p in cmd.params)
        ['mock_probes', 'mock_reviewer_model']
    """
    from openinterpretability.cli import recorded_model_option

    command = click.option(
        "--mock-reviewer-model",
        default=None,
        callback=recorded_model_option,
        help="Model of the mock reviewer that wrote --mock-probes (for example "
        "external/claude-haiku-5-5). Recorded in provenance.costs.",
    )(command)
    path_type = click.Path(
        exists=True, dir_okay=False, path_type=Path
    )  # pragma: no mutate, equivalent: click treats dir_okay=None and False alike
    return click.option(
        "--mock-probes",
        "mock_probes",
        multiple=True,
        type=path_type,
        help="Mock-reviewer ProbeSet JSON from a pre-submission check (repeat per round). "
        "Records usage only; never copied into the submission or shown to the real reviewer.",
    )(command)


def check_mock_review(
    mock_probes: Sequence[Path],
    mock_reviewer_model: str | None,
    evidence_file: Path | None,
) -> None:
    """Reject invalid combinations of ``--mock-probes`` and ``--mock-reviewer-model`` (#9212).

    Args:
        mock_probes: Mock-reviewer probe files, or empty.
        mock_reviewer_model: Recorded model name of the mock reviewer, or ``None``.
        evidence_file: The ``--evidence`` file, or ``None``.

    Raises:
        click.UsageError: When only one mock-review option is set, or ``--evidence`` is absent.

    Examples:
        >>> check_mock_review((), None, None)
        >>> check_mock_review((Path("p.json"),), "external/test", Path("ev.json"))
    """
    if bool(mock_probes) != bool(mock_reviewer_model):
        raise click.UsageError("--mock-probes and --mock-reviewer-model go together.")
    if mock_probes and evidence_file is None:
        raise click.UsageError(
            "--mock-probes and --mock-reviewer-model need --evidence and --hypothesis."
        )


def check_steps(
    evidence_file,
    hypothesis_file,
    evidence_out,
    superseded_file,
    agent_model,
    mock_probes: Sequence[Path] = (),
    mock_reviewer_model: str | None = None,
):
    """Refuse options that don't go together, or apart, across the one- and two-step audits.

    Args:
        evidence_file: The ``--evidence`` file, or None.
        hypothesis_file: The ``--hypothesis`` file, or None.
        evidence_out: The ``--evidence-out`` file, or None.
        superseded_file: The ``--supersedes`` record, or None.
        agent_model: The ``--agent-model``, or None.
        mock_probes: Optional mock-reviewer probe files from pre-submission rounds.
        mock_reviewer_model: Optional recorded model name of the mock reviewer.

    Raises:
        click.UsageError: Two options that go together are apart, or two that don't are together.

    Examples:
        >>> check_steps(Path("ev.json"), Path("hyp.json"), None, None, "external/test")
        >>> check_steps(Path("ev.json"), None, None, None, "external/test")
        Traceback (most recent call last):
        click.exceptions.UsageError: --evidence and --hypothesis go together.
    """
    if (evidence_file is None) != (hypothesis_file is None):
        raise click.UsageError("--evidence and --hypothesis go together.")
    if superseded_file is not None and evidence_out is not None:
        raise click.UsageError(
            "--supersedes goes on the step that writes the submission (with --hypothesis)."
        )
    if evidence_file is not None and evidence_out is not None:
        raise click.UsageError("--evidence-out scans; --evidence reuses a scan. Pick one.")
    if evidence_file is not None and not agent_model:
        raise click.UsageError(
            "--agent-model is required with --hypothesis: name the model that wrote it."
        )
    check_mock_review(mock_probes, mock_reviewer_model, evidence_file)


def check_scan(evidence_file, model_name, stride, window_tokens) -> None:
    """Reject scan options that do not go together, before any model loads.

    Args:
        evidence_file: The ``--evidence`` file, or None.
        model_name: The ``--model``, or None.
        stride: The ``--stride``, or None.
        window_tokens: The ``--window-tokens``, or None.

    Raises:
        click.UsageError: ``--stride`` without fitting windows, or no ``--model`` to scan.

    Examples:
        >>> check_scan(None, "gpt2", 64, 128)
        >>> check_scan(None, None, None, None)
        Traceback (most recent call last):
        click.exceptions.UsageError: --model is required unless --evidence is given.
    """
    if stride is not None and (window_tokens is None or stride > window_tokens):
        raise click.UsageError("--stride needs --window-tokens, and can't exceed it.")
    if evidence_file is None and model_name is None:
        raise click.UsageError("--model is required unless --evidence is given.")


def check_reuse(reuse_file: Path | None, evidence_file: Path | None, random_pick: bool) -> None:
    """Refuse ``--reuse-scan`` where there is no scan of a chosen unit to replace.

    Args:
        reuse_file: The ``--reuse-scan`` record, or None.
        evidence_file: The ``--evidence`` file, or None. It already skips the scan.
        random_pick: Whether ``--random`` draws the unit.

    Raises:
        click.UsageError: ``--reuse-scan`` with ``--evidence`` or with ``--random``.

    >>> check_reuse(None, Path("ev.json"), True)  # no --reuse-scan: nothing to check
    >>> check_reuse(Path("r.json"), None, True)
    Traceback (most recent call last):
    click.exceptions.UsageError: --reuse-scan needs a chosen unit, not --random.
    """
    if reuse_file is None:
        return
    if evidence_file is not None:
        raise click.UsageError("--reuse-scan replaces a scan; --evidence already skips it.")
    if random_pick:
        raise click.UsageError("--reuse-scan needs a chosen unit, not --random.")
