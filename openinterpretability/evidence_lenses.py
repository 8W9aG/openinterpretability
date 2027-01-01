"""The lenses and attribution that follow a scan (``evidence.scan_evidence``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import click

if TYPE_CHECKING:
    from openinterpretability.evidence import ScanRequest, _Texts

# 32 x 256-token excerpts reach cos 0.997 and 10/10 top-10 overlap vs 100 full docs (#8214).
LENS_PROMPTS = 32
LENS_MAX_TOKENS = 256


def read_lenses(runner, request: ScanRequest, ident, spec, corpus: _Texts, scan):
    """Return the vocabulary lens and, for a neuron, the top examples' input attribution.

    A head has no lens, because it writes a subspace, not one direction that a lens can
    read.

    Args:
        runner: Model hook runner for lens projections and input attribution.
        request: Scan request specifying the unit kind, window length, and superposition.
        ident: Parsed unit identity with layer, index, and pole fields.
        spec: Dictionary specification used to load decoder weights for feature units.
        corpus: Loaded corpus texts supplying prompt excerpts for the Jacobian lens.
        scan: Completed scan result providing top examples and first-token floor status.

    Returns:
        A pair ``(lens, attribution)``, with ``None`` for fields that do not apply to the unit.

    Examples:
        >>> from types import SimpleNamespace
        >>> read_lenses(None, SimpleNamespace(unit="head"), None, None, None, None)
        (None, None)
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.dictionaries import load_spec
    from openinterpretability.harness.patching.input_attribution import input_attribution
    from openinterpretability.harness.readouts.jlens import direction_lens, vocabulary_lens
    from openinterpretability.harness.scanning.scan import cut_pieces
    from openinterpretability.harness.superpositions import superposition_write

    lens = attribution = None
    kind = request.unit
    if kind != "head" and not (kind == "superposition" and request.superposition.reads_input):
        click.echo("Reading the output direction through the logit and Jacobian lenses…", err=True)
        # First LENS_PROMPTS docs capped at LENS_MAX_TOKENS; stride=window avoids stride > window.
        window = min(request.window_tokens or LENS_MAX_TOKENS, LENS_MAX_TOKENS)
        pieces = cut_pieces(runner.tokenizer, corpus.texts[:LENS_PROMPTS], window, window)
        lens_texts = [p.text for p in pieces if p.start == 0]
        with costs.stage("lenses"):
            if kind == "neuron":
                lens = vocabulary_lens(
                    runner, lens_texts, ident.layer, ident.neuron_idx, ident.pole
                )
            else:  # a feature or a superposition: the direction that it writes
                direction = (
                    superposition_write(runner, ident, request.superposition)
                    if kind == "superposition"
                    else load_spec(spec, ident.layer, runner.device).w_dec[ident.feature_idx]
                )
                lens = direction_lens(runner, lens_texts, ident.layer, direction)
    if kind == "neuron":
        click.echo("Attributing the top examples' peaks to their context tokens…", err=True)
        with costs.stage("input_attribution"):
            attribution = input_attribution(
                runner,
                scan.examples,
                ident.layer,
                ident.neuron_idx,
                ident.pole,
                skip_first=scan.first_token_floor,
            )
    return lens, attribution


def with_token_change(runner, request: ScanRequest, evidence):
    """Return ``evidence`` with its TokenChange tokens when ``request`` asks for them (#7334).

    The prompts are the first long documents that ``request`` scans. A head has no
    direction to steer, so it gets none. Nor does a corpus with no document long enough.

    Args:
        runner: The loaded model.
        request: The ``ScanRequest`` that gave the evidence.
        evidence: The ``ScanEvidence``, from a scan or from a reused one.

    Returns:
        A copy with ``token_change``, or ``evidence`` itself when none was measured.

    Examples:
        >>> from types import SimpleNamespace
        >>> request = SimpleNamespace(unit="head", token_change=True)
        >>> with_token_change(None, request, "the head's evidence")
        "the head's evidence"
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.patching.token_change import token_change
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.near_misses import scanned_texts

    if not request.token_change or request.unit == "head":
        return evidence
    click.echo("Steering the unit to read the tokens whose logits change most…", err=True)
    scale = evidence.top_examples[0].max_activation
    with costs.stage("token_change"):
        found = token_change(
            runner, submission_unit(evidence), scale, scanned_texts(runner, request)
        )
    if found is None:
        return evidence
    return evidence.model_copy(update={"token_change": found})


def read_manifold(runner, ident, scan):
    """A neuron pole's multi-dimensional feature check (``harness/manifold.py``).

    ``None`` for any other unit, and for a pole with no partner poles.

    Args:
        runner: Model hook runner used to probe partner-pole geometry.
        ident: Parsed unit identity checked for ``mlp_neuron_pole`` kind, layer, and pole.
        scan: Completed scan result supplying correlated partner poles and top examples.

    Returns:
        The manifold-check result for a neuron pole with partner poles, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> head = SimpleNamespace(kind="attention_head")
        >>> read_manifold(None, head, SimpleNamespace(correlated=[])) is None
        True
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.scoring.manifold import axes, manifold_check

    if ident.kind != "mlp_neuron_pole" or not scan.correlated:
        return None
    click.echo("Checking the pole and its partners for a circle or a line…", err=True)
    with costs.stage("manifold"):
        poles = axes(ident.neuron_idx, ident.pole, scan.correlated)
        return manifold_check(
            runner, ident.layer, poles, scan.examples, bool(scan.first_token_floor)
        )
