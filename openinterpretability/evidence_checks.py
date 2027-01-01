"""The checks that stop a scan: a unit that can't be audited, or a measurement that is wrong.

:mod:`openinterpretability.evidence` runs them and exports every name here.
"""

from __future__ import annotations

import click


class Unauditable(click.ClickException):
    """The scan stopped on a unit that can't be audited; ``draw`` records it.

    Args:
        message: Error message shown when the scan stops.
        draw: Optional :class:`UnauditableDraw` record for the stopped unit.
    """

    def __init__(self, message: str, draw):
        super().__init__(message)
        self.draw = draw


class ScanCorrupt(click.ClickException):
    """The scan read values that its unit can't produce, so nothing is recorded."""


def draw(ident, outcome, share, provenance):
    """An unauditable draw of ``ident``, stamped now.

    Args:
        ident: Identifier of the unit that could not be audited.
        outcome: Stop reason string (for example, ``"dead"`` or ``"default_on"``).
        share: Active token share of the unit, or ``None`` if unavailable.
        provenance: Scan provenance record attached to the draw.

    Returns:
        The record of the draw.

    Examples:
        >>> from openinterpretability.core.schemas import ExperimentProvenance, HeadIdentifier
        >>> head = HeadIdentifier(model_name="m", layer=0, head_idx=1)
        >>> scan = ExperimentProvenance.model_construct(corpus="corpus.jsonl")
        >>> stop = draw(head, "default_on", 0.61234567, scan)
        >>> stop.outcome, stop.active_share
        ('default_on', 0.612346)
    """
    from datetime import UTC, datetime

    from openinterpretability.core.analysis.draws import UnauditableDraw

    share = None if share is None else round(share, 6)
    return UnauditableDraw(
        identifier=ident,
        outcome=outcome,
        active_share=share,
        provenance=provenance,
        timestamp=datetime.now(UTC),
    )


def dead_unit(runner, ident, provenance) -> Unauditable:
    """The stop for a unit that never fires on the scan, with the weight check on a neuron.

    Args:
        runner: Loaded model runner for the weight-based dead-neuron proof.
        ident: Identifier of the unit that produced zero activations.
        provenance: Scan provenance record attached to the draw.

    Returns:
        The exception to raise, with its draw.

    Examples:
        >>> from openinterpretability.core.schemas import ExperimentProvenance, HeadIdentifier
        >>> head = HeadIdentifier(model_name="m", layer=0, head_idx=1)
        >>> scan = ExperimentProvenance.model_construct(corpus="corpus.jsonl")
        >>> dead_unit(None, head, scan).draw.outcome
        'dead'
    """
    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.harness.readouts.dead import prove_dead

    stop = draw(ident, "dead", None, provenance)
    if not isinstance(ident, NeuronIdentifier):
        return Unauditable(f"{ident} never activates on this corpus; try a larger --corpus.", stop)
    proof = prove_dead(runner, ident)
    stop = stop.model_copy(update={"proven_dead": proof.proven, "dead_bound": proof.bound})
    if proof.proven:
        return Unauditable(f"{ident} is dead: no input can make it fire ({proof.reason}).", stop)
    return Unauditable(
        f"{ident} never activates on this corpus, but the weights don't prove it dead "
        f"({proof.reason}); try a larger --corpus.",
        stop,
    )


def check_ceiling(runner, ident, peak: float) -> None:
    """Stop if the scan read a strength that the unit's activation can't produce.

    A GELU neuron's negative pole is never above about 0.170. A scan that reads more
    has measured something else, as the corrupt scan in #4581 did. So the evidence
    must not be stored.

    Args:
        runner: Loaded model runner providing the layer's activation ceiling.
        ident: Unit identifier to check when it is a negative neuron pole.
        peak: Maximum activation observed during the scan.

    Raises:
        ScanCorrupt: ``peak`` is above the pole's ceiling.

    Examples:
        >>> from openinterpretability.core.schemas import NeuronIdentifier
        >>> unit = NeuronIdentifier(model_name="m", layer=0, neuron_idx=7, pole="positive")
        >>> check_ceiling(None, unit, 50.0)  # only a negative pole has a ceiling
    """
    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.harness.readouts.dead import negative_pole_ceiling

    if not isinstance(ident, NeuronIdentifier) or ident.pole != "negative":
        return
    ceiling = negative_pole_ceiling(runner, ident.layer)
    if ceiling is not None and peak > ceiling:
        raise ScanCorrupt(
            f"The scan read {peak:.4g} on {ident}, but this pole can't exceed "
            f"{ceiling:.4g}. The measurement is wrong. Run the scan again, on CPU if "
            "it ran on a GPU."
        )


def check_default_on(ident, values, scale: float, provenance=None) -> None:
    """Stop if the unit is default-on (protocol 0.8).

    A default-on unit is active on so much of the scan that a hard negative of a few
    words would still fire. So it can't be audited as a detector. Most of GPT-2's negative
    poles are default-on (GELU's dip; docs/analyses/position-zero.md). The share is read
    from the histogram, as the review's `not_default_on` gate reads it.

    Args:
        ident: Unit identifier included in the error and draw record.
        values: Recorded token activations from the scan.
        scale: Activation scale for computing the active-share threshold.
        provenance: Optional scan provenance record for creating an :class:`UnauditableDraw`.

    Raises:
        Unauditable: The unit is default-on.

    Examples:
        >>> from openinterpretability.core.schemas import NeuronIdentifier
        >>> unit = NeuronIdentifier(model_name="m", layer=0, neuron_idx=7, pole="positive")
        >>> check_default_on(unit, [0.0, 0.0, 0.0, 4.0], scale=4.0)
        >>> check_default_on(unit, [4.0, 4.0, 4.0, 4.0], scale=4.0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        openinterpretability.evidence_checks.Unauditable: ... is default-on: ...
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.hooks import activation_histogram

    policy = ReviewPolicy()
    share = activation_histogram(values).share_at_least(policy.activation_threshold * scale)
    if share >= policy.max_active_share:
        raise Unauditable(
            f"{ident} is default-on: it is active on {share:.0%} of the scan's tokens, so no "
            "hard negative can stay inactive and it can't be audited as a detector "
            "(docs/PROTOCOL.md §1).",
            draw(ident, "default_on", share, provenance) if provenance else None,
        )


def check_context(runner, texts) -> None:
    """Whole documents must fit the model's context (GPT-2 reads 1,024 positions).

    Args:
        runner: Loaded model runner providing the model's context limit and tokenizer.
        texts: Document strings to check against the context length limit.

    Raises:
        click.UsageError: A document is longer than the context.

    Examples:
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(config=SimpleNamespace(n_positions=4))
        >>> runner = SimpleNamespace(model=model, tokenizer=SimpleNamespace(encode=list))
        >>> check_context(runner, ["abcd"])
        >>> check_context(runner, ["abcde"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        click.exceptions.UsageError: a document has 5 tokens but the model reads at most 4; ...
    """
    config = getattr(runner.model, "config", None)
    limit = getattr(config, "n_positions", None) or getattr(config, "max_position_embeddings", None)
    if not limit or runner.tokenizer is None or not texts:
        return
    longest = max(len(runner.tokenizer.encode(t)) for t in texts)
    if longest > limit:
        raise click.UsageError(
            f"a document has {longest:,} tokens but the model reads at most {limit:,}; "
            f"scan windows instead, e.g. --window-tokens {limit // 2}."
        )
