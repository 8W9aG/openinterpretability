"""Both poles' top examples for a neuron page, side by side (moved from ``compiler.py``)."""

from __future__ import annotations

from openinterpretability.builder.figures.heat import token_heat
from openinterpretability.builder.registry.tree import Experiment
from openinterpretability.core.schemas import ActivatingExample


def pole_scans(neuron, n: int = 3) -> dict | None:
    """Both poles' top examples for a neuron page, side by side.

    The newest experiment that recorded its other pole supplies both, so they come from
    one scan. Without one (records from before both poles were scanned), each pole's
    newest experiment supplies its own, and a pole with none has no column.

    Args:
        neuron: The unit node whose pole top examples to collect.
        n: Maximum number of top activating examples to show per pole.

    Returns:
        ``{"poles": [...], "shared": experiment or None}``, with one entry for each pole of
        the neuron. None for a unit that is not a neuron, or when no pole has an example.

    Examples:
        >>> from openinterpretability.builder.registry.tree import UnitNode
        >>> pole_scans(UnitNode("m", 0, 0, "h.html", kind="attn_head")) is None
        True
        >>> pole_scans(UnitNode("m", 0, 0, "n.html")) is None  # no experiment, no example
        True
    """
    if not neuron.is_neuron:
        return None
    newest = sorted(neuron.experiments, key=lambda e: e.record.verdict.timestamp, reverse=True)
    # Prefer one shared scan with opposite_pole so both columns reflect the same sample.
    both = next((e for e in newest if e.record.submission.opposite_pole), None)
    found: dict[str, tuple[list[ActivatingExample], Experiment]] = {}
    if both is not None:
        sub = both.record.submission
        found[sub.identifier.pole] = (sub.top_examples, both)
        found[sub.opposite_pole.pole] = (sub.opposite_pole.top_examples, both)
    else:
        for e in newest:
            found.setdefault(e.side, (e.record.submission.top_examples, e))
    poles = []
    for pole in neuron.sides:
        examples, e = found.get(pole, ([], None))
        scale = max((ex.max_activation for ex in examples), default=0.0)
        poles.append(
            {
                "pole": pole,
                "max": scale,
                "examples": [token_heat(ex, scale, before=20, after=5) for ex in examples[:n]],
                "source": e,
            }
        )
    if not any(p["examples"] for p in poles):
        return None
    return {"poles": poles, "shared": both}
