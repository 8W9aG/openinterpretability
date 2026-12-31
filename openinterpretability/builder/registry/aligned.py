"""The dictionary latents aligned with a neuron's poles, as its page shows them."""

from __future__ import annotations

from openinterpretability.builder.registry.tree import feature_href
from openinterpretability.crossmodel.crossref import neuronpedia_url


def aligned_latents(model, neuron, alignment: dict, studied: set) -> list[dict]:
    """Return each pole's aligned dictionary latents for a neuron page.

    Each latent links to its page here (if audited) and on Neuronpedia (if hosted there).

    Args:
        model: The model node that owns ``neuron``.
        neuron: The unit node whose poles to look up.
        alignment: Alignment rows keyed by pole slug (``<model>/L<layer>/N<idx>-<pole>``).
        studied: Unit page hrefs that the build writes. Only these latents get local links.

    Returns:
        List of per-pole view dicts containing each aligned row and its match links.

    Examples:
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(slug="org--m")
        >>> neuron = SimpleNamespace(is_neuron=True, layer=0, idx=1, sides=["positive"])
        >>> match = SimpleNamespace(feature_idx=7, cosine=0.8)
        >>> side = SimpleNamespace(matches=[match], chance=0.2)
        >>> row = SimpleNamespace(
        ...     dictionary="unknown", slug="org--m/L0/N1-positive", writes=side, reads=None
        ... )
        >>> studied = {"models/org--m/L0/unknown/F7.html"}
        >>> rows = aligned_latents(model, neuron, {"org--m/L0/N1-positive": [row]}, studied)
        >>> [(r["pole"], r["rows"][0]["sides"][0]["matches"][0]["above"]) for r in rows]
        [('positive', True)]
    """
    if not neuron.is_neuron:
        return []
    poles = []
    for pole in neuron.sides:
        rows = alignment.get(f"{model.slug}/L{neuron.layer}/N{neuron.idx}-{pole}", [])
        views = []
        for row in rows:
            sides = []
            # Each row aligns the neuron's write and read directions separately.
            for name in ("writes", "reads"):
                side = getattr(row, name)
                if side is None:
                    continue
                matches = []
                for m in side.matches:
                    href = feature_href(model.slug, neuron.layer, row.dictionary, m.feature_idx)
                    matches.append(
                        {
                            "m": m,
                            "href": href if href in studied else None,
                            "neuronpedia": neuronpedia_url(row, m.feature_idx),
                            "above": m.cosine > side.chance,
                        }
                    )
                sides.append({"name": name, "side": side, "matches": matches})
            views.append({"row": row, "sides": sides})
        if views:
            poles.append({"pole": pole, "rows": views})
    return poles
