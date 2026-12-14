"""The site's page paths for models, layers and units, relative to the site's root."""

from __future__ import annotations


def model_href(slug: str) -> str:
    """The model's index page.

    Args:
        slug: URL-safe slug of the model.
    """
    return f"models/{slug}/index.html"


def circuits_href(slug: str) -> str:
    """The model's circuits page.

    Args:
        slug: URL-safe slug of the model.
    """
    return f"models/{slug}/circuits.html"


def circuit_href(slug: str, key: str) -> str:
    """One circuit's page, named after its root unit's key (``builder.circuits.unit_key``).

    Args:
        slug: URL-safe slug of the model.
        key: Root unit key identifying the circuit.
    """
    return f"models/{slug}/circuits/{key}.html"


def circuit_experiment_href(slug: str, circuit_id: str, record_id: str) -> str:
    """One circuit experiment's page, in a folder beside its circuit's page (#6638).

    Args:
        slug: The model's slug.
        circuit_id: The registry circuit's id, such as ``C4``.
        record_id: The record's name, its UTC timestamp.

    Returns:
        The page's path from the site's root.

    Examples:
        >>> circuit_experiment_href("m", "C4", "20261116T232532Z")
        'models/m/circuits/C4/20261116T232532Z.html'
    """
    return f"models/{slug}/circuits/{circuit_id}/{record_id}.html"


def sister_match_href(a: str, b: str) -> str:
    """A sister match's page, from its two poles' slugs in either order (#6639).

    Args:
        a: One pole's slug, such as ``openai-community--gpt2/L0/N5-positive``.
        b: The other pole's slug.

    Returns:
        The page's path from the site's root. Both orders give the same page.

    Examples:
        >>> sister_match_href("m--b/L1/N2-positive", "m--a/L0/N7-negative")
        'sisters/m--a-L0-N7-negative~m--b-L1-N2-positive.html'
        >>> sister_match_href("m--a/L0/N7-negative", "m--b/L1/N2-positive")
        'sisters/m--a-L0-N7-negative~m--b-L1-N2-positive.html'
    """
    first, second = sorted((a, b))
    return f"sisters/{first.replace('/', '-')}~{second.replace('/', '-')}.html"


def sister_index_href(slug: str) -> str:
    """The index of one model's sister matches (#6639).

    Args:
        slug: The model's slug.

    Returns:
        The page's path from the site's root.

    Examples:
        >>> sister_index_href("m")
        'models/m/sisters.html'
    """
    return f"models/{slug}/sisters.html"


def hub_href(slug: str, key: str) -> str:
    """One hub's page, named after the hub unit's key.

    Args:
        slug: URL-safe slug of the model.
        key: Unit key identifying the hub.
    """
    return f"models/{slug}/hubs/{key}.html"


def prompt_href(slug: str, prompt_id: str) -> str:
    """A prompt's page, which lists its explanations (#4503).

    Args:
        slug: URL-safe slug of the model.
        prompt_id: Stable identifier of the prompt.
    """
    return f"models/{slug}/explanations/{prompt_id}.html"


def explanation_href(slug: str, prompt_id: str, record_id: str) -> str:
    """One explanation's page, named after its record's UTC stamp (#4503).

    Args:
        slug: URL-safe slug of the model.
        prompt_id: Stable identifier of the prompt.
        record_id: UTC timestamp identifier of the explanation record.
    """
    return f"models/{slug}/explanations/{prompt_id}/{record_id}.html"


def answer_href(slug: str, prompt_id: str, record_id: str) -> str:
    """One answer experiment's page, named after its record's UTC stamp (#4909).

    Args:
        slug: URL-safe slug of the model.
        prompt_id: Stable identifier of the prompt.
        record_id: UTC timestamp identifier of the answer record.
    """
    return f"models/{slug}/explanations/{prompt_id}/answers/{record_id}.html"


def layer_href(slug: str, layer: int) -> str:
    """The layer's index page.

    Args:
        slug: URL-safe slug of the model.
        layer: Zero-based transformer layer index.
    """
    return f"models/{slug}/L{layer}/index.html"


def neuron_href(slug: str, layer: int, idx: int) -> str:
    """The neuron's page (both poles).

    Args:
        slug: URL-safe slug of the model.
        layer: Zero-based transformer layer index.
        idx: Neuron index within the layer's MLP.
    """
    return f"models/{slug}/L{layer}/N{idx}.html"


def head_href(slug: str, layer: int, idx: int) -> str:
    """The head's page.

    Args:
        slug: URL-safe slug of the model.
        layer: Zero-based transformer layer index.
        idx: Attention head index within the layer.
    """
    return f"models/{slug}/L{layer}/H{idx}.html"


def feature_href(slug: str, layer: int, dictionary: str, idx: int) -> str:
    """The dictionary feature's page.

    Args:
        slug: URL-safe slug of the model.
        layer: Zero-based transformer layer index.
        dictionary: Registered sparse dictionary name.
        idx: Feature index within the dictionary.
    """
    return f"models/{slug}/L{layer}/{dictionary}/F{idx}.html"


def superposition_href(slug: str, layer: int, superposition_id: str) -> str:
    """The superposition's page.

    Args:
        slug: URL-safe slug of the model.
        layer: Zero-based transformer layer index.
        superposition_id: Identifier of the superposition group within the layer.
    """
    return f"models/{slug}/L{layer}/S{superposition_id}.html"


def unit_href(ident) -> str:
    """The page of the neuron, head, feature or superposition ``ident`` names.

    Args:
        ident: Unit identifier object specifying ``kind``, ``model_slug``, and coordinates.
    """
    if ident.kind == "dictionary_feature":
        return feature_href(ident.model_slug, ident.layer, ident.dictionary, ident.index)
    if ident.kind == "superposition":
        return superposition_href(ident.model_slug, ident.layer, ident.superposition_id)
    href = head_href if ident.kind == "attn_head" else neuron_href
    return href(ident.model_slug, ident.layer, ident.index)


def experiment_href(slug: str, experiment_id: str) -> str:
    """The experiment's page, at the path of its record under ``wiki/experiments/``.

    ``slug`` is the unit's identifier slug, for a neuron its pole's (``…/L3/N7-positive``).

    Args:
        slug: Unit identifier slug, including the pole for neurons.
        experiment_id: Timestamp or stem identifying the experiment record.
    """
    return f"models/{slug}/{experiment_id}.html"


def user_href(handle: str) -> str:
    """The page of the person with the public handle ``handle``.

    Args:
        handle: Public contributor handle used as the profile page stem.
    """
    return f"users/{handle}.html"
