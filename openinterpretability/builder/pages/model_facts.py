"""What the Models page says about each supported model, read from its ``config.json``.

The config is the one source. The parameter count comes from building the model from
its config on the meta device, so no weights load. The Hub's safetensors count is not
used: for GPT-2 it includes the attention-mask buffers (137M, not 124M).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from openinterpretability.planning.planner_models import config_dims, model_config


@dataclass(frozen=True)
class ModelFacts:
    """The architecture of one model. A field is None when the config does not give it."""

    parameters: int | None
    layers: int | None
    mlp_width: int | None
    activation: str | None


def parameter_count(config: dict) -> int | None:
    """Parameters of the model that ``config`` describes, tied weights counted once.

    Buffers (such as GPT-2's attention mask) are not parameters, so they are not counted.
    Returns None when transformers cannot build the model from the config.

    Args:
        config: Parsed ``config.json`` dictionary for the model.

    Returns:
        Total parameter count on the meta device, or None when the model cannot be built.

    Examples:
        >>> cfg = {"model_type": "gpt2", "n_embd": 4, "n_layer": 1, "n_head": 1,
        ...        "vocab_size": 8, "bos_token_id": 0, "eos_token_id": 0}
        >>> parameter_count(cfg)
        4380
        >>> parameter_count({"model_type": "unknown-arch"}) is None
        True
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        cfg = AutoConfig.for_model(**config)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
    except Exception:  # an architecture this transformers version does not know
        return None
    return sum(p.numel() for p in model.parameters())


def facts_from_config(config: dict) -> ModelFacts:
    """The facts that ``config`` gives.

    Args:
        config: Parsed ``config.json`` dictionary for the model.

    Returns:
        A :class:`ModelFacts` record populated from ``config``.

    Examples:
        >>> cfg = {"model_type": "gpt2", "n_embd": 4, "n_layer": 1, "n_head": 1,
        ...        "vocab_size": 8, "bos_token_id": 0, "eos_token_id": 0,
        ...        "activation_function": "gelu_new"}
        >>> facts_from_config(cfg)
        ModelFacts(parameters=4380, layers=1, mlp_width=16, activation='gelu_new')
    """
    dims = config_dims(config)
    activation = config.get("hidden_act") or config.get("activation_function")
    return ModelFacts(
        parameters=parameter_count(config),
        layers=dims[0] if dims else None,
        mlp_width=dims[1] if dims else None,
        activation=activation if isinstance(activation, str) else None,
    )


def load_model_facts(models: Iterable[str], download: bool = True) -> dict[str, ModelFacts]:
    """The facts of each model whose ``config.json`` can be read, omitting others.

    Args:
        models: Model names whose configs to load.
        download: Whether to fetch missing configs from the Hub
            (:func:`openinterpretability.planning.planner_models.model_config`).

    Returns:
        Mapping from each loaded model name to its :class:`ModelFacts`.
    """
    facts = {}
    for model in models:
        config = model_config(model, download)
        if config is not None:
            facts[model] = facts_from_config(config)
    return facts


def format_parameters(n: int | None) -> str:
    """Format a parameter count to three significant figures, or ``—`` when unknown.

    Args:
        n: The parameter count (for example, ``124_000_000`` for ``124M``), or ``None``.

    Returns:
        Short human-readable count with a ``K``, ``M``, or ``B`` unit, or ``—`` for None.

    Examples:
        >>> format_parameters(124_000_000)
        '124M'
        >>> format_parameters(None)
        '—'
    """
    if n is None:
        return "—"
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return str(n)


def placeholder_models(configured: Iterable[str], studied: Iterable, facts: dict) -> list:
    """An empty model node for each configured model with no record yet.

    So such a model gets a page. A model whose config gives no layer count is left out:
    its page would have no layers to show.

    Args:
        configured: Configured model names from the planner.
        studied: Model nodes that already have records in the site tree.
        facts: Architecture facts keyed by model name.

    Returns:
        Empty :class:`~openinterpretability.builder.registry.tree.ModelNode` objects for unstudied
        configured models whose config reports a layer count.

    Examples:
        >>> facts = {"gpt2": ModelFacts(124_000_000, 12, 3072, "gelu_new")}
        >>> [m.slug for m in placeholder_models(["gpt2"], [], facts)]
        ['gpt2']
    """
    from openinterpretability.builder.registry.tree import ModelNode, model_href
    from openinterpretability.core.identifiers import model_slug

    have = {m.name for m in studied}
    nodes = []
    for name in configured:
        f = facts.get(name)
        if name in have or f is None or not f.layers:
            continue
        slug = model_slug(name)
        nodes.append(ModelNode(name, slug, f.layers, model_href(slug), f.mlp_width))
    return nodes


def models_view(configured: Iterable[str], nodes: Iterable, facts: dict, licenses: dict):
    """One row per configured model for the Models page, in the configured order.

    Layers and MLP width fall back to what the records give when the config cannot be read.

    Args:
        configured: Configured model names in the order the Models page lists them.
        nodes: The model nodes that have a site page.
        facts: Architecture facts keyed by model name.
        licenses: License terms keyed by model name.

    Returns:
        List of row dictionaries for the Models table, in ``configured`` order.

    Examples:
        >>> facts = {"gpt2": ModelFacts(124_000_000, 12, 3072, "gelu_new")}
        >>> rows = models_view(["gpt2"], [], facts, {})
        >>> rows[0]["name"], rows[0]["size"], rows[0]["layers"]
        ('gpt2', '124M', 12)
    """
    by_name = {m.name: m for m in nodes}
    rows = []
    for name in configured:
        node, f = by_name.get(name), facts.get(name)
        rows.append(
            {
                "name": name,
                "href": node.href if node else None,
                "size": format_parameters(f.parameters if f else None),
                "parameters": f.parameters if f else None,
                "layers": (f and f.layers) or (node.n_layers if node else None),
                "mlp_width": (f and f.mlp_width) or (node.mlp_width if node else None),
                "activation": f.activation if f else None,
                "terms": licenses.get(name),
                "experiments": node.experiments if node else 0,
                "verified": (node.verified + node.verified_heads) if node else 0,
            }
        )
    return rows


def render_models(render, models, facts: dict, render_model, draws=()) -> list[dict]:
    """Write the Models page, and a page for each configured model with no record yet.

    From ``draws``, ``explore_focus`` gives each model's verified count for its card, which
    shows its pieces bars as the home page does (#3287).

    Args:
        render: The site compiler's template renderer.
        models: Studied model nodes in the site tree.
        facts: Architecture facts keyed by model name.
        render_model: Callback that renders one model's pages.
        draws: Random draws and stop records used to count studied units.

    Returns:
        The page's rows (:func:`models_view`), which ``llms.txt`` lists too (#6666).

    Examples:
        >>> pages = []
        >>> def render(href, tmpl, **kw):
        ...     pages.append(href)
        >>> render.common = {"model_licenses": {}}
        >>> rows = render_models(render, [], {}, lambda *args: None)
        >>> pages, "openai-community/gpt2" in [r["name"] for r in rows]
        (['models/index.html'], True)
    """
    from openinterpretability.planning.planner import configured_models

    configured = configured_models()
    empty = placeholder_models(configured, models, facts)
    for model in empty:
        render_model(render, model, {}, set())
    rows = models_view(configured, [*models, *empty], facts, render.common["model_licenses"])
    from openinterpretability.builder.registry.stopped import explore_focus

    explore = explore_focus(models, draws)  # proven dead counts as verified, as on the home page
    atlas = render.common["concept_atlas"](models) if "concept_atlas" in render.common else None
    render("models/index.html", "models/models.html", rows=rows, models=models, explore=explore,
           atlas=atlas is not None)  # fmt: skip
    if atlas is not None:  # every model's poles in the shared concept map (#4586)
        render("models/atlas.html", "models/atlas.html", atlas=atlas)
    return rows


def model_page_extras(coverage_rows: dict, explanations, circuits: dict | None = None,
                      concept_map: dict | None = None) -> dict:  # fmt: skip
    """What the model pages show besides the tree, for the site context.

    ``coverage`` and ``explanations_by_model`` are keyed by model name (#3837, #4206).
    ``circuit_data`` is keyed by model slug (#4287). ``concept_map`` and ``concept_atlas``
    give per-model and cross-model views of the shared concept map (#4422, #4586).

    Args:
        coverage_rows: Raw registry coverage rows keyed by model name.
        explanations: Answer explanation records to group by model.
        circuits: Registry circuits and hub norms keyed by model slug, or ``None``.
        concept_map: Shared concept-map data for all models, or ``None``.

    Returns:
        Site context dictionary with ``coverage``, ``concept_map``, ``concept_atlas``,
        ``explanations_by_model``, and ``circuit_data``.

    Examples:
        >>> sorted(model_page_extras({}, []))
        ['circuit_data', 'concept_atlas', 'concept_map', 'coverage', 'explanations_by_model']
    """
    from openinterpretability.builder.figures.concept_map_view import atlas_view, map_view
    from openinterpretability.builder.pages.explanation_pages import by_model
    from openinterpretability.builder.registry.coverage import coverage_view

    shown = {"coverage": coverage_view(coverage_rows),
             "concept_map": lambda model: map_view(model, concept_map),
             "concept_atlas": lambda models: atlas_view(models, concept_map)}  # fmt: skip
    return shown | {"explanations_by_model": by_model(explanations), "circuit_data": circuits or {}}
