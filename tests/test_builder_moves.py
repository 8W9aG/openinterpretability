"""Compatibility for the builder module split (#15582)."""

import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "name,group",
    [
        ("agents", "pages"),
        ("aligned", "registry"),
        ("answer_steps", "pages"),
        ("build_archive", "archive"),
        ("capability_pages", "pages"),
        ("charts", "figures"),
        ("circuit_pages", "pages"),
        ("circuit_tasks", "registry"),
        ("circuit_units", "registry"),
        ("circuits", "registry"),
        ("concept_map_view", "figures"),
        ("corpora", "registry"),
        ("coverage", "registry"),
        ("dashboard", "figures"),
        ("draws_export", "export"),
        ("experiment", "registry"),
        ("experiment_view", "pages"),
        ("explanation_figures", "figures"),
        ("explanation_pages", "pages"),
        ("explanation_views", "pages"),
        ("feeds", "pages"),
        ("figure_parts", "figures"),
        ("fix_pages", "pages"),
        ("gate_advice", "pages"),
        ("github_wiki", "archive"),
        ("github_wiki_guard", "archive"),
        ("graph_figure", "figures"),
        ("head_sister_view", "pages"),
        ("heat", "figures"),
        ("illustration_ink", "figures"),
        ("illustrations", "figures"),
        ("learned_baseline", "pages"),
        ("llms_txt", "pages"),
        ("model_facts", "pages"),
        ("model_node", "registry"),
        ("neuronpedia_export", "export"),
        ("packed_record", "archive"),
        ("palette", "figures"),
        ("parquet_export", "export"),
        ("parquet_rows", "export"),
        ("parquet_schema", "export"),
        ("patch_changes", "pages"),
        ("patch_diagram", "figures"),
        ("patch_pages", "pages"),
        ("patch_views", "pages"),
        ("pending", "registry"),
        ("pieces", "figures"),
        ("pole_scans", "pages"),
        ("probe_facts", "registry"),
        ("recent", "pages"),
        ("record_text", "registry"),
        ("registry_apart", "export"),
        ("registry_pii", "archive"),
        ("registry_stats", "registry"),
        ("route_figures", "figures"),
        ("sections", "pages"),
        ("significance", "registry"),
        ("sister_graph", "figures"),
        ("sister_pages", "pages"),
        ("slim", "archive"),
        ("slim_cache", "archive"),
        ("standing", "registry"),
        ("standing_types", "registry"),
        ("statuses", "figures"),
        ("stopped", "registry"),
        ("stops", "registry"),
        ("structured_data", "pages"),
        ("superpositions", "registry"),
        ("taxonomy_view", "pages"),
        ("tree", "registry"),
        ("tree_helpers", "registry"),
        ("unit_nodes", "registry"),
        ("users", "registry"),
        ("vocab_charts", "figures"),
        ("wiki", "archive"),
        ("wiki_indexes", "archive"),
        ("wiki_render", "archive"),
        ("wiki_text", "archive"),
    ],
)
def test_legacy_builder_import(name, group, monkeypatch):
    builder = import_module("openinterpretability.builder")
    old = f"{builder.__name__}.{name}"
    new = f"{builder.__name__}.{group}.{name}"
    monkeypatch.delitem(sys.modules, old, raising=False)
    monkeypatch.delattr(builder, name, raising=False)
    with pytest.warns(DeprecationWarning) as caught:
        alias = import_module(old)
    assert str(caught[0].message) == f"{old} is deprecated. Import {new} instead."
    assert alias is import_module(new)
    assert getattr(builder, name) is alias
    assert alias.__spec__.name == new
    del sys.modules[old]
    delattr(builder, name)


def test_unknown_builder_module():
    with pytest.raises(ModuleNotFoundError, match="openinterpretability.builder.unknown"):
        import_module("openinterpretability.builder.unknown")
