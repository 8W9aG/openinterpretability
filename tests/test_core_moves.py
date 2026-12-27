"""Compatibility for the core module split (#15585)."""

import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "name,group",
    [
        ("answer_reading_records", "records"),
        ("answer_records", "records"),
        ("answer_rules", "analysis"),
        ("attribution", "analysis"),
        ("cache_dirs", "runtime"),
        ("capability_records", "records"),
        ("causal", "analysis"),
        ("circuit_records", "records"),
        ("claim_tests", "analysis"),
        ("confounds", "analysis"),
        ("cost_records", "records"),
        ("draws", "analysis"),
        ("evidence", "records"),
        ("examples", "analysis"),
        ("explanation", "analysis"),
        ("explanation_inputs", "records"),
        ("explanation_records", "records"),
        ("fix_records", "records"),
        ("hub_download", "runtime"),
        ("isolation_paths", "runtime"),
        ("ledger", "records"),
        ("manifold", "analysis"),
        ("patch_units", "analysis"),
        ("patchscope", "analysis"),
        ("pricing", "runtime"),
        ("probing", "analysis"),
        ("rivals", "analysis"),
        ("run_environment", "runtime"),
        ("self_check", "runtime"),
        ("specificity", "analysis"),
        ("steering", "analysis"),
        ("token_change", "analysis"),
        ("transcripts", "records"),
        ("vocabulary_lens", "analysis"),
    ],
)
def test_legacy_core_import(name, group, monkeypatch):
    core = import_module("openinterpretability.core")
    old = f"{core.__name__}.{name}"
    new = f"{core.__name__}.{group}.{name}"
    monkeypatch.delitem(sys.modules, old, raising=False)
    monkeypatch.delattr(core, name, raising=False)
    with pytest.warns(DeprecationWarning) as caught:
        alias = import_module(old)
    assert str(caught[0].message) == f"{old} is deprecated. Import {new} instead."
    assert alias is import_module(new)
    assert getattr(core, name) is alias
    assert alias.__spec__.name == new
    del sys.modules[old]
    delattr(core, name)


def test_unknown_core_module():
    with pytest.raises(ModuleNotFoundError, match="openinterpretability.core.unknown"):
        import_module("openinterpretability.core.unknown")
