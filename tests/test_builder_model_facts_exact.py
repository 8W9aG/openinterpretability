"""Exact tests for builder/model_facts.py, to kill its surviving mutants (#6491).

No test loads a model or reads the network. The config reader and the parameter count are stubbed.
"""

from __future__ import annotations

import pytest

from openinterpretability.builder import model_facts
from openinterpretability.builder.model_facts import (
    ModelFacts,
    facts_from_config,
    load_model_facts,
)


@pytest.fixture
def counted(monkeypatch):
    """Stub the parameter count, and record each config it gets."""
    seen = []

    def count(config):
        seen.append(config)
        return 7

    monkeypatch.setattr(model_facts, "parameter_count", count)
    return seen


def test_facts_from_config_reads_hidden_act(counted):
    """``hidden_act`` gives the activation, and the count gets the same config."""
    config = {"num_hidden_layers": 3, "intermediate_size": 64, "hidden_act": "silu"}
    assert facts_from_config(config) == ModelFacts(7, 3, 64, "silu")
    assert counted == [config]


def test_facts_from_config_falls_back_to_activation_function(counted):
    """With no ``hidden_act``, ``activation_function`` gives the activation."""
    config = {"n_layer": 2, "n_embd": 4, "activation_function": "gelu_new"}
    assert facts_from_config(config) == ModelFacts(7, 2, 16, "gelu_new")


def test_facts_from_config_prefers_hidden_act(counted):
    """When both keys are set, ``hidden_act`` wins."""
    config = {"n_layer": 2, "n_inner": 8, "hidden_act": "relu", "activation_function": "gelu"}
    assert facts_from_config(config).activation == "relu"


def test_facts_from_config_drops_a_non_string_activation(counted):
    """An activation that is not a string becomes None."""
    config = {"n_layer": 2, "n_inner": 8, "hidden_act": {"name": "gelu"}}
    assert facts_from_config(config) == ModelFacts(7, 2, 8, None)


def test_facts_from_config_without_dims_or_activation(counted):
    """A config with no dims and no activation gives None for each."""
    assert facts_from_config({}) == ModelFacts(7, None, None, None)


def test_load_model_facts_keeps_readable_configs_in_order(monkeypatch, counted):
    """Each readable config gives an entry; an unreadable one is left out."""
    calls = []
    configs = {"a": {"n_layer": 1, "n_inner": 2, "hidden_act": "relu"},
               "c": {"n_layer": 5, "n_inner": 6}}  # fmt: skip

    def config(model, download):
        calls.append((model, download))
        return configs.get(model)

    monkeypatch.setattr(model_facts, "model_config", config)
    facts = load_model_facts(["a", "b", "c"])
    assert facts == {"a": ModelFacts(7, 1, 2, "relu"), "c": ModelFacts(7, 5, 6, None)}
    assert list(facts) == ["a", "c"]
    assert calls == [("a", True), ("b", True), ("c", True)]


def test_load_model_facts_passes_download_false(monkeypatch, counted):
    """``download=False`` reaches the config reader."""
    calls = []

    def config(model, download):
        calls.append((model, download))
        return {"n_layer": 1, "n_inner": 2}

    monkeypatch.setattr(model_facts, "model_config", config)
    assert load_model_facts(["m"], download=False) == {"m": ModelFacts(7, 1, 2, None)}
    assert calls == [("m", False)]


def test_load_model_facts_of_no_models(monkeypatch):
    """No models give an empty dict, not None."""
    monkeypatch.setattr(model_facts, "model_config", lambda model, download: None)
    assert load_model_facts([]) == {}
    assert load_model_facts(["x"]) == {}
