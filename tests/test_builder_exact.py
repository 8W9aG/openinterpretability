"""Builder helpers that make units, badges, caches and language mixes, at their edges (#6491)."""

from __future__ import annotations

from types import SimpleNamespace

from labinacan.site.palette import badge_text

from openinterpretability.builder.figures import statuses
from openinterpretability.builder.figures.palette import STATUS_HEX, token
from openinterpretability.builder.registry import corpora, users
from openinterpretability.builder.registry.stopped import (
    StoppedNeuron,
    add_stopped,
    explore_focus,
    focus_model_node,
    stopped_unit,
)
from openinterpretability.builder.registry.superpositions import Member, _neuron
from openinterpretability.builder.registry.tree import LayerNode, ModelNode, UnitNode

MODEL = ModelNode(name="org/model", slug="org--model", n_layers=2, href="/m/")


def test_a_stopped_neuron_is_a_unit_of_its_model_layer_and_index():
    assert stopped_unit(MODEL, StoppedNeuron(layer=1, idx=7)) == UnitNode("org/model", 1, 7, "")
    neuron = StoppedNeuron(layer=1, idx=7, href="/n/7/")
    assert stopped_unit(MODEL, neuron) == UnitNode("org/model", 1, 7, "/n/7/")


def test_add_stopped_sets_the_model_name_on_a_created_layer():
    model = ModelNode(name="org/model", slug="org--model", n_layers=1, href="/m/")
    ident = SimpleNamespace(
        kind="mlp_neuron_pole", model_name="org/model", layer=2, neuron_idx=5, pole="positive"
    )
    stop = SimpleNamespace(identifier=ident, proven_dead=False, outcome="dead")
    add_stopped([model], [stop])
    assert len(model.layers) == 1
    assert model.layers[0].model == "org/model" and model.layers[0].layer == 2
    assert model.n_layers == 3 and model.layers[0].stopped[0].outcomes == ["positive dead"]


def test_add_stopped_records_proven_dead_outcome():
    model = ModelNode(name="org/model", slug="org--model", n_layers=1, href="/m/")
    ident = SimpleNamespace(
        kind="mlp_neuron_pole", model_name="org/model", layer=0, neuron_idx=3, pole="negative"
    )
    stop = SimpleNamespace(identifier=ident, proven_dead=True, outcome="dead")
    add_stopped([model], [stop])
    assert model.layers[0].stopped[0].outcomes == ["negative proven dead"]


def test_explore_focus_uses_each_models_total_neurons():
    model = ModelNode(name="org/model", slug="org--model", n_layers=2, mlp_width=10, href="/m/")
    focus = explore_focus([model])
    assert focus["model"] == "org/model"
    assert focus["models"] == {"org/model": {"verified": 0, "dead": 0}}


def test_focus_model_node_selects_only_the_matching_model():
    first = ModelNode(name="org/a", slug="org--a", n_layers=2, mlp_width=10, href="/a/")
    second = ModelNode(name="org/b", slug="org--b", n_layers=4, mlp_width=20, href="/b/")
    assert focus_model_node([first, second], "org/a") is first
    assert focus_model_node([first, second], "org/b") is second
    assert focus_model_node([first, second], None) is None
    assert focus_model_node([first, second], "org/missing") is None
    assert focus_model_node([], "org/a") is None


def test_a_member_with_no_experiment_gets_a_unit_on_its_layer():
    layer = LayerNode(model="org/model", layer=1, href="/l/")
    member = Member(neuron_idx=4, weight=1.0, relative=1.0, href="/n/4/")
    unit = _neuron(MODEL, layer, member)
    assert unit == UnitNode("org/model", 1, 4, "/n/4/") and layer.members == [unit]


def test_a_badge_names_the_status_token_and_its_readable_text():
    status = next(iter(STATUS_HEX))
    assert statuses._badge(status) == f"bg-{token(status)} text-[{badge_text(STATUS_HEX[status])}]"
    assert token(status) in statuses._badge(status)


def test_the_pr_authors_cache_is_a_file_in_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.delenv(users.CACHE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    expected = tmp_path / "openinterpretability" / "pr-authors" / "pr-authors.json"
    assert users._cache_path() == expected


def test_the_language_mix_names_the_model_and_each_languages_count():
    levels = [SimpleNamespace(label="en", count=7), SimpleNamespace(label="fr", count=3)]
    language = SimpleNamespace(labelled_tokens=10, levels=levels)
    submission = SimpleNamespace(
        confounds=SimpleNamespace(labels={corpora.LANGUAGE: language}), provenance=None,
        identifier=SimpleNamespace(model_name="org/model"),
    )  # fmt: skip
    mix = corpora.language_mix(submission)
    assert mix == corpora.LanguageMix("org/model", 10, False,
                                      [corpora.LanguageShare("en", 7, 0.7),
                                       corpora.LanguageShare("fr", 3, 0.3)])  # fmt: skip
