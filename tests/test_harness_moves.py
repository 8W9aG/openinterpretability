"""Compatibility for the harness module split (#15583)."""

import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "name,group",
    [
        ("annotations", "scanning"),
        ("attribution", "patching"),
        ("causal", "patching"),
        ("circuit_measures", "patching"),
        ("confounds", "scanning"),
        ("covariance", "readouts"),
        ("cpu_speed", "runtime"),
        ("crossref", "readouts"),
        ("cuda_devices", "runtime"),
        ("dead", "readouts"),
        ("device_helpers", "runtime"),
        ("device_plan", "runtime"),
        ("device_retry", "runtime"),
        ("devices", "runtime"),
        ("downstream", "patching"),
        ("dreaming", "patching"),
        ("environment", "runtime"),
        ("explanation_scores", "scoring"),
        ("first_position", "scanning"),
        ("float32_floor", "runtime"),
        ("head_clusters", "readouts"),
        ("head_program", "patching"),
        ("head_sisters", "readouts"),
        ("heldout_windows", "scoring"),
        ("importance_sampling", "scoring"),
        ("input_attribution", "patching"),
        ("input_attribution_helpers", "patching"),
        ("jlens", "readouts"),
        ("joint_contrast", "patching"),
        ("judge_scores", "scoring"),
        ("kl_steering", "patching"),
        ("label_spans", "scanning"),
        ("layer_cache", "scanning"),
        ("layer_cache_entry", "scanning"),
        ("layer_major", "runtime"),
        ("lookahead", "readouts"),
        ("manifold", "scoring"),
        ("memory", "runtime"),
        ("memory_helpers", "runtime"),
        ("moe", "runtime"),
        ("n2g", "scanning"),
        ("ov_lens", "readouts"),
        ("patcher", "patching"),
        ("patcher_helpers", "patching"),
        ("patchscope", "patching"),
        ("prepare", "runtime"),
        ("probe_gradients", "scoring"),
        ("probe_scores", "scoring"),
        ("probe_steering", "scoring"),
        ("probing", "scoring"),
        ("probing_scores", "scoring"),
        ("random_init", "runtime"),
        ("relp", "patching"),
        ("rule_baseline", "scoring"),
        ("scan", "scanning"),
        ("scan_backend", "scanning"),
        ("scan_pieces", "scanning"),
        ("scrubbing", "patching"),
        ("sister_math", "readouts"),
        ("sister_pass_helpers", "readouts"),
        ("sister_passes", "readouts"),
        ("sister_reference", "readouts"),
        ("sisters", "readouts"),
        ("specificity", "scoring"),
        ("steering", "patching"),
        ("steering_fluency", "patching"),
        ("token_change", "patching"),
        ("weak_band", "scanning"),
        ("wiring", "readouts"),
        ("wiring_activations", "readouts"),
        ("wiring_helpers", "readouts"),
    ],
)
def test_legacy_harness_import(name, group, monkeypatch):
    harness = import_module("openinterpretability.harness")
    old = f"{harness.__name__}.{name}"
    new = f"{harness.__name__}.{group}.{name}"
    monkeypatch.delitem(sys.modules, old, raising=False)
    monkeypatch.delattr(harness, name, raising=False)
    with pytest.warns(DeprecationWarning) as caught:
        alias = import_module(old)
    assert str(caught[0].message) == f"{old} is deprecated. Import {new} instead."
    assert alias is import_module(new)
    assert getattr(harness, name) is alias
    assert alias.__spec__.name == new
    del sys.modules[old]
    delattr(harness, name)


def test_unknown_harness_module():
    with pytest.raises(ModuleNotFoundError, match="openinterpretability.harness.unknown"):
        import_module("openinterpretability.harness.unknown")
