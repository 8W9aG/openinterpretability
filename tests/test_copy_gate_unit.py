"""The copy gate as a one-latent dictionary (scripts/copy_gate_unit.py, #5462)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from openinterpretability.harness.dictionaries import (
    dictionary_spec,
    load_dictionary,
    spec_profile,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "copy_gate_unit.py"
spec = importlib.util.spec_from_file_location("copy_gate_unit", SCRIPT)
unit = importlib.util.module_from_spec(spec)
sys.modules["copy_gate_unit"] = unit
spec.loader.exec_module(unit)


def test_the_folded_latent_is_the_probe_score_less_the_threshold():
    torch.manual_seed(0)
    w, mean, std = torch.randn(8), torch.randn(8), torch.rand(8) + 0.5
    w_raw, b_raw = unit.fold(w, 0.3, mean, std, 1.2)
    x = torch.randn(5, 8)
    expected = ((x - mean) / std) @ w + 0.3 - 1.2
    assert torch.allclose(x @ w_raw + b_raw, expected, atol=1e-5)


def test_the_written_dictionary_opens_where_the_probe_score_passes_the_threshold(tmp_path):
    torch.manual_seed(1)
    w_raw = torch.randn(6)
    np.savez(tmp_path / "layer_5.npz", **unit.weights(w_raw, -0.5))
    prof = spec_profile(dictionary_spec(unit.PRESET), 5, n_features=1, density=0.0, tokens=1)
    prof = prof.model_copy(update={"repo": str(tmp_path)})
    d = load_dictionary(prof)
    x = torch.randn(20, 6)
    latent = d.feature(x, 0)
    assert torch.equal(latent > 0, x @ w_raw - 0.5 > 0)
    assert torch.allclose(latent, torch.relu(x @ w_raw - 0.5), atol=1e-5)
    assert torch.allclose(d.w_dec[0].norm(), torch.tensor(1.0))


def test_the_preset_reads_the_committed_gate_after_layer_5():
    s = dictionary_spec(unit.PRESET)
    assert (s.kind, s.input_site, s.layers, s.revision) == ("sae", "resid_post", (5,), "local")
    prof = spec_profile(s, 5, n_features=1, density=0.0, tokens=1)
    d = load_dictionary(prof)
    assert d.n_features == 1
    assert d.w_enc.shape == (512, 1)


def test_the_scan_corpus_holds_every_text_once_in_a_seeded_order():
    test = [{"prompt": f"p{i}"} for i in range(5)]
    docs = [f"d{i}" for i in range(5)]
    lines = unit.scan_corpus(test, docs)
    assert lines == unit.scan_corpus(test, docs)
    assert sorted(json.loads(x)["text"] for x in lines) == sorted(
        [*(r["prompt"] for r in test), *docs]
    )
    assert [json.loads(x)["text"] for x in lines] != [r["prompt"] for r in test] + docs


def test_rates_split_recall_and_false_opens():
    assert unit.rates([True, True, False, False], [True, False, True, False]) == {
        "recall": 0.5,
        "right_fpr": 0.5,
    }
