"""Loading dictionary weights: a Hub download, and files that lack tensors their reading needs."""

from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from openinterpretability.core.profiles import DictionaryProfile
from openinterpretability.harness import dictionaries
from openinterpretability.harness.dictionaries import load_dictionary

D, N = 4, 3


@pytest.fixture(autouse=True)
def fresh_cache():
    dictionaries._load.cache_clear()
    yield
    dictionaries._load.cache_clear()


def _save(folder: Path) -> str:
    g = torch.Generator().manual_seed(0)
    weights = {"W_enc": torch.randn(D, N, generator=g), "b_enc": torch.zeros(N),
               "W_dec": torch.randn(N, D, generator=g), "b_dec": torch.zeros(D)}  # fmt: skip
    save_file(weights, folder / "sae.safetensors")
    return "sae.safetensors"


def _profile(repo, path, activation, kind="sae"):
    return DictionaryProfile(
        kind=kind, repo=str(repo), path=path, input_site="mlp_out", activation=activation,
        n_features=N, density=0.5, tokens=1,
    )  # fmt: skip


def test_a_file_not_on_disk_is_downloaded_from_the_hub(tmp_path, monkeypatch):
    calls = []

    def download(repo, path, revision=None):
        calls.append((repo, path, revision))
        return str(tmp_path / "cached" / path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    found = dictionaries._fetch("org/sae", "abc123", "layer_3/sae.safetensors")
    assert found == tmp_path / "cached" / "layer_3" / "sae.safetensors"
    assert calls == [("org/sae", "layer_3/sae.safetensors", "abc123")]


def test_a_missing_local_dictionary_raises_without_calling_the_hub(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: calls.append((a, k)))
    missing_dir = tmp_path / "exchange" / "run"
    expected = missing_dir / "layer_8.safetensors"
    with pytest.raises(
        FileNotFoundError,
        match=f"^local dictionary weights {expected} are not present here$",
    ):
        dictionaries._fetch(str(missing_dir), dictionaries.LOCAL_REVISION, "layer_8.safetensors")
    assert calls == []


def test_missing_local_weights_checks_only_local_revisions(tmp_path):
    assert dictionaries.missing_local_weights(None) is None
    hub = _profile("org/sae", "layer_0.safetensors", "relu").model_copy(update={"revision": "abc"})
    assert dictionaries.missing_local_weights(hub) is None
    unpinned = _profile("org/sae", "layer_0.safetensors", "relu")
    assert dictionaries.missing_local_weights(unpinned) is None

    present_file = _save(tmp_path)
    present = _profile(tmp_path, present_file, "relu").model_copy(
        update={"revision": dictionaries.LOCAL_REVISION}
    )
    assert dictionaries.missing_local_weights(present) is None

    absent = _profile(tmp_path, "missing.safetensors", "relu").model_copy(
        update={"revision": dictionaries.LOCAL_REVISION}
    )
    assert dictionaries.missing_local_weights(absent) == tmp_path / "missing.safetensors"


def test_a_jumprelu_dictionary_needs_a_threshold(tmp_path):
    path = _save(tmp_path)
    with pytest.raises(ValueError, match="JumpReLU dictionary without a threshold tensor"):
        load_dictionary(_profile(tmp_path, path, "jumprelu"))


def test_a_causal_importance_dictionary_needs_a_gate(tmp_path):
    path = _save(tmp_path)
    with pytest.raises(ValueError, match="has neither gate"):
        load_dictionary(_profile(tmp_path, path, "causal_importance", kind="spd"))


def test_dictionary_spec_error_lists_known_and_gate_logits_and_1d_importance():
    import re

    known = ", ".join(sorted(dictionaries.DICTIONARIES))
    with pytest.raises(
        ValueError, match=re.escape(f"unknown dictionary 'missing'; known: {known}")
    ):
        dictionaries.dictionary_spec("missing")

    # Non-zero b1, b2, and w2 != 1 catch sign and operator mutations in gate_logits.
    pre = torch.tensor([1.5, -0.5])
    w1 = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    b1 = torch.tensor([[0.4, -0.3], [-0.2, 0.6]])
    w2 = torch.tensor([[3.0, -2.0], [1.5, 2.5]])
    b2 = torch.tensor([0.7, -0.4])
    want = (torch.nn.functional.gelu(pre.unsqueeze(-1) * w1 + b1) * w2).sum(-1) + b2
    torch.testing.assert_close(dictionaries.gate_logits(pre, w1, b1, w2, b2), want)

    # 1D input catches mutating `self.gates if f is None` to `tuple(g[None] for g in self.gates)`.
    d = dictionaries.Dictionary(
        w_enc=torch.ones(D, 2),
        b_enc=torch.zeros(2),
        w_dec=torch.ones(2, D),
        b_dec=torch.zeros(D),
        threshold=None,
        activation="causal_importance",
        subtract_decoder_bias=False,
        gates=(w1, b1, w2, b2),
    )
    assert d.encode(torch.ones(D)).shape == (2,)


def test_run_f_preset_reads_the_down_projections_of_a_local_export():
    """The ``gpt2-spd-split4`` preset reads run F's down projections from exchange/ (#6048)."""
    spec = dictionaries.dictionary_spec("gpt2-spd-split4")
    assert (spec.kind, spec.input_site, spec.activation) == (
        "spd",
        "mlp_hidden",
        "causal_importance",
    )
    assert spec.repo == "exchange/gpt2-spd-both-split4-50k" and spec.layers == tuple(range(12))
    assert spec.file(11) == "layer_11.safetensors"
    profile = dictionaries.spec_profile(spec, 3, n_features=2, density=0.5, tokens=1)
    assert profile.output_site == "mlp_out" and profile.path == "layer_3.safetensors"


def test_layer_gate_logits_adds_output_bias():
    x = torch.tensor([[1.0, -0.5, 0.25]])
    w_in = torch.tensor([[0.5, -0.2], [0.3, 0.4], [-0.1, 0.6]])
    b_in = torch.tensor([0.2, -0.3])
    w_out = torch.tensor([[1.5, -0.5], [0.25, 0.75]])
    b_out = torch.tensor([0.8, -0.6])
    want = torch.nn.functional.gelu(x @ w_in + b_in) @ w_out + b_out
    torch.testing.assert_close(dictionaries.layer_gate_logits(x, w_in, b_in, w_out, b_out), want)


def test_reconstruct_uses_precomputed_acts_when_given():
    d = dictionaries.Dictionary(
        w_enc=torch.eye(2),
        b_enc=torch.zeros(2),
        w_dec=torch.eye(2),
        b_dec=torch.zeros(2),
        threshold=None,
        activation="relu",
        subtract_decoder_bias=False,
    )
    x = torch.tensor([[1.0, 2.0]])
    custom_acts = torch.tensor([[5.0, 6.0]])
    torch.testing.assert_close(d.reconstruct(x, acts=custom_acts), custom_acts)
