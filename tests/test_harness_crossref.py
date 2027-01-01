"""Dictionary cross-reference: which latents read, normalised writes, and wide layers."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.readouts import crossref
from openinterpretability.harness.readouts.crossref import (
    _align,
    align_layer,
    latent_reads,
    latent_writes,
)
from tests.test_crossref import N_FEATURES, _spec, gpt2_runner  # noqa: F401  (fixture)


def test_a_normalised_mlp_output_has_no_comparable_latent_write():
    runner = SimpleNamespace(mlp_write=lambda layer: "norm", down_proj=lambda layer: "proj")
    with pytest.raises(ArchitectureNotSupportedError) as exc:
        latent_writes(runner, 0, SimpleNamespace(w_dec=torch.zeros(2, 2)))
    assert str(exc.value) == (
        "the MLP's output is normalised before the residual stream, so a neuron's write "
        "and a latent's are not in the same space"
    )


def test_a_residual_mid_dictionary_reads_with_its_encoder_as_it_is():
    w_enc = torch.randn(4, 3)
    spec = SimpleNamespace(input_site="resid_mid")
    read = latent_reads(None, spec, 0, SimpleNamespace(w_enc=w_enc))
    torch.testing.assert_close(read, w_enc.T)


def test_a_dictionary_on_the_mlp_output_has_only_a_write_side(
    tmp_path,
    monkeypatch,
    gpt2_runner,  # noqa: F811
):
    torch.manual_seed(5)
    w_enc, w_dec = torch.randn(32, N_FEATURES), torch.randn(N_FEATURES, 32)
    spec = _spec(tmp_path, monkeypatch, "out-sae", "tiny-gpt2", "mlp_out", w_enc, w_dec)
    assert latent_reads(gpt2_runner, spec, 1, SimpleNamespace(w_enc=w_enc)) is None
    write, read = align_layer(gpt2_runner, spec, 1, [(3, "positive")], k=2)[(3, "positive")]
    assert read is None and len(write.matches) == 2


def test_a_pole_past_the_first_chunk_is_matched_in_its_own_chunk():
    g = torch.Generator().manual_seed(0)
    width = crossref.CHUNK + 20
    rows = torch.randn(width, 8, generator=g)
    latents = crossref._unit(torch.randn(10, 8, generator=g))
    found, _ = _align({"out": rows}, latents, [(width - 1, "positive")], k=3)
    cos = crossref._unit(rows[width - 1 : width]) @ latents.T
    expected = cos[0].topk(3).indices.tolist()
    assert [m.feature_idx for m in found[(width - 1, "positive")]] == expected


def test_latent_reads_null_orientation_align_chunks_and_layer_defaults(
    tmp_path,
    monkeypatch,
    gpt2_runner,  # noqa: F811
):
    # latent_reads gain flag on mlp_in vs mlp_in_normalized with non-unit LayerNorm weight.
    ln = torch.nn.LayerNorm(4)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([2.0, 3.0, 4.0, 5.0]))
    runner_ln = SimpleNamespace(mlp_norm=lambda layer: ln)
    w_enc = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    d_fake = SimpleNamespace(w_enc=w_enc)
    r_in = latent_reads(runner_ln, SimpleNamespace(input_site="mlp_in"), 0, d_fake)
    r_norm = latent_reads(runner_ln, SimpleNamespace(input_site="mlp_in_normalized"), 0, d_fake)
    torch.testing.assert_close(r_in, crossref._fold(ln, w_enc.T.float(), gain=True))
    torch.testing.assert_close(r_norm, crossref._fold(ln, w_enc.T.float(), gain=False))
    assert not torch.allclose(r_in, r_norm)

    # orientation exact negative value.
    assert crossref.orientation("up", "negative") == -1.0

    # _null exact deterministic value with LayerNorm centring and device cast.
    latents = crossref._unit(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0]]))
    seen_to = []
    real_randn = torch.randn

    class SpyRandn:
        def __init__(self, t):
            self._t = t

        def to(self, dev):
            seen_to.append(dev)
            return self._t.to(dev)

    monkeypatch.setattr(crossref.torch, "randn", lambda *a, **kw: SpyRandn(real_randn(*a, **kw)))
    got_null = crossref._null(runner_ln, 2, latents, "write")
    assert seen_to == [latents.device]
    monkeypatch.undo()
    g = torch.Generator().manual_seed(crossref._seed("write 2"))
    r = torch.randn(crossref.CHANCE_DRAWS, 4, generator=g)
    r = r - r.mean(1, keepdim=True)
    want_null = float((crossref._unit(r) @ latents.T).amax(1).quantile(0.99))
    assert got_null == pytest.approx(want_null, rel=1e-6)

    # _align across multiple small chunks & asymmetric negative/positive channels.
    monkeypatch.setattr(crossref, "CHUNK", 2)
    rows = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ]
    )
    lat2 = crossref._unit(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
    unit_calls = []
    real_unit = crossref._unit
    monkeypatch.setattr(crossref, "_unit", lambda x: unit_calls.append(x.shape[0]) or real_unit(x))
    found, best = _align(
        {"out": rows}, lat2, [(0, "positive"), (2, "negative"), (4, "positive")], k=2
    )
    assert unit_calls == [2, 2, 1]
    assert found[(0, "positive")][0].feature_idx == 0
    assert found[(2, "negative")][0].feature_idx == 1
    assert found[(4, "positive")][0].cosine > 0.5
    assert best["positive"][1].item() == pytest.approx(0.0, abs=1e-6)
    assert best["negative"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert best["negative"][1].item() == pytest.approx(1.0, abs=1e-6)

    # Multi-channel maximum and negative reach (kills channel_idx == 0 mutations).
    lat_one = crossref._unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    rows_g = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    rows_u = torch.tensor([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    _, best_multi = _align({"gate": rows_g, "up": rows_u}, lat_one, [(0, "positive")], k=1)
    assert best_multi["positive"][0].item() == pytest.approx(1.0, abs=1e-6)
    assert best_multi["positive"][1].item() == pytest.approx(-1.0, abs=1e-6)
    assert best_multi["negative"][0].item() == pytest.approx(1.0, abs=1e-6)
    monkeypatch.undo()

    # align_layer default k=5, load_spec device arg, _null names, and device casts.
    torch.manual_seed(7)
    w_enc_g, w_dec_g = torch.randn(32, N_FEATURES), torch.randn(N_FEATURES, 32)
    spec = _spec(tmp_path, monkeypatch, "tc", "tiny-gpt2", "mlp_in", w_enc_g, w_dec_g)
    seen_load = []
    real_load = crossref.load_spec

    def spy_load(s, layer, device=None):
        seen_load.append(device)
        return real_load(s, layer, device)

    seen_null_names = []
    real_null = crossref._null

    def spy_null(runner, layer, lat, name):
        seen_null_names.append(name)
        return real_null(runner, layer, lat, name)

    seen_devices = []
    real_matrix = crossref._matrix
    real_mlp_reads = crossref.mlp_reads

    class SpyMat:
        def __init__(self, t):
            self._t = t

        @property
        def T(self):
            return SpyMat(self._t.T)

        def to(self, dev):
            seen_devices.append(dev)
            return self._t.to(dev)

    monkeypatch.setattr(crossref, "load_spec", spy_load)
    monkeypatch.setattr(crossref, "_null", spy_null)
    monkeypatch.setattr(crossref, "_matrix", lambda m: SpyMat(real_matrix(m)))
    monkeypatch.setattr(
        crossref,
        "mlp_reads",
        lambda r, layer: {c: SpyMat(t) for c, t in real_mlp_reads(r, layer).items()},
    )
    write, read = align_layer(gpt2_runner, spec, 1, [(0, "positive")])[(0, "positive")]
    assert len(write.matches) == 5 and read is not None and len(read.matches) == 5
    assert seen_load == [gpt2_runner.device]
    assert seen_null_names == ["write", "read"]
    assert seen_devices and all(d == gpt2_runner.device for d in seen_devices)
