"""The in-memory dictionary of a superposition (harness/superpositions.py)."""

import random
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.profiles import (
    SuperpositionMember,
    SuperpositionProfile,
    superposition_id,
)
from openinterpretability.core.schemas import SuperpositionIdentifier
from openinterpretability.harness import features, superpositions
from openinterpretability.harness.superpositions import (
    SuperpositionUnit,
    build_dictionary,
    directions,
    scan_superposition,
    superposition_write,
)


def test_a_member_past_the_layers_width_is_an_error():
    members = [SuperpositionMember(neuron_idx=n, weight=w) for n, w in ((3, 2.0), (16, 0.5))]
    profile = SuperpositionProfile(members=members, method="circuit", source="test")
    ident = SuperpositionIdentifier(
        model_name="tiny", layer=1, superposition_id=superposition_id(profile.members)
    )
    runner = SimpleNamespace(mlp_width=lambda layer: 16)
    with pytest.raises(ValueError, match="layer 1 has 16 neurons"):
        build_dictionary(runner, ident, profile)


def test_directions_uses_hex_seed_and_unit_signed_nulls():
    members = [SuperpositionMember(neuron_idx=n, weight=w) for n, w in ((1, 3.0), (4, -1.0))]
    profile = SuperpositionProfile(members=members, method="circuit", source="test")
    ident = SuperpositionIdentifier(model_name="tiny", layer=0, superposition_id="0a1b2c3d4e5f")
    q = directions(ident, profile, width=10)
    rng = random.Random(int("0a1b2c3d4e5f", 16))
    expected_cols = [[(1, 3.0), (4, -1.0)]]
    for _ in range(superpositions.NULLS):
        neurons = rng.sample(range(10), 2)
        shuffled = rng.sample([3.0, 1.0], 2)
        expected_cols.append(
            [(n, w * rng.choice((1, -1))) for n, w in zip(neurons, shuffled, strict=True)]
        )
    want = torch.zeros(10, 1 + superpositions.NULLS)
    for j, col in enumerate(expected_cols):
        for n, w in col:
            want[n, j] = w
    want = want / want.norm(dim=0, keepdim=True)
    torch.testing.assert_close(q, want)


def test_build_dictionary_device_flags_cache_and_helpers(monkeypatch):
    members = [SuperpositionMember(neuron_idx=n, weight=w) for n, w in ((0, 3.0), (2, 4.0))]
    profile = SuperpositionProfile(members=members, method="circuit", source="test")
    ident = SuperpositionIdentifier(model_name="tiny", layer=0, superposition_id="deadbeef0000")

    def make_runner(device, scale):
        return SimpleNamespace(
            device=torch.device(device),
            mlp_width=lambda layer: 6,
            mlp_write_norm=lambda layer: None,
            neuron_write_direction=lambda layer, idx: torch.full((4,), float(scale * (idx + 1))),
        )

    meta_dict = build_dictionary(make_runner("meta", 1.0), ident, profile)
    assert meta_dict.w_enc.device.type == "meta"
    assert meta_dict.b_enc.device.type == "meta"
    assert meta_dict.w_dec.device.type == "meta"
    assert meta_dict.b_dec.device.type == "meta"
    assert meta_dict.activation == "relu"
    assert meta_dict.subtract_decoder_bias is False

    unit = SuperpositionUnit(ident, profile)
    r1, r2 = make_runner("cpu", 1.0), make_runner("cpu", 2.0)
    d1 = unit.dictionary(r1)
    assert unit.dictionary(r1) is d1
    d2 = unit.dictionary(r2)
    assert not torch.equal(d1.w_dec, d2.w_dec)

    write = superposition_write(r1, ident, profile)
    torch.testing.assert_close(write, d1.w_dec[0])

    seen = {}

    def fake_scan_latent(runner, texts, ident_, dictionary, site, make_profile, **options):
        seen["options"] = options
        seen["profile"] = make_profile()
        return "scanned"

    monkeypatch.setattr(features, "scan_latent", fake_scan_latent)
    assert scan_superposition(r1, ["hi"], ident, profile, batch_tokens=32) == "scanned"
    assert seen == {"options": {"batch_tokens": 32}, "profile": profile}
