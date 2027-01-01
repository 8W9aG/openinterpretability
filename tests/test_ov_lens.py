"""A head's OV circuit read through the vocabulary (harness/ov_lens.py, #5062)."""

import pytest
import torch

from openinterpretability.agents.proposer_profiles import format_head_profile
from openinterpretability.harness.heads import scan_head
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts import ov_lens as ov
from tests.conftest import FakeTokenizer
from tests.test_head_audit import HEAD


@pytest.fixture
def runner(tiny_gpt2):
    tiny_gpt2.set_attn_implementation("eager")
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def test_a_scan_reads_the_heads_ov_circuit_and_maps_its_attended_tokens(runner):
    scan = scan_head(runner, ["abcabc defdef", "ghi ghi jkl"], HEAD, k=3)
    lens = scan.profile.ov_lens
    assert -1.0 <= lens.copying_score <= 1.0 and lens.tokens > 0 and lens.median_rank >= 1
    assert lens.mappings and all(len(m.top) == 5 for m in lens.mappings)
    note = format_head_profile(scan.profile)
    assert "copying score" in note and "attended tokens map to" in note


def test_a_model_whose_attention_weights_are_unknown_gets_no_lens(runner, monkeypatch):
    monkeypatch.setattr(ov, "attention_reads", lambda runner, layer: None)
    assert scan_head(runner, ["abcabc defdef"], HEAD, k=2).profile.ov_lens is None
    with pytest.raises(ValueError) as exc:
        ov.ov_circuit(runner, 0, 0)
    assert str(exc.value) == "this model's attention weights aren't supported"


def test_the_unembedding_carries_the_final_layernorm(runner):
    unembed = ov.unembedding(runner)
    assert torch.allclose(unembed.mean(-1), torch.zeros(unembed.shape[0]), atol=1e-5)


def test_a_circuit_with_no_eigenvalues_scores_zero():
    assert ov.copying_score(torch.eye(2), torch.zeros(2, 2), torch.eye(2)) == 0.0
    rot = torch.tensor([[1.0, -1.0], [1.0, 1.0]])
    assert ov.copying_score(torch.eye(2), rot, torch.eye(2)) == round(1.0 / (2.0**0.5), 6)


def test_own_ranks_across_multiple_chunks(monkeypatch):
    monkeypatch.setattr(ov, "CHUNK", 2)
    eye = torch.eye(5)
    assert ov.own_ranks(eye, eye, eye, torch.arange(5)).tolist() == [1, 1, 1, 1, 1]
    assert ov.own_ranks(eye, -eye, eye, torch.arange(5)).tolist() == [5, 5, 5, 5, 5]


def test_a_profile_without_a_lens_adds_no_note(runner):
    profile = scan_head(runner, ["abcabc defdef"], HEAD, k=2).profile
    assert "OV circuit" not in format_head_profile(profile.model_copy(update={"ov_lens": None}))


def test_with_no_final_norm_the_unembedding_is_the_output_weights(runner, monkeypatch):
    monkeypatch.setattr(runner, "final_norm", lambda: None)
    weights = runner.model.get_output_embeddings().weight.detach().float()
    assert torch.equal(ov.unembedding(runner), weights)


def test_a_norm_with_a_gain_but_no_centring_only_scales(runner, monkeypatch):
    norm = torch.nn.RMSNorm(runner.model.config.n_embd)
    with torch.no_grad():
        norm.weight.copy_(
            torch.arange(1, runner.model.config.n_embd + 1, dtype=torch.float32) * 0.5
        )
    monkeypatch.setattr(runner, "final_norm", lambda: norm)
    weights = runner.model.get_output_embeddings().weight.detach().float()
    assert torch.allclose(ov.unembedding(runner), weights * norm.weight.detach())


def test_the_note_lists_each_mapping_split_by_semicolons():
    from openinterpretability.agents.proposer_profiles import format_ov_lens
    from openinterpretability.core.profiles import HeadProfile, OVLens, OVMapping

    maps = [OVMapping(token="a", top=["b"]), OVMapping(token="c", top=["d", "e"])]
    lens = OVLens(copying_score=0.5, copy_share=0.1, suppression_share=0.0, median_rank=3,
                  tokens=10, seed=0, k=10, mappings=maps)  # fmt: skip
    profile = HeadProfile(mean_output=[0.0], mean_tokens=1, previous_token_score=0.0,
                          duplicate_token_score=0.0, induction_score=0.0, pattern_sequences=1,
                          pattern_length=2, pattern_seed=0, ov_lens=lens)  # fmt: skip
    assert "map to: 'a' -> 'b'; 'c' -> 'd', 'e'." in format_ov_lens(profile)
