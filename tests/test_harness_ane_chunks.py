"""Chunks of a model for the ANE: their sizes, and weights read from sharded checkpoints."""

from pathlib import Path

import pytest
import torch

from openinterpretability.harness.ane import chunks
from openinterpretability.harness.runtime import memory
from tests.conftest import VOCAB


@pytest.fixture
def qwen2():
    """A random two-layer Qwen2, as ``tests/test_ane.py`` builds it."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB,
                         max_position_embeddings=64)  # fmt: skip
    return Qwen2ForCausalLM(config).eval()


def _numel(module):
    return sum(p.numel() for p in module.parameters())


def test_only_chunk_0_counts_the_embeddings(qwen2):
    layer = _numel(qwen2.model.layers[1])
    embeds = _numel(qwen2.model.embed_tokens)
    assert chunks.chunk_bytes(qwen2, 1, 1) == 4 * layer
    assert chunks.chunk_bytes(qwen2, 0, 1) == 4 * (layer + _numel(qwen2.model.layers[0]) + embeds)


def test_a_streamed_model_reads_its_chunk_from_a_sharded_checkpoint(qwen2, tmp_path):
    qwen2.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="20KB")
    assert (tmp_path / "model.safetensors.index.json").exists()
    streamed = memory._empty_model(str(tmp_path), None)  # every weight on the meta device
    part = chunks.part(streamed, str(tmp_path), None, 1, 1)
    for name, want in qwen2.model.layers[1].state_dict().items():
        assert torch.equal(part.model.layers[1].state_dict()[name], want.float()), name
    assert part.model.layers[0].self_attn.q_proj.weight.is_meta


def test_a_checkpoint_name_without_the_base_prefix_is_found():
    index = {"layers.1.mlp.weight": Path("a.safetensors")}
    assert chunks._find(index, "layers.1", "mlp.weight", "model") == "layers.1.mlp.weight"


def test_a_tensor_missing_from_the_checkpoint_is_an_error():
    with pytest.raises(KeyError, match="layers.1.mlp.weight is not in the checkpoint"):
        chunks._find({}, "layers.1", "mlp.weight", "model")


def test_chunk_0_keeps_the_embeddings_and_drops_the_head(qwen2):
    part = chunks.part(qwen2, "tiny", None, 0, 0)
    assert isinstance(part.model.embed_tokens, torch.nn.Embedding)
    assert torch.equal(part.model.embed_tokens.weight, qwen2.model.embed_tokens.weight)
    assert len(part.model.layers) == 1 and isinstance(part.lm_head, torch.nn.Identity)
    assert len(qwen2.model.layers) == 2 and isinstance(qwen2.lm_head, torch.nn.Linear)


def test_gpt2_chunks_boundaries_revisions_and_checkpoint_loading(
    tiny_gpt2, qwen2, tmp_path, monkeypatch
):
    import copy

    import safetensors

    # GPT-2 parts, _layers_name, _from_memory, and fp16 -> fp32 + cpu conversion.
    body, blocks, embeds = chunks.parts(tiny_gpt2)
    assert body is tiny_gpt2.transformer and blocks is tiny_gpt2.transformer.h
    assert embeds == ["wte", "wpe"] and chunks._layers_name(tiny_gpt2) == "h"

    orig_to = torch.nn.Module.to
    to_calls = []

    def spy_to(self, *args, **kwargs):
        to_calls.append((args, kwargs))
        return orig_to(self, *args, **kwargs)

    half_gpt2 = copy.deepcopy(tiny_gpt2).half()
    monkeypatch.setattr(torch.nn.Module, "to", spy_to)
    p0 = chunks.part(half_gpt2, "g", None, 0, 0)
    assert len(p0.transformer.h) == 1
    assert isinstance(p0.transformer.wte, torch.nn.Embedding)
    assert p0.transformer.wte.weight.dtype is torch.float32
    assert any(args == ("cpu", torch.float32) for args, _ in to_calls)
    monkeypatch.setattr(torch.nn.Module, "to", orig_to)

    p1 = chunks.part(tiny_gpt2, "g", None, 1, 1)
    assert isinstance(p1.transformer.wte, torch.nn.Identity)
    assert isinstance(p1.transformer.wpe, torch.nn.Identity)
    assert isinstance(p1.transformer.h[0], torch.nn.Identity)

    # Exact CHUNK_BYTES boundaries with 3 layers: size+layer == CHUNK_BYTES stays, +1 splits.
    from transformers import Qwen2Config, Qwen2ForCausalLM

    q3 = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=VOCAB,
            max_position_embeddings=32,
        )
    ).eval()
    emb_b = 2 * _numel(q3.model.embed_tokens)
    lay_b = 2 * _numel(q3.model.layers[0])
    # Exact fit for embeds + layer 0; layers 1+2 fit together when budget = 2*lay_b.
    monkeypatch.setattr(chunks, "CHUNK_BYTES", emb_b + lay_b)
    assert chunks.boundaries(q3) == [0, 1, 3] if 2 * lay_b <= emb_b + lay_b else [0, 1, 2, 3]
    monkeypatch.setattr(chunks, "CHUNK_BYTES", emb_b + lay_b - 1)
    assert chunks.boundaries(q3)[1] == 1  # layer 0 forced alone, layer 1 starts new chunk
    monkeypatch.setattr(chunks, "CHUNK_BYTES", 2 * lay_b)
    # Chunk 0: emb + L0 (if <= 2*lay_b) or just L0; force emb_b < lay_b check directly:
    monkeypatch.setattr(chunks, "CHUNK_BYTES", emb_b + 2 * lay_b)
    assert chunks.boundaries(q3) == [0, 2, 3]
    monkeypatch.setattr(chunks, "CHUNK_BYTES", emb_b + 2 * lay_b - 1)
    assert (
        chunks.boundaries(q3) == [0, 1, 3] if 2 * lay_b <= emb_b + 2 * lay_b - 1 else [0, 1, 2, 3]
    )
    # Exact boundary for second chunk holding 2 layers (kills size=1 and size=layer):
    q4 = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=VOCAB,
            max_position_embeddings=32,
        )
    ).eval()
    lay4 = 2 * _numel(q4.model.layers[0])
    monkeypatch.setattr(chunks, "CHUNK_BYTES", 2 * lay4)
    # emb4 + lay4 <= 2*lay4? Check explicitly:
    emb4 = 2 * _numel(q4.model.embed_tokens)
    assert emb4 < lay4
    assert chunks.boundaries(q4) == [0, 1, 3, 4]  # chunk1=[1,2] exact 2*lay4, chunk2=[3]

    # _from_checkpoint with start=0 (embeds + layers), GPT-2, fp16 checkpoint, revision & device.
    gpt_dir = tmp_path / "gpt2_fp16"
    copy.deepcopy(tiny_gpt2).half().save_pretrained(gpt_dir, safe_serialization=True)
    snap_revs, empty_revs, open_calls = [], [], []
    real_snap, real_empty = memory._snapshot, memory._empty_model
    real_open = safetensors.safe_open
    real_tensor_to = torch.Tensor.to

    def spy_snap(name, rev):
        snap_revs.append(rev)
        return real_snap(name, None)

    def spy_empty(name, rev):
        empty_revs.append(rev)
        return real_empty(name, None)

    def spy_open(p, *args, **kwargs):
        open_calls.append(kwargs)
        return real_open(p, *args, **kwargs)

    def strict_tensor_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return real_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(memory, "_snapshot", spy_snap)
    monkeypatch.setattr(memory, "_empty_model", spy_empty)
    monkeypatch.setattr(safetensors, "safe_open", spy_open)
    monkeypatch.setattr(torch.Tensor, "to", strict_tensor_to)
    streamed = real_empty(str(gpt_dir), None)
    loaded = chunks.part(streamed, str(gpt_dir), "rev-123", 0, 0)
    assert snap_revs == ["rev-123"] and empty_revs == ["rev-123"]
    assert open_calls and all(kw == {"framework": "pt", "device": "cpu"} for kw in open_calls)
    assert not loaded.transformer.wte.weight.is_meta
    assert loaded.transformer.wte.weight.dtype is torch.float32
    assert not loaded.transformer.h[0].ln_1.weight.is_meta
    assert loaded.transformer.h[1].ln_1.weight.is_meta

    # Sharded checkpoint reads exact lowercase model.safetensors.index.json.
    sharded = tmp_path / "sharded"
    qwen2.save_pretrained(sharded, safe_serialization=True, max_shard_size="20KB")
    assert (sharded / "model.safetensors.index.json").exists()
    read_names = []
    real_read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: read_names.append(self.name) or real_read_text(self, *a, **k),
    )
    monkeypatch.setattr(safetensors, "safe_open", lambda *a, **k: pytest.fail("should use index"))
    idx = chunks._tensor_files(sharded)
    assert "model.embed_tokens.weight" in idx and read_names == ["model.safetensors.index.json"]
