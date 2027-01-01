"""Unit tests for #8214 lenses and input_attribution optimizations."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from openinterpretability import evidence_lenses
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import input_attribution as ia
from openinterpretability.harness.readouts import jlens
from tests.conftest import N_LAYERS, FakeTokenizer
from tests.test_input_attribution import TEXT, example, peak_pole


def test_evidence_lenses_caps_prompts_and_window_tokens(monkeypatch):
    """read_lenses caps corpus slice to LENS_PROMPTS and window to LENS_MAX_TOKENS."""
    from openinterpretability.harness.scanning import scan

    seen = []
    monkeypatch.setattr(
        scan,
        "cut_pieces",
        lambda tok, texts, window, stride: (
            seen.append((len(texts), window, stride)) or [SimpleNamespace(text="t", start=0)]
        ),
    )
    monkeypatch.setattr(jlens, "vocabulary_lens", lambda *a: "lens")
    monkeypatch.setattr(ia, "input_attribution", lambda *a, **k: "attr")

    runner = SimpleNamespace(tokenizer="tok", device="cpu")
    corpus = SimpleNamespace(texts=[f"doc {i}" for i in range(100)], stride=64)
    sc = SimpleNamespace(examples=[], first_token_floor=False)
    ident = SimpleNamespace(kind="mlp_neuron_pole", layer=1, neuron_idx=2, pole="positive")

    # window_tokens=None caps at LENS_MAX_TOKENS (256); 512/1024 cap at 256; 128 stays 128.
    for win_in, win_want in ((None, 256), (1024, 256), (512, 256), (128, 128)):
        req = SimpleNamespace(unit="neuron", window_tokens=win_in)
        assert evidence_lenses.read_lenses(runner, req, ident, None, corpus, sc) == ("lens", "attr")
        assert seen[-1] == (evidence_lenses.LENS_PROMPTS, win_want, win_want)


def test_evidence_lenses_accepts_large_window_and_stride_with_real_cut_pieces(monkeypatch):
    """Regression for #8261: --window-tokens 1024 (stride 512) must not fail in cut_pieces."""
    seen_texts = []
    monkeypatch.setattr(
        jlens, "vocabulary_lens", lambda r, texts, *a: seen_texts.append(texts) or "lens"
    )
    monkeypatch.setattr(ia, "input_attribution", lambda *a, **k: "attr")

    tok = FakeTokenizer()
    runner = SimpleNamespace(tokenizer=tok, device="cpu")
    corpus = SimpleNamespace(texts=["a" * 600, "b" * 300], stride=512)
    sc = SimpleNamespace(examples=[], first_token_floor=False)
    ident = SimpleNamespace(kind="mlp_neuron_pole", layer=0, neuron_idx=1, pole="positive")
    req = SimpleNamespace(unit="neuron", window_tokens=1024)

    assert evidence_lenses.read_lenses(runner, req, ident, None, corpus, sc) == ("lens", "attr")
    assert len(seen_texts) == 1
    assert [len(t) for t in seen_texts[0]] == [evidence_lenses.LENS_MAX_TOKENS] * 2


def test_jlens_prefix_sharing_cache_cleaning_sorting_and_fallback(toy_model, monkeypatch):
    """Jlens cleans caches, replays suffix blocks, sorts prompts, and falls back when needed."""
    # _clear_cache and _clean_block_inputs strip positional/keyword caches and disable use_cache.
    cache_obj = SimpleNamespace(get_seq_length=lambda: 5)
    assert jlens._clear_cache(cache_obj) is None
    assert jlens._clear_cache("keep") == "keep"
    tail, clean_kw = jlens._clean_block_inputs(
        ("h0", cache_obj, "mask"),
        {
            "past_key_values": cache_obj,
            "past_key_value": "old",
            "layer_past": "old2",
            "use_cache": True,
            "extra_cache": cache_obj,
            "pos": "ok",
        },
    )
    assert tail == (None, "mask")
    assert clean_kw == {
        "past_key_values": None,
        "past_key_value": None,
        "layer_past": None,
        "use_cache": False,
        "extra_cache": None,
        "pos": "ok",
    }

    # _replay_suffix handles both positional and keyword hidden_states and tuple/tensor outputs.
    seen_calls = []

    def blk_tuple(x, tag, **kw):
        seen_calls.append(("pos", tag, dict(kw)))
        return (x * 2.0, "meta")

    def blk_kw(*, hidden_states, scale):
        seen_calls.append(("kw", scale))
        return hidden_states + scale

    h0 = torch.ones(1, 2, 4, dtype=torch.float32)
    shift = torch.full((4,), 0.5, dtype=torch.float32)
    out_pos = jlens._replay_suffix([blk_tuple], h0, shift, ("t1",), {"k": 1})
    torch.testing.assert_close(out_pos, (h0 + shift) * 2.0)
    assert seen_calls[0] == ("pos", "t1", {"k": 1})

    out_kw = jlens._replay_suffix(
        [blk_kw], h0, shift, (), {"hidden_states": torch.zeros_like(h0), "scale": 3.0}
    )
    torch.testing.assert_close(out_kw, h0 + shift + 3.0)
    assert seen_calls[1] == ("kw", 3.0)

    # _can_share_prefix is False for streamed models or blocks with post_feedforward_layernorm.
    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    assert jlens._can_share_prefix(runner, 0) is True
    monkeypatch.setattr(jlens, "is_streamed", lambda _m: True)
    assert jlens._can_share_prefix(runner, 0) is False
    monkeypatch.setattr(jlens, "is_streamed", lambda _m: False)
    toy_model.model.layers[0].post_feedforward_layernorm = torch.nn.Identity()
    assert jlens._can_share_prefix(runner, 0) is False

    # Fallback path (_final_residual) still matches exact transport when prefix sharing is off.
    direction = runner.neuron_output_direction(0, 3)
    ids = torch.tensor([[1, 5, 7, 2, 9]])
    fallback_vec = jlens.transported_direction(runner, ids, 0, direction)
    del toy_model.model.layers[0].post_feedforward_layernorm
    shared_vec = jlens.transported_direction(runner, ids, 0, direction)
    torch.testing.assert_close(fallback_vec, shared_vec, atol=1e-5, rtol=1e-4)

    # Last layer uses closed form without running _suffix_delta or _final_residual.
    def fail(*_a, **_kw):
        raise AssertionError("last layer should use closed form")

    monkeypatch.setattr(jlens, "_suffix_delta", fail)
    monkeypatch.setattr(jlens, "_final_residual", fail)
    last_dir = runner.neuron_output_direction(N_LAYERS - 1, 3)
    got_last = jlens.transported_direction(runner, ids, N_LAYERS - 1, last_dir)
    torch.testing.assert_close(got_last, last_dir * 2 / (ids.shape[1] + 1), atol=1e-5, rtol=1e-4)

    # String prompts are sorted by length before batching.
    batches_seen = []
    orig_encode = runner.encode

    def spy_encode(batch):
        batches_seen.append(list(batch))
        return orig_encode(batch)

    monkeypatch.setattr(runner, "encode", spy_encode)
    jlens.transported_direction(
        runner, ["zzzzzz", "a", "bbb", "cc"], N_LAYERS - 1, last_dir, batch_size=2
    )
    assert batches_seen == [["a", "cc"], ["bbb", "zzzzzz"]]


def test_input_attribution_autocast_nested_trapezoid_and_context_cap(tiny_gpt2, monkeypatch):
    """_autocast gates GPU/MPS fp16; nested trapezoid reuses grids; _peak_gap caps long texts."""
    # _autocast enables float16 only on non-streamed mps/cuda float32 models.
    cpu_r = SimpleNamespace(device=torch.device("cpu"), model=SimpleNamespace(dtype=torch.float32))
    assert isinstance(ia._autocast(cpu_r), nullcontext)

    mps_fp32 = SimpleNamespace(
        device=torch.device("mps"), model=SimpleNamespace(dtype=torch.float32)
    )
    cuda_fp32 = SimpleNamespace(
        device=torch.device("cuda"), model=SimpleNamespace(dtype=torch.float32)
    )
    mps_bf16 = SimpleNamespace(
        device=torch.device("mps"), model=SimpleNamespace(dtype=torch.bfloat16)
    )
    monkeypatch.setattr(ia, "is_streamed", lambda _m: False)
    ac_mps = ia._autocast(mps_fp32)
    assert isinstance(ac_mps, torch.autocast)
    assert ac_mps.device == "mps" and ac_mps.fast_dtype == torch.float16
    ac_cuda = ia._autocast(cuda_fp32)
    assert isinstance(ac_cuda, torch.autocast)
    assert ac_cuda.device == "cuda" and ac_cuda.fast_dtype == torch.float16
    assert isinstance(ia._autocast(mps_bf16), nullcontext)

    monkeypatch.setattr(ia, "is_streamed", lambda _m: True)
    assert isinstance(ia._autocast(mps_fp32), nullcontext)
    monkeypatch.setattr(ia, "is_streamed", lambda _m: False)

    # Nested trapezoidal refinement starts at steps=1 (interior zeros) and adds only odd fractions.
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    pole = peak_pole(runner, 1, 7)
    baseline = tiny_gpt2.get_input_embeddings().weight[0].detach()
    ex = next(
        e
        for t in (TEXT, "hgfedcba", "aabbccdd")
        if ia._peak_gap(
            runner, (e := example(runner, t, 1, 7, pole)), (1, 7, pole), baseline, False
        )[3]
        > 1e-6
    )
    seen_alphas = []
    real_ig = ia.integrated_gradients

    def spy_ig(*a, alphas=None, **kw):
        if alphas is not None:
            seen_alphas.append([round(float(x), 4) for x in alphas.tolist()])
        return real_ig(*a, alphas=alphas, **kw)

    monkeypatch.setattr(ia, "integrated_gradients", spy_ig)
    res = ia.input_attribution(runner, [ex], 1, 7, pole, steps=1, max_steps=4, tolerance=1e-9)
    assert res.examples[0].steps == 4
    assert seen_alphas == [[0.0, 1.0], [0.5], [0.25, 0.75]]

    # Nested refinement from steps=2 evaluates [0, 1], [0.5], then only [0.25, 0.75] on doubling.
    seen_alphas.clear()
    res2 = ia.input_attribution(runner, [ex], 1, 7, pole, steps=2, max_steps=4, tolerance=1e-9)
    assert res2.examples[0].steps == 4
    assert seen_alphas == [[0.0, 1.0], [0.5], [0.25, 0.75]]

    # _peak_gap preserves token 0 (attention sink) and trailing window when peak >= cap.
    long_text = "a" * 8 + "hgfedcba"
    long_ex = example(runner, long_text, 1, 7, pole)
    full_ids = runner.encode(long_text)["input_ids"][:1]
    with torch.no_grad():
        raw_vals = ia._pole_values(runner, full_ids, 1, 7, pole, lambda _o: None)[0]
        raw_peak = 1 + int(raw_vals[1:].argmax())
    cap = max(3, raw_peak)  # guarantees raw_peak + 1 > cap
    monkeypatch.setattr(ia, "MAX_ATTRIBUTION_TOKENS", cap)
    capped_ids, capped_vals, capped_peak, _ = ia._peak_gap(
        runner, long_ex, (1, 7, pole), baseline, True
    )
    assert capped_ids.shape == (1, cap)
    assert capped_peak == cap - 1 and len(capped_vals) == cap
    assert int(capped_ids[0, 0]) == int(full_ids[0, 0])
    assert capped_ids[0, 1:].tolist() == full_ids[0, raw_peak - (cap - 2) : raw_peak + 1].tolist()
