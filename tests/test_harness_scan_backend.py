import pytest

from openinterpretability.harness.scanning import scan_backend
from openinterpretability.harness.scanning.scan import Piece, TopExamples


def _top(peaks):
    top = TopExamples()
    for doc, peak in enumerate(peaks):
        top.add(Piece(doc, 0, 3, f"doc{doc}"), [1, 2, 3], [0.0, peak, 0.0])
    return top


def test_rescoring_stops_after_its_last_round_even_with_examples_left():
    top = _top([float(1000 - i) for i in range(600)])
    # Each measured piece drops out, so every round the top k holds new pieces.
    measured = scan_backend.rescore(top, lambda texts: [[0.0, -1e3, 0.0] for _ in texts], k=60)
    dropped = sum(v[1] == -1e3 for *_, v in top.candidates)
    assert measured == dropped
    assert measured > (scan_backend.RESCORE_ROUNDS - 1) * 60
    assert measured < len(top.candidates)  # pieces were left when the rounds ran out


def test_a_measure_with_the_wrong_token_count_is_an_error():
    with pytest.raises(ValueError, match="measured 2 tokens of a 3-token piece"):
        scan_backend.rescore(_top([1.0]), lambda texts: [[0.0, 1.0] for _ in texts], k=1)


def test_nothing_to_choose_from_measures_nothing():
    assert scan_backend.chosen([]) == set()
    assert scan_backend.rescore(TopExamples(), lambda texts: [], k=5) == 0


def test_kept_skips_an_overlapping_piece_and_keeps_fewer_than_k_when_short():
    top = TopExamples()
    top.add(Piece(0, 0, 3, "a"), [1, 2, 3], [0.0, 5.0, 0.0])
    top.add(Piece(0, 2, 5, "b"), [3, 4, 5], [0.0, 4.0, 0.0])  # shares token 2 with "a"
    top.add(Piece(1, 0, 3, "c"), [1, 2, 3], [0.0, 3.0, 0.0])
    assert scan_backend.kept(top.candidates, k=10) == {0, 2}


def test_ane_scan_passes_tokenizer_flags_and_handles_missing_attention_mask():
    from types import SimpleNamespace

    import torch

    seen = []

    class Backend:
        name = "ane"

        def __init__(self):
            self.noted = set()
            self.used = False

        def prepare(self, lengths, layer, batch_tokens):
            seen.append((lengths, layer, batch_tokens))

        def chunks(self, runner, pieces, layer, batch_tokens):
            return iter([])

    calls = []

    def tok_with_mask(texts, **kwargs):
        calls.append(kwargs)
        return {
            "input_ids": torch.zeros((2, 3), dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        }

    def tok_no_mask(texts, **kwargs):
        calls.append(kwargs)
        return {"input_ids": torch.zeros((2, 4), dtype=torch.long)}

    pieces = [Piece(0, 0, 2, "aa"), Piece(1, 0, 3, "bbb")]
    backend = Backend()
    runner = SimpleNamespace(
        scan_backend=backend, tokenizer=tok_with_mask, device=torch.device("cpu")
    )
    assert scan_backend.ane_scan(runner, pieces, 2, 128) is backend
    assert calls[-1] == {"return_tensors": "pt", "padding": True}
    assert seen[-1] == ([2, 3], 2, 128)

    runner.tokenizer = tok_no_mask
    assert scan_backend.scan_device(runner, pieces, 3, 256) == "ane"
    assert seen[-1] == ([4, 4], 3, 256)

    list(scan_backend.forward_chunks(runner, pieces, 4, 512))
    assert seen[-1] == ([4, 4], 4, 512)


def test_with_ane_fallback_records_cause_or_exception_message():
    from types import SimpleNamespace

    import torch

    for err, want in (
        (scan_backend.AneError("boom"), "it failed during a scan (boom)"),
        (scan_backend.AneError("outer"), "it failed during a scan (root)"),
    ):
        if want.endswith("(root)"):
            err.__cause__ = RuntimeError("root")
        backend = SimpleNamespace(broken=None)
        runner = SimpleNamespace(scan_backend=backend, device=torch.device("cpu"))
        attempts = [0]

        def run(e=err, a=attempts):
            a[0] += 1
            if a[0] == 1:
                raise e
            return "ok"

        assert scan_backend.with_ane_fallback(runner, run) == "ok"
        assert backend.broken == want


def test_rescore_and_rescore_scan_check_lengths_and_forward_arguments(monkeypatch):
    from types import SimpleNamespace

    import torch

    with pytest.raises(ValueError):
        scan_backend.rescore(_top([1.0, 2.0]), lambda texts: [[0.0, 1.0, 0.0]], k=1)

    prepared = []

    class Backend:
        def prepare(self, lengths, layer, batch_tokens):
            prepared.append((layer, batch_tokens))

    runner = SimpleNamespace(
        scan_backend=Backend(),
        tokenizer=lambda texts, **kw: {"input_ids": torch.zeros((len(texts), 2), dtype=torch.long)},
        device=torch.device("cpu"),
    )
    pieces = [Piece(0, 0, 2, "aa")]
    recorded = []
    monkeypatch.setattr(scan_backend, "_measure", lambda *a: "m")
    monkeypatch.setattr(scan_backend, "rescore", lambda top, m, k: recorded.append((top, m, k)))
    scan_backend.rescore_scan(runner, pieces, 2, 5, ["positive"], ["t0"], [7], 99)
    assert prepared == [(2, 99)]
    assert recorded == [("t0", "m", 7)]
    with pytest.raises(ValueError):
        scan_backend.rescore_scan(runner, pieces, 2, 5, ["positive", "negative"], ["t0"], [7], 99)


def test_measure_uses_default_mask_and_passes_tokens_and_logits_false(monkeypatch):
    import torch

    from openinterpretability.harness.runtime import layer_major

    captured = {}

    def fake_map(runner, fn, parts, *, tokens=0, logits=True):
        captured["tokens"] = tokens
        captured["logits"] = logits
        return [fn(p) for p in parts]

    monkeypatch.setattr(layer_major, "map_layer_major", fake_map)

    class StubRunner:
        def encode(self, texts):
            width = max(len(t) for t in texts)
            return {"input_ids": torch.zeros((len(texts), width), dtype=torch.long)}

        def layer_activations(self, encoded, layers):
            b, s = encoded["input_ids"].shape
            acts = torch.arange(b * s * 2, dtype=torch.float32).reshape(b, s, 2)
            return {layers[0]: acts}

    fn = scan_backend._measure(StubRunner(), 0, 1, "positive")
    out = fn(["abcd", "ef"])
    assert captured["tokens"] == scan_backend.RESCORE_BATCH * 4
    assert captured["logits"] is False
    assert len(out) == 2 and len(out[0]) == 4 and len(out[1]) == 4


def test_chosen_handles_token_zero_short_pieces_and_exact_margin_boundaries():
    # Token-0 peak and 1-token piece among >RESCORE_CAP other candidates.
    top = TopExamples()
    top.add(Piece(0, 0, 3, "tok0"), [1, 2, 3], [100.0, 0.0, 0.0])
    top.add(Piece(1, 0, 1, "one"), [1], [0.0])
    for doc in range(2, 130):
        top.add(Piece(doc, 0, 3, f"d{doc}"), [1, 2, 3], [0.0, 10.0, 0.0])
    picked = scan_backend.chosen(top.candidates)
    assert 0 in picked and 1 not in picked

    # Exact 20th-rank margin boundary: nth is 10 and line is 9.3.
    # Rank 60 (9.35) passes; rank 61 (0.0) does not.
    peaks = [100.0] * 19 + [10.0] * 41 + [9.35, 0.0]
    got = scan_backend.chosen(_top(peaks).candidates)
    assert 60 in got and 61 not in got

    # Rank 60 at exact line == 0.0 is picked by >= (not >).
    zeros = _top([0.0] * 70).candidates
    assert len(scan_backend.chosen(zeros)) == 70

    # Rank 60 (== RESCORE_TOP) below line is NOT picked by rank < RESCORE_TOP.
    assert len(scan_backend.chosen(_top([10.0] * 60 + [0.0, 0.0]).candidates)) == 60


def test_kept_checks_token_zero_token_one_and_skips_one_token_pieces():
    top = TopExamples()
    top.add(Piece(0, 0, 3, "a"), [1, 2, 3], [10.0, 0.0, 0.0])
    top.add(Piece(1, 0, 3, "b"), [1, 2, 3], [0.0, 5.0, 0.0])
    top.add(Piece(2, 0, 1, "c"), [1], [1.0])
    assert scan_backend.kept(top.candidates, k=1) == {0, 1}

    top2 = TopExamples()
    top2.add(Piece(0, 0, 3, "a"), [1, 2, 3], [0.0, 10.0, 0.0])
    top2.add(Piece(1, 0, 3, "b"), [1, 2, 3], [0.0, 0.0, 5.0])
    assert scan_backend.kept(top2.candidates, k=1) == {0}


def test_rescore_restricts_top_to_rescored_candidates_and_keeps_weak_band():
    from types import SimpleNamespace

    from openinterpretability.harness.scanning.weak_band import weak_band_sample

    # 300 pieces tie at the fp16 GELU ceiling (0.170044), which drops to 0.17004 in fp32.
    # Five weak-band pieces sit at 0.05 and are never rescored.
    top = _top([0.170044] * 300 + [0.05] * 5)
    assert top.rescored is None
    measured = scan_backend.rescore(top, lambda texts: [[0.0, 0.17004, 0.0] for _ in texts], k=5)
    assert top.rescored is not None and len(top.rescored) == measured < 300
    tok = SimpleNamespace(decode=lambda ids: f"t{ids[0]}")
    examples = top.top(tok, k=5)
    assert len(examples) == 5
    assert all(ex.max_activation == 0.17004 for ex in examples)
    weak = weak_band_sample(top, tok, examples)
    assert len(weak) == 5 and all(ex.max_activation == 0.05 for ex in weak)
