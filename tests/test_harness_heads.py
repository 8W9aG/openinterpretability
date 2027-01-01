"""Head scans and head patching: the inputs they refuse."""

import pytest
import torch

from openinterpretability.harness.heads import patch_heads, scan_head
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.patcher import metric_change, token_logit_metric
from tests.conftest import FakeTokenizer
from tests.test_head_audit import HEAD

EFFECT = metric_change(token_logit_metric(3))


@pytest.fixture
def runner(tiny_gpt2):
    tiny_gpt2.set_attn_implementation("eager")
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def test_a_scan_needs_a_tokenizer(tiny_gpt2):
    with pytest.raises(ValueError, match="scan_head requires a tokenizer"):
        scan_head(NeuronHookRunner(tiny_gpt2), ["abc"], HEAD)


def test_a_scan_of_an_empty_corpus_is_refused(runner):
    with pytest.raises(ValueError, match="the corpus has no tokens to scan"):
        scan_head(runner, [], HEAD)


def test_patch_heads_takes_one_source_and_one_target(runner):
    two = torch.tensor([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="one source and one target prompt"):
        patch_heads(runner, two, torch.tensor([[1, 2, 3]]), 1, [0], effect=EFFECT)


def test_patch_heads_at_every_position_needs_prompts_of_one_length(runner):
    with pytest.raises(ValueError, match="differ in length; use positions='last'"):
        patch_heads(runner, torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2]]), 1, [0],
                    effect=EFFECT)  # fmt: skip


def test_a_head_scan_keeps_its_weak_band_sample(runner, monkeypatch):
    from openinterpretability.harness import heads

    seen = []

    def sample(top, tokenizer, examples, skip_first):
        seen.append(skip_first)
        return ["weak"]

    monkeypatch.setattr(heads, "weak_band_sample", sample)
    seen_min_count = []
    orig_finalize = heads.ConfoundAccumulator.finalize

    def track_finalize(self, tokenizer, min_count):
        seen_min_count.append(min_count)
        return orig_finalize(self, tokenizer, min_count)

    monkeypatch.setattr(heads.ConfoundAccumulator, "finalize", track_finalize)
    scan = scan_head(runner, ["abcde", "hello"], HEAD, k=2, pattern_sequences=2, pattern_length=6)
    assert scan.weak_examples == ["weak"]
    assert seen == [scan.first_token_floor]
    assert seen_min_count == [3]


def test_mean_output_sums_across_multiple_batches(runner):
    from openinterpretability.harness.heads import _head_patch_hook, _mean_output
    from openinterpretability.harness.scanning.scan import cut_pieces

    pieces = list(cut_pieces(runner.tokenizer, ["abcde", "fghij", "klmno"], None, None))
    single_mean, single_count = _mean_output(runner, pieces, 1, 0, batch_tokens=1000)
    multi_mean, multi_count = _mean_output(runner, pieces, 1, 0, batch_tokens=6)
    assert multi_count == single_count
    assert multi_mean == pytest.approx(single_mean, abs=1e-4)

    # _head_patch_hook overwrites only each row's assigned head slice.
    z_src = torch.tensor([[[10.0, 11.0, 20.0, 21.0]]])
    z_tgt = torch.zeros(2, 1, 4)
    patched = _head_patch_hook(z_src, [0, 1], d=2, span=slice(None))(z_tgt)
    assert patched[0, 0].tolist() == [10.0, 11.0, 0.0, 0.0]
    assert patched[1, 0].tolist() == [0.0, 0.0, 20.0, 21.0]
