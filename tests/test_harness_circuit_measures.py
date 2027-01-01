"""Circuit measures: refused tasks and growing a member set."""

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import circuit_measures as cm
from tests.conftest import FakeTokenizer


def test_a_pair_of_different_lengths_is_refused():
    with pytest.raises(ValueError, match="different token counts"):
        cm.PairTask([[1, 2, 3]], [[1, 2]], good=[3], bad=[4])


def test_pair_task_metric_reads_last_position_and_moves_targets_to_logits_device():
    task = cm.PairTask([[1, 2]], [[3, 2]], good=[1], bad=[0])
    logits = torch.tensor([[[10.0, 0.0, 0.0], [1.0, 4.0, 0.0]]])
    assert task.metric(logits).tolist() == pytest.approx([3.0])

    seen: list[object] = []

    class _RecordingIndex:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._tensor = tensor

        def to(self, device):
            seen.append(device)
            return self._tensor.to(device)

    task.good = _RecordingIndex(task.good)
    task.bad = _RecordingIndex(task.bad)
    assert task.metric(logits).tolist() == pytest.approx([3.0])
    assert seen == [logits.device, logits.device]


def test_attribution_is_zero_when_clean_and_corrupted_prompts_match(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    scores = cm.attribution(runner, cm.PairTask(prompts, prompts, good=[3, 7], bad=[13, 14]))
    assert scores
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in scores.values())


def test_a_task_whose_metric_never_moves_is_refused(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    # The same target on both sides makes the metric 0 under every ablation.
    task = cm.PairTask([[1, 2, 3, 4]], [[9, 2, 3, 4]], good=[5], bad=[5])
    means = cm.task_means(runner, task)
    with pytest.raises(ValueError, match="doesn't change when every unit is ablated"):
        cm.measures(runner, task, means, [cm.Member("N", 0, 1)])


def test_grow_takes_every_score_when_there_are_too_few_and_skips_the_seed():
    a, b = cm.Member("N", 0, 1), cm.Member("H", 1, 0)
    grown = cm.grow([a], {a: 5.0, b: -1.0}, size=10)
    assert grown == [a, b]
