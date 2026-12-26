"""Proposing a circuit by attribution, and reviewing one too big to measure member by member."""

from types import SimpleNamespace

from openinterpretability import circuit_review
from openinterpretability.circuit_review import propose, review
from openinterpretability.core.records import circuit_records as cr
from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import FakeTokenizer

PAIR = cr.PromptPair(clean="abcd", corrupted="xbcd", good="e", bad="f")
TASK = cr.CircuitTask(name="t", description="d", pairs=[PAIR])
BASE = dict(model_name="toy/model", circuit_id="C1", explanation="e",
            submitting_agent_model="external/a")  # fmt: skip


def test_a_proposal_grows_the_cluster_to_its_size(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    cluster = ["models/m/L0/N1.html", "not a member"]
    hypothesis = propose(runner, BASE, TASK, cluster, size=3)
    assert hypothesis.members[0] == "L0/N1" and len(hypothesis.members) == 3
    assert len(set(hypothesis.members)) == 3
    assert hypothesis.cluster_members == sorted(cluster)
    assert hypothesis.task == TASK and hypothesis.circuit_id == "C1"


def test_a_big_circuit_is_reviewed_without_each_members_necessity(tiny_gpt2, monkeypatch):
    monkeypatch.setattr(circuit_review, "MAX_MEMBERS_MEASURED", 1)
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    hypothesis = cr.CircuitHypothesis(members=["L0/N1", "L1/H0"], task=TASK, **BASE)
    probes = cr.CircuitProbes(
        holdouts=[PAIR], reviewer_agent_model="external/b", negative_tasks=[TASK]
    )
    record = review(runner, hypothesis, probes, cr.CircuitPolicy(null_sets=2))
    measures = record.verdict.measures
    assert measures.member_necessities == {} and len(measures.null_necessities) == 2
    assert cr.decide(measures, record.verdict.policy)[0] == record.verdict.status


class _Stub:
    """A runner whose answers come in the order of the calls: clean, corrupted, clean, ..."""

    device = "meta"  # a tensor on it has no data, so the test sees that the input went there

    def __init__(self, answers):
        self.answers = list(answers)  # the character that each call predicts
        self.tokenizer = SimpleNamespace(
            encode=lambda text: [ord(c) for c in text],
            decode=lambda ids: "".join(map(chr, ids)),
        )

    def forward(self, encoded):
        import torch

        ids = encoded["input_ids"]
        assert ids.device.type == "meta"
        out = torch.zeros(1, ids.shape[1], 128)
        out[0, -1, ord(self.answers.pop(0))] = 1.0
        return out


def _task(*pairs):
    return cr.CircuitTask(name="t", description="d", pairs=list(pairs))


def test_check_task_passes_a_task_that_the_model_answers_as_it_says():
    pair = cr.PromptPair(clean="abc", corrupted="abd", good="e", bad="f")
    assert circuit_review.check_task(_Stub("ef"), _task(pair)) == []


def test_check_task_names_each_answer_that_the_model_gets_wrong():
    pair = cr.PromptPair(clean="abc", corrupted="abd", good="e", bad="f")
    faults = circuit_review.check_task(_Stub("gege"), _task(pair, pair))
    assert faults == [
        "pair 1: the model predicts 'g' after the clean prompt, not 'e'",
        "pair 1: the model predicts 'e' after the corrupted prompt, not 'f'",
        "pair 2: the model predicts 'g' after the clean prompt, not 'e'",
        "pair 2: the model predicts 'e' after the corrupted prompt, not 'f'",
    ]


def test_check_task_names_a_pair_of_unequal_length_and_goes_on():
    short = cr.PromptPair(clean="abc", corrupted="ab", good="e", bad="f")
    fine = cr.PromptPair(clean="abc", corrupted="abd", good="e", bad="f")
    faults = circuit_review.check_task(_Stub("gf"), _task(short, fine))
    assert faults == [
        "pair 1: the prompts have 3 and 2 tokens, and must have the same count",
        "pair 2: the model predicts 'g' after the clean prompt, not 'e'",
    ]


def test_check_task_names_a_pair_whose_length_differs_from_the_first():
    first = cr.PromptPair(clean="abc", corrupted="abd", good="e", bad="f")
    longer = cr.PromptPair(clean="abcd", corrupted="abce", good="e", bad="f")
    assert circuit_review.check_task(_Stub("ef"), _task(first, longer)) == [
        "pair 2: the prompts have 4 tokens, and every pair must have 3"
    ]


def test_check_task_names_a_pair_whose_targets_start_with_one_token():
    pair = cr.PromptPair(clean="abc", corrupted="abd", good="ex", bad="ey")
    assert circuit_review.check_task(_Stub(""), _task(pair)) == [
        "pair 1: 'ex' and 'ey' start with the same token"
    ]


def test_the_top_token_is_the_models_answer_as_text():
    assert circuit_review.top_token(_Stub("g"), "abc") == "g"


def test_a_contrast_check_reads_only_the_two_targets():
    class Prefers(_Stub):
        """The top token is always "t". Of "e" and "f", the model prefers the next answer."""

        def forward(self, encoded):
            out = super().forward(encoded)
            out[0, -1, ord("t")] = 2.0
            return out

    pair = cr.PromptPair(clean="abc", corrupted="abd", good="e", bad="f")
    assert circuit_review.pair_faults(Prefers("ef"), pair, contrast=True) == []
    assert len(circuit_review.pair_faults(Prefers("ef"), pair)) == 2
    assert circuit_review.pair_faults(Prefers("fg"), pair, contrast=True) == [
        "the model does not prefer 'e' to 'f' after the clean prompt",
        "the model does not prefer 'f' to 'e' after the corrupted prompt",
    ]
