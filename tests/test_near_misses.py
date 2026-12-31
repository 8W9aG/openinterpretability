"""Near misses: corpus windows like the top examples that the unit is not strong on (#9208)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openinterpretability.core.analysis.examples import (
    WEAK_BAND_TOP,
    ActivatingExample,
    NearMiss,
    NearMisses,
)
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.crossmodel.concept_map import EMBEDDER
from openinterpretability.harness.explanation_scores import Window
from openinterpretability.scans import near_misses
from openinterpretability.scans.measure_simulate_windows import SIMULATE_WINDOW_TOKENS
from openinterpretability.scans.near_misses import (
    LISTED,
    NEIGHBOURS,
    mine,
    near_miss,
    nearest,
    pick,
    scanned_texts,
    source_documents,
    window_vectors,
    with_near_misses,
)

LINE = ReviewPolicy().activation_threshold
SCALE = 8.0


def _example(text: str, strength: float = SCALE) -> ActivatingExample:
    return ActivatingExample(
        text=text, tokens=[text], activations=[strength], max_activation=strength,
        max_token_index=0,
    )  # fmt: skip


def _miss(text: str) -> NearMiss:
    return NearMiss(example=_example(text), similarity=0.5)


@pytest.fixture
def corpus(monkeypatch):
    """Each document is one window, and ``strengths`` gives the peak of each."""
    made = SimpleNamespace(strengths={}, measured=[], start=0, widths=set())

    def cut_windows(runner, texts, window_tokens):
        made.widths.add(window_tokens)
        return list(texts)

    def measure_windows(runner, texts, unit):
        made.measured.append((runner, list(texts), unit))
        return [Window(t, [t], [made.strengths.get(t, 0.0)], start=made.start) for t in texts]

    monkeypatch.setattr(near_misses, "cut_windows", cut_windows)
    monkeypatch.setattr(near_misses, "measure_windows", measure_windows)
    return made


def test_vectors_are_embedded_once_and_then_read_from_the_cache(tmp_path, monkeypatch, capsys):
    calls = []

    def embed(model_name, texts):
        calls.append((model_name, list(texts)))
        return torch.arange(2.0 * len(texts)).reshape(-1, 2)

    monkeypatch.setattr(near_misses, "embed", embed)
    folder = tmp_path / "a" / "b"
    monkeypatch.setenv(near_misses.ENV, str(folder))
    first = window_vectors(["x", "y"])
    assert capsys.readouterr().err == "Embedding 2 corpus windows (once for each corpus)…\n"
    assert torch.equal(window_vectors(["x", "y"]), first)
    assert calls == [(EMBEDDER, ["x", "y"])]
    assert capsys.readouterr().err == ""
    (stored,) = folder.iterdir()  # no temporary file is left
    assert stored.suffix == ".npy" and np.array_equal(np.load(stored), first.numpy())
    window_vectors(["xy"])  # the same letters, cut at another place
    monkeypatch.setattr(near_misses, "EMBEDDER", "other/encoder")
    window_vectors(["x", "y"])
    assert calls[1:] == [(EMBEDDER, ["xy"]), ("other/encoder", ["x", "y"])]


def test_with_the_cache_off_every_call_embeds(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(near_misses, "embed", lambda *a: calls.append(a) or torch.ones(1, 2))
    monkeypatch.setenv(near_misses.ENV, "off")
    for _ in range(2):
        assert torch.equal(window_vectors(["x"]), torch.ones(1, 2))
    assert calls == [(EMBEDDER, ["x"])] * 2


def test_the_default_cache_folder_is_embeddings(monkeypatch):
    seen = []
    monkeypatch.setattr(near_misses, "cache_root", lambda *a: seen.append(a))
    window_vectors(["x"])
    assert seen == [("OPENINTERPRETABILITY_EMBEDDING_CACHE", "embeddings")]


def test_a_source_document_is_found_when_the_window_cut_a_character():
    examples = [_example("\ufffdb c\ufffd"), _example("z")]
    assert source_documents(examples, ["a b c d", "x", "y z"]) == {0, 2}


def test_nearest_takes_k_windows_of_each_example_and_no_excluded_one():
    similarity = torch.tensor([[0.5, 0.75, 0.25, -torch.inf], [0.0, 0.875, 0.125, -torch.inf]])
    assert nearest(similarity, 1) == [(1, 1, 0.875)]
    assert nearest(similarity, 9) == [(1, 1, 0.875), (0, 0, 0.5), (2, 0, 0.25)]


def test_pick_takes_one_window_for_each_document_and_each_example():
    a, b, c, d = (_miss(t) for t in "abcd")
    found = [(a, 0, 0), (b, 0, 1), (c, 1, 0), (d, 1, 1)]
    assert pick(found) == [a, d]
    assert pick(found, 1) == [a]
    many = [(_miss(str(i)), i, i) for i in range(LISTED + 1)]
    assert pick(many) == [m for m, _, _ in many[:LISTED]]


def test_a_near_miss_peaks_at_a_measured_token():
    window = Window("abc", ["a", "b", "c"], [2.0, 1.0, 2.0], start=1)
    found = near_miss(window, 0.123456)
    assert found.similarity == 0.1235
    ex = found.example
    assert (ex.text, ex.tokens, ex.activations) == ("abc", ["a", "b", "c"], [2.0, 1.0, 2.0])
    assert (ex.max_activation, ex.max_token_index) == (2.0, 2)


def test_mine_sorts_the_windows_by_the_line_and_the_band_top(corpus):
    # Each example has its own letters, so that each list can hold one window for each example.
    examples = [_example("aaaa"), _example("bbbb", 1.0), _example("cccc", 1.0)]
    corpus.strengths = {
        "aaad": LINE * SCALE - 0.001,
        "aade": LINE * SCALE,
        "bbbd": WEAK_BAND_TOP * SCALE,  # strong, so it is in no list
        "bbde": WEAK_BAND_TOP * SCALE - 0.001,
        "cccd": 0.0,
    }
    texts = ["x aaaa x", "bbbb", "cccc", *corpus.strengths]
    found = mine("runner", "unit", examples, texts)
    assert isinstance(found, NearMisses)
    assert {m.example.text for m in found.inactive} == {"aaad", "cccd"}
    assert {m.example.text for m in found.weak} == {"aade", "bbde"}
    assert all(0.5 < m.similarity < 1 for m in found.inactive + found.weak)
    ((runner, measured, unit),) = corpus.measured
    assert (runner, unit) == ("runner", "unit")
    assert set(measured) == set(corpus.strengths)  # no window of a top example's document
    assert corpus.widths == {SIMULATE_WINDOW_TOKENS}


def test_mine_measures_the_nearest_windows_only_and_a_repeated_window_once(corpus):
    texts = ["a" * (i + 1) + "b" * 40 for i in range(NEIGHBOURS + 5)]
    mine("runner", "unit", [_example("a" * 50)], [*texts, texts[-1]])
    ((_, measured, _),) = corpus.measured
    assert measured == texts[:4:-1]


def test_a_repeated_window_keeps_its_first_document(corpus, monkeypatch):
    seen = []
    monkeypatch.setattr(near_misses, "pick", lambda found: seen.extend(found) or [])
    mine("runner", "unit", [_example("aa")], ["ab", "ac", "ab"])
    assert {(miss.example.text, doc) for miss, doc, _ in seen} == {("ab", 0), ("ac", 1)}


def test_mine_leaves_out_a_window_with_no_measured_token(corpus):
    corpus.start = 1  # a first-token floor, and windows of one token
    assert mine("runner", "unit", [_example("aa")], ["ab"]) == NearMisses()


def test_a_corpus_with_no_windows_has_no_near_misses(corpus):
    assert mine("runner", "unit", [_example("aa")], []) == NearMisses()
    assert corpus.measured == []


def test_the_scanned_texts_are_the_scans_sample(tmp_path, toy_runner, capsys):
    from openinterpretability.scans.evidence import ScanRequest, load_texts

    path = tmp_path / "corpus.txt"
    path.write_text("\n".join("abcdefgh"[i % 8] * 10 + str(i) for i in range(30)))
    whole = ScanRequest(model_name="toy", corpus=path, window_tokens=8)
    sampled = ScanRequest(
        model_name="toy", corpus=path, window_tokens=8, max_tokens=60, sample_seed=3
    )
    quiet = [scanned_texts(toy_runner, request) for request in (whole, sampled)]
    assert capsys.readouterr().err == ""  # the scan has printed its sample already
    assert quiet == [load_texts(toy_runner, request).texts for request in (whole, sampled)]
    assert 0 < len(quiet[1]) < len(quiet[0]) == 30


@pytest.fixture
def evidence(monkeypatch):
    """Evidence of a detector claim, whose unit and texts are marks."""
    from openinterpretability.core.schemas import NeuronIdentifier, ScanEvidence

    monkeypatch.setattr(near_misses, "scanned_texts", lambda runner, request: [runner, request])
    ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
    return ScanEvidence(identifier=ident, top_examples=[_example("aa")])


def test_the_evidence_gets_its_near_misses_in_a_timed_stage(evidence, monkeypatch):
    from contextlib import nullcontext

    from openinterpretability.core import costs
    from openinterpretability.harness.units import submission_unit

    stages, calls = [], []
    monkeypatch.setattr(costs, "stage", lambda name: stages.append(name) or nullcontext())
    found = NearMisses(inactive=[_miss("b")])
    monkeypatch.setattr(near_misses, "mine", lambda *args: calls.append(args) or found)
    given = with_near_misses("runner", "request", evidence)
    assert given == evidence.model_copy(update={"near_misses": found})
    unit = submission_unit(evidence)
    assert calls == [("runner", unit, evidence.top_examples, ["runner", "request"])]
    assert stages == ["near_misses"]


def test_an_inverse_claim_gets_none(evidence, monkeypatch):
    monkeypatch.setattr(near_misses, "mine", lambda *args: pytest.fail("mined"))
    inverse = evidence.model_copy(update={"claim": "inverse"})
    assert with_near_misses("runner", "request", inverse) is inverse


def test_without_the_embedder_the_audit_goes_on(evidence, monkeypatch, capsys):
    def offline(*args):
        raise OSError("no network")

    monkeypatch.setattr(near_misses, "mine", offline)
    assert with_near_misses("runner", "request", evidence) is evidence
    assert capsys.readouterr().err == (
        f"warning: no near misses, because {EMBEDDER} did not load: no network\n"
    )
