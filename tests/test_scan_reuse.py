"""The checks that decide whether an audit reuses a record's scan (#7392)."""

from types import SimpleNamespace

import pytest

from openinterpretability import __version__, scan_reuse
from openinterpretability.audit_options import DEFAULT_TOP_K
from openinterpretability.core.schemas import ExperimentProvenance, NeuronIdentifier
from openinterpretability.evidence import ScanRequest, read_corpus

UNIT = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(scan_reuse, "_revision", lambda runner: runner.model_revision)
    corpus = tmp_path / "c.txt"
    corpus.write_text("one\ntwo\n")
    prov = ExperimentProvenance(
        model_revision="rev", dtype="float32", corpus="c.txt", corpus_sha256=read_corpus(corpus)[2],
        n_snippets=2, tokens_scanned=6, selection="manual", harness_version=__version__,
    )  # fmt: skip
    submission = SimpleNamespace(
        provenance=prov, identifier=UNIT, claim="detector", top_examples=[0] * DEFAULT_TOP_K
    )
    request = ScanRequest(
        model_name="toy", layer=1, neuron=2, pole="positive", corpus=corpus, dtype="float32"
    )
    runner = SimpleNamespace(model_revision="rev")
    return SimpleNamespace(submission=submission, request=request, runner=runner, prov=prov)


def differs(case, **changes):
    request = ScanRequest(**{**case.request.__dict__, **changes})
    return scan_reuse._difference(case.submission, request, case.runner)


def test_the_same_scan_has_no_difference(case):
    assert differs(case) is None


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"inverse": True}, "the claim differs (record 'detector', this scan 'inverse')"),
        ({"dtype": "bfloat16"}, "the dtype differs (record 'float32', this scan 'bfloat16')"),
        ({"sample_seed": 3, "max_tokens": 10}, "the corpus sample differs"),
        ({"window_tokens": 8, "stride": 2}, "the windows differ"),
    ],
)
def test_a_scan_option_that_differs_is_named(case, changes, reason):
    assert (
        differs(case, **changes)
        .replace("differ (", "differs (")
        .startswith(reason.replace("differ ", "differs "))
    )


def test_another_harness_version_scans_again(case):
    case.submission.provenance = case.prov.model_copy(update={"harness_version": "0.0.1"})
    assert differs(case).startswith("the harness version differs (record '0.0.1'")


def test_the_sample_and_windows_as_recorded():
    sample = SimpleNamespace(max_tokens=10, seed=3)
    assert scan_reuse._sample(sample) == (10, 3)
    assert scan_reuse._sample(None) == "whole"
    assert scan_reuse._windows(ScanRequest(model_name="m", window_tokens=8)) == (8, 4)
    assert scan_reuse._windows(ScanRequest(model_name="m", window_tokens=8, stride=3)) == (8, 3)
    assert scan_reuse._windows(ScanRequest(model_name="m")) == (None, None)


@pytest.mark.parametrize(
    "kept, top_k, same",
    [
        (20, 20, True),
        (6, DEFAULT_TOP_K, True),  # the corpus had fewer distinct examples
        (6, 10, False),  # was the record's scan run with --top-k 6?
        (20, 10, False),
        (DEFAULT_TOP_K + 5, DEFAULT_TOP_K, False),
        (DEFAULT_TOP_K, DEFAULT_TOP_K + 1, False),
    ],
)
def test_the_top_example_count(kept, top_k, same):
    assert scan_reuse._same_top_k(kept, top_k) is same
