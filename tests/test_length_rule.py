"""The probe-length confound baseline of protocol 0.9, and length-matched probes (#3525)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from types import SimpleNamespace  # noqa: E402

from openinterpretability.agents.review_decision import _probe_score  # noqa: E402
from openinterpretability.agents.reviewer import (  # noqa: E402
    LENGTH_MATCHED,
    LENGTH_RATIO_WARN,
    AdversarialProbe,
    ReviewerAgent,
    best_baseline,
    confound_baseline,
    length_ratio,
    length_warning,
)
from openinterpretability.core.schemas import ReviewPolicy  # noqa: E402
from openinterpretability.harness.scanning.confounds import (  # noqa: E402
    LENGTH_SEPARATION_WARN,
    best_rule,
    length_predictions,
    length_separation,
    probe_prediction_score,
)


class Words:
    """A tokenizer with one token per word."""

    def __call__(self, texts, return_tensors=None):
        import torch

        return {"input_ids": torch.tensor([[0] * len(texts[0].split())])}

    def encode(self, text):
        return [0] * len(text.split())


SHORT = ["a b", "c d e", "f g", "h i j"]
LONG = ["a b c d e f g h i j", "k l m n o p q r s t u", "a " * 12, "b " * 15]


def test_one_candidate_per_cut_and_the_first_token_left_out():
    got = length_predictions(Words(), ["a b", "a b c d"])
    assert got == {
        "probe length ≥ 2 tokens": [True, True],
        "probe length ≥ 4 tokens": [False, True],
    }
    floored = length_predictions(Words(), ["a b", "a b c d"], skip_first=True)
    assert set(floored) == {"probe length ≥ 1 tokens", "probe length ≥ 3 tokens"}


def test_it_explains_short_negatives_and_long_holdouts_perfectly():
    # The pattern of #3202: short hard negatives, long holdouts, a unit that fires late.
    probes = [AdversarialProbe(text=t, expected_active=False, rationale="") for t in SHORT]
    probes += [AdversarialProbe(text=t, expected_active=True, rationale="") for t in LONG]
    actual = [False] * 4 + [True] * 4
    name, score = best_baseline(length_predictions(Words(), [p.text for p in probes]), probes,
                                actual, ReviewPolicy())  # fmt: skip
    assert score == 1.0 and name.startswith("probe length ≥")


def _probes(negatives, holdouts):
    return [AdversarialProbe(text=t, expected_active=False, rationale="") for t in negatives] + [
        AdversarialProbe(text=t, expected_active=True, rationale="") for t in holdouts
    ]


def _submission(floor=False):
    confounds = SimpleNamespace(trigger_tokens=[], position_means=[])
    return SimpleNamespace(confounds=confounds, first_token_floor=floor)


def test_the_confound_baseline_includes_probe_length():
    probes = _probes(SHORT, LONG)
    actual = [False] * 4 + [True] * 4
    runner = SimpleNamespace(tokenizer=Words())
    name, score = confound_baseline(_submission(), runner, probes, actual, 1.0, ReviewPolicy())
    assert score == 1.0 and name.startswith("probe length ≥")  # a length-only claim can't beat it


def test_length_matched_probes_leave_the_length_rule_no_edge():
    same = ["a b c d", "e f g h", "i j k l", "m n o p"]
    probes = _probes(same, ["q r s t", "u v w x", "y z a b", "c d e f"])
    actual = [False, True, False, True, True, False, True, False]  # activity unrelated to length
    runner = SimpleNamespace(tokenizer=Words())
    _, score = confound_baseline(_submission(), runner, probes, actual, 1.0, ReviewPolicy())
    assert score == 0.5


def test_the_length_warning_fires_on_high_ratio_or_length_separation():
    unequal = _probes(SHORT, LONG)
    assert length_ratio(unequal, Words(), False) > LENGTH_RATIO_WARN
    assert "differ" in length_warning(unequal, Words(), False)

    # Median ratio is 1.25× (below 1.5×), yet "probe length ≥ 5 tokens" separates the groups.
    separated = _probes(["a b c d", "e f g h"], ["i j k l m", "n o p q r"])
    assert length_ratio(separated, Words(), False) == 1.25
    assert length_separation(separated, Words(), False) == ("probe length ≥ 5 tokens", 1.0)
    warn = length_warning(separated, Words(), False)
    assert warn is not None and "probe length ≥ 5 tokens" in warn and "1.00" in warn

    # Overlapping lengths (ratio 1.0×, best length cut 0.5) get no warning.
    matched = _probes(["a b c d", "e f g h i"], ["j k l m", "n o p q r"])
    assert length_warning(matched, Words(), False) is None
    assert length_ratio(_probes(SHORT, []), Words(), False) is None  # one group is empty
    assert length_separation(_probes(SHORT, []), Words(), False) is None
    assert length_separation(_probes([], LONG), Words(), False) is None


def test_length_separation_boundary_and_first_token_floor():
    # 10 distinct negatives of length 4; 7 holdouts of length 5 and 3 of length 4:
    # median ratio = 5/4 = 1.25 (<= 1.5), best rule "≥ 5" gets (1.0 + 0.7) / 2 = 0.85.
    negs = [f"n{i} w x y" for i in range(10)]
    holds_85 = [f"p{i} a b c d" for i in range(7)] + [f"q{i} a b c" for i in range(3)]
    probes_85 = _probes(negs, holds_85)
    assert length_ratio(probes_85, Words(), False) == 1.25
    assert length_separation(probes_85, Words(), False) == (
        "probe length ≥ 5 tokens",
        LENGTH_SEPARATION_WARN,
    )
    warn = length_warning(probes_85, Words(), False)
    assert warn is not None and "0.85" in warn

    # Dropping one long holdout to length 4 lowers best rule to (1.0 + 0.6) / 2 = 0.80 < 0.85.
    holds_80 = [f"p{i} a b c d" for i in range(6)] + [f"q{i} a b c" for i in range(4)]
    probes_80 = _probes(negs, holds_80)
    assert length_separation(probes_80, Words(), False) == ("probe length ≥ 5 tokens", 0.8)
    assert length_warning(probes_80, Words(), False) is None

    # skip_first subtracts the first token from every cut.
    assert length_separation(probes_85, Words(), True) == (
        "probe length ≥ 4 tokens",
        LENGTH_SEPARATION_WARN,
    )


def test_length_separation_clusters_near_duplicate_probes():
    # Three near-duplicate long holdouts cluster into one observation. One short holdout
    # gives sensitivity 0.5 and balanced accuracy 0.75 (below 0.85).
    # Without clustering (threshold=1.0), sensitivity is 3/4 -> balanced accuracy 0.875.
    negs = ["alpha beta gamma delta", "red blue green yellow"]
    holds = [
        "the quick brown fox jumps",
        "the quick brown fox leaps",
        "the quick brown fox runs",
        "tiny cat sat here",
    ]
    probes = _probes(negs, holds)
    assert length_separation(probes, Words(), False, cluster_threshold=0.5) == (
        "probe length ≥ 5 tokens",
        0.75,
    )
    assert length_warning(probes, Words(), False, cluster_threshold=0.5) is None
    assert length_separation(probes, Words(), False, cluster_threshold=1.0) == (
        "probe length ≥ 5 tokens",
        0.875,
    )
    assert length_warning(probes, Words(), False, cluster_threshold=1.0) is not None


def test_the_reviewer_is_asked_for_length_matched_probes(submission):
    assert LENGTH_MATCHED in ReviewerAgent.probe_prompt(submission, 10)


def test_probe_prediction_score_and_best_rule_precision():
    import pytest

    probes = _probes(["alpha beta", "gamma delta", "epsilon zeta"], ["one two"])
    assert _probe_score(
        probes, [False, False, True, True], [False, False, False, True], ReviewPolicy()
    ) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        probe_prediction_score(probes, [False], [False, False, False, True], 0.5)
    name, score = best_rule(
        {"r": [False, False, True, True]}, probes, [False, False, False, True], 0.5
    )
    assert (name, score) == ("r", 0.833333)
