"""The confirmation rule of protocol 0.12 in a pole's standing (issue #10730).

A hypothesis with a probe set first measured under 0.12 or later needs two probe sets that
pass, and more that pass than fail. One passing set alone is UNCONFIRMED. A probe set first
measured under an earlier protocol keeps its verdict ("passed one probe set").
"""

from datetime import timedelta

from openinterpretability.builder.registry import standing as st
from openinterpretability.core.schemas import CONFIRMATION_PROTOCOL, UNCONFIRMED, ReviewPolicy
from tests.test_compiler import (  # noqa: F401  (records is a fixture)
    _reviewed_by,
    _rival,
    _standing,
    records,
)

NEW, OLD = CONFIRMATION_PROTOCOL, "0.11"


def _under(rec, version):
    """``rec``, judged under protocol ``version``."""
    policy = ReviewPolicy(protocol_version=version)
    return rec.model_copy(update={"verdict": rec.verdict.model_copy(update={"policy": policy})})


def _review(rec, status, hours, version=NEW):
    """A new probe set on ``rec``'s hypothesis, judged under ``version``."""
    counts = (10, 0, 5, 0) if status == "VERIFIED" else (2, 8, 0, 5)
    reviewer = f"r/{status}{hours}"
    return _under(_reviewed_by(rec, reviewer, status=status, hours=hours, counts=counts), version)


def _statuses(standing):
    return [e.record.verdict.status for e in standing.readings]


def test_one_passing_probe_set_is_unconfirmed(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    standing, unit = _standing(records)
    assert standing.status == UNCONFIRMED and not standing.verified and not unit.verified
    assert [e.record for e in standing.readings] == [records[1]]
    assert standing.agreeing == standing.readings and standing.dissent == 0


def test_a_passing_confirmation_makes_it_verified(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    records.append(_review(records[1], "VERIFIED", 3))
    standing, _ = _standing(records)
    assert standing.status == "VERIFIED" and _statuses(standing) == ["VERIFIED", "VERIFIED"]


def test_a_failed_confirmation_stops_it_needs_revision_included(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    records.append(_review(records[1], "NEEDS_REVISION", 3))
    standing, _ = _standing(records)
    assert standing.status == "NEEDS_REVISION"
    assert _statuses(standing) == ["NEEDS_REVISION", "VERIFIED"]
    assert standing.dissent == 1


def test_the_newest_failed_reading_gives_the_status(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    records.append(_review(records[1], "REJECTED", 3))
    records.append(_review(records[1], "NEEDS_REVISION", 4))
    records.append(_review(records[1], "VERIFIED", 5))
    standing, _ = _standing(records)
    # Two VERIFIED against two others: not more, so the newest other one decides.
    assert standing.status == "NEEDS_REVISION"
    assert _statuses(standing) == ["NEEDS_REVISION", "REJECTED", "VERIFIED", "VERIFIED"]


def test_more_passing_sets_than_failing_ones_verify(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    records.append(_review(records[1], "NEEDS_REVISION", 3))
    records.append(_review(records[1], "VERIFIED", 4))
    assert _standing(records)[0].status == "VERIFIED"


def test_a_rejected_confirmation_is_rejected_whatever_the_scores(records, monkeypatch):  # noqa: F811
    monkeypatch.setattr(st, "score", lambda e: {"VERIFIED": 0.9}.get(e.record.verdict.status, 0.5))
    records[1] = _under(records[1], NEW)
    records.append(_review(records[1], "REJECTED", 3))
    assert _standing(records)[0].status == "REJECTED"


def test_a_probe_set_of_an_earlier_protocol_keeps_its_verdict(records):  # noqa: F811
    records[1] = _under(records[1], OLD)
    assert _standing(records)[0].status == "VERIFIED"


def test_a_record_with_no_policy_keeps_its_verdict(records):  # noqa: F811
    assert records[1].verdict.policy is None
    assert _standing(records)[0].status == "VERIFIED"


def test_reevaluating_an_old_probe_set_keeps_its_verdict(records):  # noqa: F811
    """A re-measurement under 0.12 of a 0.11 probe set is still "passed one probe set"."""
    old = records[1] = _under(records[1], OLD)
    later = old.verdict.timestamp + timedelta(hours=3)
    remeasured = _under(old.model_copy(update={"verdict": old.verdict.model_copy(
        update={"timestamp": later})}), NEW)  # fmt: skip
    records.append(remeasured)
    standing, _ = _standing(records)
    assert standing.status == "VERIFIED" and [e.record for e in standing.readings] == [remeasured]


def test_a_new_probe_set_on_an_old_hypothesis_brings_the_new_rule(records):  # noqa: F811
    records[1] = _under(records[1], OLD)
    records.append(_review(records[1], "NEEDS_REVISION", 3))
    assert _standing(records)[0].status == "NEEDS_REVISION"
    records.append(_review(records[1], "VERIFIED", 4))
    assert _standing(records)[0].status == "VERIFIED"


def test_an_unconfirmed_rival_does_not_replace_a_verified_hypothesis(records):  # noqa: F811
    rival = _rival(records, status="NEEDS_REVISION", hours=4, text="Fires on nouns.")
    records.append(_review(rival, "VERIFIED", 0))  # prompts of its own
    standing, unit = _standing(records)
    assert standing.status == "VERIFIED" and standing.prior.record is records[1]
    roles = {e.record.submission.natural_language_explanation: e.role
             for e in unit.experiments if e.side == "positive"}  # fmt: skip
    assert roles["Fires on nouns."] == "unconfirmed_rival"
    assert roles[records[1].submission.natural_language_explanation] == "standing_hypothesis"
    assert "unconfirmed_rival" in st.ROLES


def test_an_unconfirmed_earlier_hypothesis_is_no_verified_prior(records):  # noqa: F811
    records[1] = _under(records[1], NEW)
    records.append(_rival(records, status="REJECTED", hours=4, text="Fires on vowels."))
    standing, _ = _standing(records)
    assert standing.status == "REJECTED" and standing.prior is None
