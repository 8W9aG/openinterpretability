"""Check the paired audit comparisons of #16196."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import lora_units_repeat as repeat  # noqa: E402

A = dict(
    layer=1,
    unit="N1-positive",
    seed=5166,
    arm="native",
    status="VERIFIED",
    record="old",
    specificity=0.9,
)
B = dict(A, layer=2, status="REJECTED")


def test_pair_by_layer_and_pole():
    rows = repeat.paired_rows([A, B], [dict(B, record="new2"), dict(A, record="new1")])
    assert [r["record"] for r in rows] == ["new1", "new2"]
    assert rows[0]["original_record"] == "old"
    assert rows[0]["draw_seed"] == 5166
    assert rows[1]["original_status"] == "REJECTED"
    assert repeat.changes(rows, "native")["p"] == 1
    assert repeat.paired_rows([], []) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [([A, A], [A]), ([A], [A, A]), ([A], []), ([A], [dict(A, unit="N1-negative")])],
)
def test_requires_unique_pairs(old, new):
    with pytest.raises(ValueError, match="one repeat"):
        repeat.paired_rows(old, new)


def test_only_switches_in_requested_arm_count():
    gain = dict(A, original_status="NEEDS_REVISION")
    loss = dict(B, original_status="VERIFIED")
    rows = [gain] * 8 + [loss, dict(loss, arm="adapter"), dict(A, original_status="VERIFIED")]
    assert repeat.changes(rows, "native") == {
        "table": "changes",
        "arm": "native",
        "gains": 8,
        "losses": 1,
        "net": 7,
        "p": 0.0391,
    }
