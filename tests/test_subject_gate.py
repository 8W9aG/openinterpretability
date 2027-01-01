"""Check selection and per-question attention gates."""

import json

import pytest
import torch

from scripts.knowledge import subject as s
from tests.test_premise import Words, tiny


def test_rule():
    """Break equal recall by margin and reject nonfinite fitting data."""
    yes = torch.tensor([[0.6, 0.75], [0.7, 0.875]])
    no = torch.tensor([[0.5, 0.25]])
    assert s.fit(yes, no) == dict(layer=1, cutoff=0.5, accepted=2)
    assert s.fit(no, yes)["accepted"] == 0
    with pytest.raises(ValueError, match="Nonfinite"):
        s.fit(yes * torch.nan, no)


def test_pipeline(tmp_path, monkeypatch):
    """The full study compares exact matches, distractors and endpoint collisions."""
    m, t = tiny(), Words()
    monkeypatch.setattr(s.p, "load", lambda *_: (m, t))
    monkeypatch.setattr(s.p, "ROOT", tmp_path)
    monkeypatch.setattr(s.p, "PAIRS", "\n".join(s.p.PAIRS.strip().splitlines()[:2]))
    monkeypatch.setattr(s.h, "CITIES", s.h.CITIES[:4])
    monkeypatch.setattr(s, "NEW", s.NEW[:4])
    (tmp_path / "premise-heads-search.json").write_text('{"selected":[[1,0]]}')
    s.main()
    assert s.panel("fresh")[0][0][3] == "Spain"
    for form in range(6):
        trials = json.loads((tmp_path / f"premise-subject-{form}.json").read_text())["trials"]
        for arm, row in trials.items():
            assert row["methods"]["exact"] == ("1111" if arm == "own" else "0000")
            assert len(row["runs"]["0000"]) == 4
    pairs = json.loads((tmp_path / "premise-subject-collisions.json").read_text())
    assert not any(pairs["opened"]["exact"])
    assert all(pairs["opened"]["always"])


@torch.inference_mode()
def test_mixed_batch(monkeypatch):
    """Independent switches agree with both uniform arms, including the spelling task."""
    m, t = tiny(), Words()
    batch = s.encode(t, s.jobs("dev", 1, "own")[:2])[2]
    mask = torch.ones(2, 2)
    off, on, both = [
        s.predict(m, t, batch, mask, torch.tensor(v)) for v in [[0, 0], [1, 1], [1, 0]]
    ]
    assert on != off
    assert both == [on[0], off[1]]
    monkeypatch.setattr(s.h, "forward", lambda *_: torch.tensor(float("nan")))
    with pytest.raises(ValueError, match="Nonfinite"):
        s.predict(m, t, batch, mask, torch.ones(2))


def test_boundaries(monkeypatch):
    """Reject a shifted subject or a swap that changes the question."""
    records = s.jobs("dev", 0, "own")[:1]
    monkeypatch.setattr(s.h.r, "differences", lambda *_: torch.tensor([999]))
    with pytest.raises(ValueError, match="outside"):
        s.encode(Words(), records)
    monkeypatch.setattr(s.p, "tokenize", lambda *_: [[1], [1], [2]])
    with pytest.raises(ValueError, match="prefix"):
        s.encode(Words(), records)
    monkeypatch.setattr(
        s.p, "tokenize", lambda _, xs: [[1], [1], [1]] if len(xs) == 3 else [[2], [3]]
    )
    with pytest.raises(ValueError, match="subject"):
        s.encode(Words(), records)


def test_case_controls():
    """Change only the printed case of each question subject within a wording."""
    for normal, upper in ((2, 4), (5, 3)):
        for arm in s.ARMS:
            rows = s.jobs("fresh", normal, arm)
            caps = s.jobs("fresh", upper, arm)
            for a, b in zip(rows, caps, strict=True):
                assert a[0] == b[0] and a[1].upper() == b[1]
                assert a[4].removesuffix(a[1]) + b[1] == b[4]
                assert a[5] == b[5]


def test_replay_records():
    """The two uniform settings must reproduce all old outcomes, including gaps."""
    previous = json.loads((s.p.ROOT / "premise-heads-fresh.json").read_text())
    for i, result in enumerate(previous["results"]):
        data = json.loads((s.p.ROOT / f"premise-subject-{i}.json").read_text())
        for arm in ("own", "away"):
            trial = data["trials"][arm]
            for method, source in (("clean", "none"), ("always", "chosen")):
                assert trial["runs"][trial["methods"][method]] == result["trials"][source][arm]
