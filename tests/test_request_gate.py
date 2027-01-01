"""Verify per-request switching for the country intervention."""

import json

import pytest
import torch

from scripts.knowledge import request_gate as g
from tests.test_premise import Words, tiny


def test_requests():
    """Read the whole suffix without accepting distractors or empty requests."""
    assert g.allowed("  NAME of  COUNTRY: ")
    assert g.allowed(" belongs to a country whose capital is")
    for q in ("", "Capital letter:", "Country code:", "The country is unknown. Population:"):
        assert not g.allowed(q)
    for form in range(6):
        jobs = g.s.jobs("dev", form, "own")
        assert [g.allowed(q) for q, _, _ in jobs[0][-1]] == [True, True, False]


@torch.inference_mode()
def test_per_prompt():
    """Mix task decisions in one batch without borrowing another answer."""
    m, t = tiny(), Words()
    mask = torch.ones(2, 2)
    batch = g.s.encode(t, g.s.jobs("dev", 1, "own")[:1])[2]
    with pytest.raises(ValueError, match="one switch"):
        list(g.s.switched(m, batch, mask, torch.ones(1)))
    off, on, mixed = [
        g.outputs(m, t, batch, mask, torch.tensor(x)) for x in ([0, 0, 0], [1, 1, 1], [1, 1, 0])
    ]
    assert mixed == on[:2] + off[2:]
    assert mixed != off


def test_margin():
    """The sign follows the nearer bank separately at each layer."""
    x = torch.eye(2)[None]
    assert g.margin(x, [x[:, :1], x[:, 1:]]).tolist() == [[1.0], [-1.0]]


def test_study(monkeypatch, tmp_path):
    """Include every unrelated arm and the new unlabelled tasks."""
    m, t = tiny(), Words()
    monkeypatch.setattr(g.p, "load", lambda *_: (m, t))
    monkeypatch.setattr(g.p, "ROOT", tmp_path)
    (tmp_path / "premise-heads-search.json").write_text('{"selected":[[1,1]]}')
    g.main()
    replay = json.loads((tmp_path / "premise-relation-replay-0.json").read_text())
    assert replay["own"]["methods"]["text"] == "110" * 24
    for arm in ("away", "same", "mention"):
        assert set(replay[arm]["methods"].values()) == {"0" * 72}
    for form in (0, 1):
        fresh = json.loads((tmp_path / f"premise-relation-new-{form}.json").read_text())
        key = fresh["methods"]["text"]
        assert key == "110000" * 24
        assert set(fresh["runs"][key][-1]) == {"top"}
        assert fresh["runs"][key][2:6] == fresh["runs"][fresh["methods"]["clean"]][2:6]


def test_replay_parity():
    """Preserve every subject-only reference and verify task isolation."""
    for form in range(6):
        original = json.loads((g.p.ROOT / f"premise-subject-{form}.json").read_text())
        trials = json.loads((g.p.ROOT / f"premise-relation-replay-{form}.json").read_text())
        for arm, trial in trials.items():
            previous = original["trials"][arm]
            for name, ref in (("clean", "clean"), ("subject", "exact")):
                wanted = previous["runs"][previous["methods"][ref]]
                assert trial["runs"][trial["methods"][name]] == [x for row in wanted for x in row]
            for key, run in trial["runs"].items():
                for i, bit in enumerate(key):
                    source = "subject" if bit == "1" else "clean"
                    assert run[i] == trial["runs"][trial["methods"][source]][i]


def test_stress_abstention():
    """The frozen grammar cannot classify the separate full questions."""
    for *_, tasks in g.fresh(2):
        assert not any(g.allowed(tail) for tail, _, _ in tasks)
