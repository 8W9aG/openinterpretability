"""Check the one-call inference path and separation from the training data."""

import json

import pytest
import torch

from scripts.knowledge import single_eval as e
from scripts.knowledge import single_read as r
from tests.test_premise import Words, tiny


def test_split():
    """Each development city sees every training request in one cycle."""
    pairs = {(row[3], row[-1][0][0]) for step in range(18) for row in r.examples(step)}
    assert len(pairs) == 144
    seen = {a[1]: a[2] for a in r.p.panel(0)}
    for step in (0, 18, 36):
        for row in r.examples(step, True):
            assert row[2] != row[3]
            assert row[-1][0][2] == seen[row[3]]
    assert len({r.examples(i, True)[0][3] for i in (0, 18, 36)}) == 3
    assert {a for a, _ in pairs}.isdisjoint(a for a, _ in e.t.DONORS)
    assert set(r.TRAIN).isdisjoint(e.c.HELD + e.FRESH)


def test_one_call():
    """Compare the embedded gate with a separate unedited run on a mixed batch."""
    model, tok = tiny(), Words()
    rows = e.t.panel(True, e.t.FORMS["labels"])[:2]
    _, _, batch = e.s.encode(tok, rows)
    banks = e.g.samples(model, tok, e.p.panel(0)[:2], e.g.TRAIN)
    fitted = dict(layer=0, cutoff=-3), [x[:1] for x in banks]
    ref, flags = e.g.decide(model, rows, batch[0], fitted)
    calls = []
    mask = torch.eye(2)
    with model.base_model.register_forward_hook(lambda *_: calls.append(1)):
        base, out, scores, active = e.forward(
            model, batch, e.metadata(rows), fitted, mask, 2 * mask
        )
    assert calls == [1]
    torch.testing.assert_close(ref, scores)
    assert torch.equal(active, flags["neural"])
    assert torch.equal(base[-2:], out[-2:])
    assert not torch.equal(base[0], out[0])
    assert e.metadata(rows)[1][:2].tolist() == [False, True]
    # Compare the two interventions against independent constant-gain passes.
    for i, gain in enumerate((3, 2)):
        weights = e.f.weights(batch[0], active, mask, gain, 1)
        expected = e.s.h.forward(model, batch, weights)
        torch.testing.assert_close(out[i], expected[i])


def test_main(tmp_path, monkeypatch):
    """Exercise training, archival, gate setup and hook removal on a tiny model."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(e.p, "ROOT", tmp_path)
    monkeypatch.setattr(e.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(e.t, "DONORS", e.t.DONORS[:1])
    e.p.write("heads-search", dict(selected=[[0, 1]]))
    e.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    fit = r.fit
    monkeypatch.setattr(r, "fit", lambda *args, **kwargs: fit(*args, steps=1, **kwargs))
    r.main()
    data = json.loads((tmp_path / "premise-single-fit.json").read_text())
    assert data["gains"] == [[0, 3], [0, 0]]
    assert len(data["trace"]) == 1
    e.main()
    r.main(True)
    e.main(True)
    check = json.loads((tmp_path / "premise-varied-0.json").read_text())
    assert check["before"] == check["rollback"]
    for i, tail in enumerate(e.c.HELD + e.FRESH):
        result = json.loads((tmp_path / f"premise-single-{i}.json").read_text())
        assert result["records"][0][-1][1][0] == tail
        assert result["single"][-2:] == result["clean"][-2:]
        assert result["clean"] == result["rollback"]


def test_invalid(monkeypatch):
    """Stop training when a gradient is nonfinite."""
    monkeypatch.setattr(
        r.s.h, "forward", lambda _m, _b, g: g.sum() * torch.full((8, 512), torch.nan)
    )
    with pytest.raises(ValueError, match="Nonfinite gain gradient"):
        r.fit(tiny(), Words(), torch.eye(2), steps=1)
