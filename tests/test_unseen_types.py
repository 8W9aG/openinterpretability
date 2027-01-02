"""The random arm's draws and their kinds, for species richness (#3542)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("unseen_types", ROOT / "scripts" / "unseen_types.py")
unseen = importlib.util.module_from_spec(spec)
sys.modules["unseen_types"] = unseen
spec.loader.exec_module(unseen)


def _record(wiki, rid, selection, status, ts, layer=1):
    path = wiki / "experiments" / rid
    path.parent.mkdir(parents=True, exist_ok=True)
    ident = {"model_name": "m", "layer": layer, "kind": "mlp_neuron_pole", "neuron_idx": 1}
    submission = {"identifier": ident, "provenance": {"selection": selection}}
    verdict = {"status": status, "timestamp": ts}
    path.write_text(json.dumps({"submission": submission, "verdict": verdict}))


def test_each_random_pole_counts_once_at_its_first_draw_and_stops_are_kinds(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "openinterpretability.planning.planner_models.model_dims", lambda m, download=True: (6, 8)
    )
    wiki = tmp_path / "wiki"
    _record(wiki, "m/L1/N1-positive/a.json", "random", "NEEDS_REVISION", "1")
    _record(wiki, "m/L1/N1-positive/b.json", "random", "VERIFIED", "2")  # a later attempt
    _record(wiki, "m/L5/N2-positive/a.json", "manual", "VERIFIED", "1", layer=5)  # not random
    draw = wiki / "draws" / "m" / "L3" / "N9-negative" / "x.json"
    draw.parent.mkdir(parents=True)
    draw.write_text(json.dumps({"identifier": {"model_name": "m", "layer": 3}, "outcome": "dead",
                                "provenance": {"selection": "random"}}))  # fmt: skip
    codes = {"m/L1/N1-positive/a.json": {"coarse": "token", "fine": "token.set"},
             "m/L1/N1-positive/b.json": {"coarse": "concept", "fine": "concept.thing"},
             "m/L5/N2-positive/a.json": {"coarse": "topic", "fine": "topic.domain"}}  # fmt: skip
    found = unseen.samples(wiki, codes, "coarse")
    assert sorted(r["kind"] for r in found["all"]) == ["token", "unauditable.dead"]
    assert [r["kind"] for r in found["verified"]] == ["concept"]  # its VERIFIED explanation
    assert {r["band"] for r in found["all"]} == {"early", "middle"}
    out = tmp_path / "r.json"
    (tmp_path / "codes.jsonl").write_text(
        "".join(json.dumps({"id": k} | v) + "\n" for k, v in codes.items())
    )
    args = ["--wiki", str(wiki), "--codes", str(tmp_path / "codes.jsonl"), "--out", str(out)]
    result = CliRunner().invoke(unseen.main, args)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["coarse"]["all"]["draws"] == 2
