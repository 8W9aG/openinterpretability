"""The random-arm poles and their example text, for Part 2 of #3542."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "unseen_clusters", ROOT / "scripts" / "unseen_clusters.py"
)
uc = importlib.util.module_from_spec(spec)
sys.modules["unseen_clusters"] = uc
spec.loader.exec_module(uc)

EXAMPLE = {"tokens": ["The", " cat", " sat"], "max_token_index": 1}


def _record(wiki, rid, selection, ts, examples):
    path = wiki / "experiments" / rid
    path.parent.mkdir(parents=True, exist_ok=True)
    submission = {"identifier": {"model_name": "m"}, "provenance": {"selection": selection},
                  "top_examples": examples}  # fmt: skip
    path.write_text(json.dumps({"submission": submission, "verdict": {"timestamp": ts}}))


def test_poles_take_each_random_poles_first_attempt_with_its_examples(tmp_path):
    from openinterpretability.core.records import evidence

    wiki, store = tmp_path / "wiki", tmp_path / "store"
    sha = evidence.put(evidence.canonical([EXAMPLE]), store)
    missing_sha = "f" * 64
    _record(wiki, "m/L1/N1-positive/a.json", "random", "1", {"evidence_sha256": sha})
    _record(wiki, "m/L1/N1-positive/b.json", "random", "2", [EXAMPLE])  # a later attempt
    _record(wiki, "m/L2/N2-positive/a.json", "manual", "1", [EXAMPLE])  # not random
    _record(wiki, "m/L3/N3-positive/a.json", "random", "1", {"evidence_sha256": missing_sha})
    _record(wiki, "m/L4/N4-positive/a.json", "random", "1", {"evidence_sha256": "../bad"})
    codes = {rid: {"coarse": "token", "fine": "token.set"} for rid in
             ("m/L1/N1-positive/a.json", "m/L1/N1-positive/b.json", "m/L2/N2-positive/a.json",
              "m/L3/N3-positive/a.json", "m/L4/N4-positive/a.json")}  # fmt: skip
    rows = uc.poles(wiki, codes, store)
    assert [(r["id"], r["text"]) for r in rows] == [("m/L1/N1-positive/a.json", "The cat sat")]

    # Tampered blob whose bytes do not match its SHA-256 returns None.
    (store / evidence.blob_name(sha)).write_bytes(b"[]")
    assert uc.examples_of({"submission": {"top_examples": {"evidence_sha256": sha}}}, store) is None
    assert uc.examples_of({"submission": {"top_examples": None}}, store) is None
