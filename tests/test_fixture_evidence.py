"""The fixture records keep their evidence blobs in the repo (#15510)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
BLOB = re.compile(r'"evidence_sha256": "([0-9a-f]{64})"')


def _referenced() -> list[str]:
    return sorted({h for f in FIXTURES.glob("*-record.json") for h in BLOB.findall(f.read_text())})


def test_every_blob_a_fixture_names_is_committed():
    assert _referenced()
    for sha in _referenced():
        assert (FIXTURES / "evidence" / sha[:2] / f"{sha}.json").is_file()


def test_each_committed_blob_matches_its_name():
    for path in (FIXTURES / "evidence").glob("*/*.json"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem


def test_the_store_starts_with_the_fixture_blobs():
    import os

    store = Path(os.environ["OPENINTERPRETABILITY_EVIDENCE_DIR"])
    for sha in _referenced():
        assert json.loads((store / sha[:2] / f"{sha}.json").read_text())
