"""The scan cache's cap, its key without transformers, and entries it does not count."""

import sys

import pytest

from openinterpretability.harness.scanning.layer_cache import LayerCache
from openinterpretability.harness.scanning.scan import cut_pieces, scan_neuron
from tests.test_agents import TEXTS


@pytest.fixture
def named(toy_runner):
    toy_runner.model_name = "toy/model"
    return toy_runner


def test_a_given_cap_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_SCAN_CACHE_GB", "1")
    assert LayerCache(tmp_path, max_bytes=5).max_bytes == 5
    assert LayerCache(tmp_path).max_bytes == 10**9


def test_the_key_has_no_transformers_version_without_transformers(named, tmp_path, monkeypatch):
    pieces = list(cut_pieces(named.tokenizer, TEXTS, None, None))
    monkeypatch.setitem(sys.modules, "transformers", None)  # its import fails
    fields = LayerCache.fields(named, 1, pieces, 16)
    assert fields["transformers"] is None and fields["model"] == "toy/model"


def test_the_scan_just_stored_stays_although_it_is_over_the_cap(named, tmp_path):
    cache = LayerCache(tmp_path / "scans", max_bytes=0)
    scan_neuron(named, TEXTS, 1, 2, "positive", cache=cache)
    (entry,) = cache.entries()
    assert entry.path == cache.last and entry.size > cache.max_bytes
    assert cache.evict() == [entry] and cache.entries() == []


def test_unfinished_and_unreadable_entries_are_not_counted(tmp_path):
    cache = LayerCache(tmp_path)
    for name, text in ((".writing", "{}"), ("broken", "not json")):
        folder = tmp_path / "toy--model" / "L1" / name
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(text)
    assert cache.entries() == [] and cache.cached_layers("toy/model") == set()


def test_path_ignores_key_order_and_evict_continues_past_keep(named, tmp_path):
    import hashlib
    import json
    import os
    from dataclasses import asdict

    from openinterpretability.harness.scanning.layer_cache import TEMPORARY, _write_index
    from openinterpretability.harness.scanning.scan import Chunk, Piece

    cache = LayerCache(tmp_path, max_bytes=25)
    f1 = {"model": "toy/m", "layer": 0, "a": 1, "b": 2}
    f2 = {"b": 2, "a": 1, "layer": 0, "model": "toy/m"}
    assert cache.path(f1) == cache.path(f2)

    # fields hashes non-ASCII piece text with ensure_ascii=False.
    piece = Piece(doc=0, text="café", start=0, end=4)
    fields = LayerCache.fields(named, 0, [piece], 16)
    want = hashlib.sha256(json.dumps(asdict(piece), ensure_ascii=False).encode() + b"\n")
    assert fields["pieces_sha256"] == want.hexdigest()

    # _record creates a temp folder matching TEMPORARY (8 hex chars) so sweep() can clean it.
    import torch

    chunk = Chunk(
        pieces=[piece],
        lengths=[1],
        ids=torch.tensor([1]),
        positions=torch.tensor([0]),
        counted=torch.tensor([True]),
        acts=torch.zeros(1, 2),
    )
    gen = cache._record(fields, [piece], iter([chunk]))
    next(gen)
    tmps = list(cache.path(fields).parent.glob(".*"))
    assert len(tmps) == 1 and TEMPORARY.fullmatch(tmps[0].name)
    gen.close()

    # _write_index writes meta.json with 2-space indentation.
    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    _write_index(
        idx_dir,
        {"dtype": "float32"},
        [piece],
        {"ids": [], "positions": [], "piece": [], "counted": []},
        4,
        "float32",
        [],
    )
    assert (idx_dir / "meta.json").read_text().startswith('{\n  "fields":')

    # Oldest entry is protected by keep; eviction must continue and remove the newer one.
    kept_dir = tmp_path / "toy--m" / "L0" / "oldest"
    newer_dir = tmp_path / "toy--m" / "L0" / "newer"
    for idx, folder in enumerate((kept_dir, newer_dir)):
        folder.mkdir(parents=True)
        meta = folder / "meta.json"
        meta.write_text('{"fields": {"model": "toy/m", "layer": 0}, "blob": "0123456789"}')
        os.utime(meta, (1000 + idx * 10, 1000 + idx * 10))
    removed = cache.evict(keep=kept_dir)
    assert [e.path for e in removed] == [newer_dir]
    assert kept_dir.exists() and not newer_dir.exists()
