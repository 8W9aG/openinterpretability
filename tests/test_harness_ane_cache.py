"""The on-disk cache of compiled Core ML models (harness/ane/cache.py)."""

import hashlib
import os

from openinterpretability.harness.ane import cache
from tests.test_ane import _fake, _key


class _BuiltWhileWaiting(cache.ConversionCache):
    """A cache where another process builds the entry while this one waits for the lock."""

    def __init__(self, root, other):
        super().__init__(root)
        self.other = other

    def _lock(self, entry):
        self.other()  # takes the lock, builds the entry and lets the lock go
        return super()._lock(entry)


def test_an_entry_built_while_waiting_for_the_lock_is_not_built_again(tmp_path):
    other_calls, other_build, check = _fake()
    calls, build, _ = _fake()
    first = cache.ConversionCache(tmp_path)
    store = _BuiltWhileWaiting(tmp_path, lambda: first.get(_key(), other_build, check))
    path = store.get(_key(), build, check)
    assert (path.parent / cache.META).exists()
    assert other_calls["build"] == 1 and calls["build"] == 0


def test_weights_already_linked_to_their_blob_stay_as_they_are(tmp_path):
    weights = b"w" * 64
    blobs = tmp_path / cache.BLOBS
    blobs.mkdir()
    blob = blobs / f"{hashlib.sha256(weights).hexdigest()}.bin"
    blob.write_bytes(weights)

    def build(dest):  # a build that links the stored blob in place of a new file
        (dest / "weights").mkdir(parents=True)
        os.link(blob, dest / "weights" / "weight.bin")

    store = cache.ConversionCache(tmp_path)
    path = store.get(_key(), build, lambda _path: 0.001)
    linked = path / "weights" / "weight.bin"
    assert linked.samefile(blob) and linked.read_bytes() == weights
    assert list(blobs.glob("*.bin")) == [blob]


def test_eviction_keeps_the_entry_in_use_and_drops_a_newer_one(tmp_path):
    store = cache.ConversionCache(tmp_path)
    _, build, check = _fake()
    keep = store.get(_key(layer=1), build, check).parent  # the oldest entry
    newer = store.get(_key(layer=2), build, check).parent
    store.max_bytes = store.size() - 1  # one entry must go
    assert store.evict(keep=keep) == [newer]
    assert keep.exists() and not newer.exists()


def test_cache_machine_fields_defaults_path_now_and_write_json(tmp_path, monkeypatch):
    import json
    import subprocess

    # machine(): exact sysctl call, OSError & SubprocessError fallbacks, mac_ver empty vs non-empty.
    calls = []

    def ok_run(cmd, **kw):
        calls.append((cmd, kw))
        return type("R", (), {"stdout": "  Apple M3  \n"})()

    monkeypatch.setattr(cache.subprocess, "run", ok_run)
    monkeypatch.setattr(cache.platform, "mac_ver", lambda: ("15.2", ("", "", ""), ""))
    monkeypatch.setattr(cache.platform, "machine", lambda: "arm64")
    assert cache.machine() == {"macos": "15.2", "chip": "Apple M3"}
    assert calls == [
        (
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            {"capture_output": True, "text": True, "check": True},
        )
    ]

    monkeypatch.setattr(cache.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "  "})())
    assert cache.machine() == {"macos": "15.2", "chip": "arm64"}

    for exc in (OSError("no sysctl"), subprocess.CalledProcessError(1, "sysctl")):
        monkeypatch.setattr(
            cache.subprocess, "run", lambda *a, e=exc, **k: (_ for _ in ()).throw(e)
        )
        monkeypatch.setattr(cache.platform, "mac_ver", lambda: ("", ("", "", ""), ""))
        assert cache.machine() == {"macos": None, "chip": "arm64"}

    # fields(): exact keys and default start=0, resid_out=False.
    monkeypatch.setattr(cache.convert, "version", lambda: "9.0")
    f = cache.fields("org/m", "rev1", 2, 4, 16)
    assert f["revision"] == "rev1" and f["start"] == 0 and f["resid_out"] is False
    assert f["shape"] == [4, 16] and f["coremltools"] == "9.0"
    assert f["torch"] == cache.torch.__version__

    # ConversionCache.default() uses "coreml" subdir and int(gb * 2**30) max_bytes.
    monkeypatch.delenv(cache.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv(cache.SIZE_ENV, "2")
    default_store = cache.ConversionCache.default()
    assert default_store is not None
    assert default_store.root == tmp_path / "openinterpretability" / "coreml"
    assert default_store.max_bytes == 2 * 2**30

    # path(): sort_keys=True, 20-char digest, "/" -> "--".
    store = cache.ConversionCache(tmp_path / "s")
    p1 = store.path({"b": 1, "a": 2, "model": "org/m", "layer": 3})
    p2 = store.path({"model": "org/m", "layer": 3, "a": 2, "b": 1})
    assert p1 == p2 and len(p1.name) == 20 and p1.parent.parent.name == "org--m"

    # _now() is UTC and _write_json() uses token_hex(4), indent=1, sort_keys=True.
    assert cache._now().endswith("+00:00")
    tok_args = []
    real_hex = cache.secrets.token_hex
    monkeypatch.setattr(
        cache.secrets, "token_hex", lambda n=None: tok_args.append(n) or real_hex(4)
    )
    out_json = tmp_path / "m.json"
    cache._write_json(out_json, {"b": 1, "a": 2})
    assert out_json.read_text() == json.dumps({"b": 1, "a": 2}, indent=1, sort_keys=True)
    assert tok_args == [4]


def test_cache_build_share_evict_sweep_touch_entries_and_errors(tmp_path, monkeypatch):
    import pytest

    # get() with max_bytes=0 still keeps the newly built entry (evict(keep=entry)).
    store = cache.ConversionCache(tmp_path / "c1", max_bytes=0)
    _, build, check = _fake(error=cache.MAX_ERROR)  # exact MAX_ERROR must be accepted
    model_path = store.get(_key(), build, check)
    assert model_path.exists()
    meta_data = (model_path.parent / cache.META).read_text()
    assert '"built"' in meta_data and '"last_used"' in meta_data

    # _build() cleans stale entry, removes tmp on error, passes ignore_errors=True, raises msg.
    store2 = cache.ConversionCache(tmp_path / "c2")
    entry2 = store2.path(_key(layer=9))
    entry2.mkdir(parents=True)
    (entry2 / "stale").write_text("x")
    rm_calls = []
    real_rmtree = cache.shutil.rmtree
    tok_args = []
    real_hex = cache.secrets.token_hex

    def spy_rmtree(p, **kw):
        rm_calls.append((p, kw))
        return real_rmtree(p, **kw)

    monkeypatch.setattr(cache.shutil, "rmtree", spy_rmtree)
    monkeypatch.setattr(
        cache.secrets, "token_hex", lambda n=None: tok_args.append(n) or real_hex(4)
    )
    with pytest.raises(RuntimeError, match="boom"):
        store2._build(
            entry2, _key(layer=9), lambda d: (_ for _ in ()).throw(RuntimeError("boom")), check
        )
    assert not entry2.exists() and not list(entry2.parent.glob(".tmp-*"))
    assert all(p is not None and kw == {"ignore_errors": True} for p, kw in rm_calls)
    assert tok_args == [4]

    rm_calls.clear()
    with pytest.raises(
        cache.ConversionRejected, match=rf"^relative error 0\.5000 is more than {cache.MAX_ERROR}$"
    ):
        store2.get(_key(layer=10), build, lambda _p: 0.5)
    assert rm_calls and all(kw == {"ignore_errors": True} for _, kw in rm_calls)
    assert sum(p == store2.path(_key(layer=10)) for p, _ in rm_calls) == 2

    # _share(): parents=True on fresh root, FileExistsError/samefile continue, token_hex(4).
    fresh = cache.ConversionCache(tmp_path / "nested" / "c3")
    m_dir = tmp_path / "m_dir"
    (m_dir / "weights").mkdir(parents=True)
    w1, w2 = m_dir / "weights" / "a.bin", m_dir / "weights" / "b.bin"
    w1.write_bytes(b"1111")
    w2.write_bytes(b"2222")
    real_link = cache.os.link
    raised_once = []

    def racing_link(src, dst):
        if not raised_once and src == w1:
            raised_once.append(1)
            real_link(src, dst)  # simulate another process winning the race
            raise FileExistsError("exists")
        return real_link(src, dst)

    monkeypatch.setattr(cache.os, "link", racing_link)
    fresh._share(m_dir)
    assert raised_once == [1] and len(list((fresh.root / cache.BLOBS).glob("*.bin"))) == 2
    monkeypatch.setattr(cache.os, "link", real_link)
    # Second _share: force w1 (already samefile -> continue) before w3 (new duplicate).
    w3 = m_dir / "weights" / "c.bin"
    w3.write_bytes(b"2222")
    tok_args.clear()
    real_glob = cache.Path.glob
    monkeypatch.setattr(
        cache.Path,
        "glob",
        lambda self, pat: iter([w1, w3]) if pat == "weights/*.bin" else real_glob(self, pat),
    )
    fresh._share(m_dir)
    monkeypatch.setattr(cache.Path, "glob", real_glob)
    assert w3.samefile(w2) and tok_args == [4]

    # size(): empty dir is 0; suppresses OSError during stat.
    empty = cache.ConversionCache(tmp_path / "empty")
    empty.root.mkdir()
    assert empty.size() == 0
    (empty.root / "broken_link").symlink_to(empty.root / "missing_target")
    assert empty.size() == 0

    # _drop_old_formats, _touch, entries: suppress OSError and ValueError; return gone; default "".
    store4 = cache.ConversionCache(tmp_path / "c4")
    bad_json_entry = store4.root / "m" / "L0" / "badjson"
    bad_json_entry.mkdir(parents=True)
    (bad_json_entry / cache.META).write_text("{not json")
    no_used_entry = store4.root / "m" / "L0" / "nousage"
    no_used_entry.mkdir(parents=True)
    (no_used_entry / cache.META).write_text('{"fields": {"format": 3}}')
    used_entry = store4.root / "m" / "L0" / "withusage"
    used_entry.mkdir(parents=True)
    (used_entry / cache.META).write_text(
        '{"fields": {"format": 3}, "last_used": "2026-01-01T00:00:00+00:00"}'
    )
    missing_entry = store4.root / "m" / "L0" / "missing"
    missing_entry.mkdir(parents=True)
    (missing_entry / cache.META).mkdir()  # reading a directory raises OSError (IsADirectoryError)
    old_entry = store4.root / "m" / "L0" / "oldfmt"
    old_entry.mkdir(parents=True)
    (old_entry / cache.META).write_text('{"fields": {"format": 1}}')

    store4._touch(bad_json_entry)  # suppresses ValueError
    store4._touch(missing_entry)  # suppresses OSError
    entries = store4.entries()
    assert (no_used_entry, (no_used_entry / cache.META).stat().st_size, "") in entries
    assert (
        used_entry,
        (used_entry / cache.META).stat().st_size,
        "2026-01-01T00:00:00+00:00",
    ) in entries
    rm_calls.clear()
    gone = store4._drop_old_formats()
    assert gone == [old_entry] and not old_entry.exists()
    assert rm_calls == [(old_entry, {"ignore_errors": True})]

    # _sweep: suppresses OSError, keeps st_nlink == 2, deletes st_nlink == 1.
    blobs4 = store4.root / cache.BLOBS
    blobs4.mkdir(exist_ok=True)
    orphan = blobs4 / "orphan.bin"
    orphan.write_bytes(b"o")
    linked = blobs4 / "linked.bin"
    linked.write_bytes(b"l")
    os.link(linked, store4.root / "keep_link.bin")
    (blobs4 / "dangling.bin").symlink_to(blobs4 / "nope")
    store4._sweep()
    assert not orphan.exists() and linked.exists()

    # evict(): exact size == max_bytes does not evict and returns []; passes ignore_errors=True.
    store5 = cache.ConversionCache(tmp_path / "c5")
    e1 = store5.get(_key(layer=1), build, check).parent
    e2 = store5.get(_key(layer=2), build, check).parent
    store5.max_bytes = store5.size()
    assert store5.evict() == [] and e1.exists() and e2.exists()
    store5.max_bytes = store5.size() - 1
    rm_calls.clear()
    evicted = store5.evict()
    assert len(evicted) == 1 and all(kw == {"ignore_errors": True} for _, kw in rm_calls)
