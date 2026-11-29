"""The bound on the macOS cache of compiled Core ML models (#7552)."""

import os

from openinterpretability.harness.ane import bundles
from openinterpretability.harness.ane.bundles import prune

DAY = 86400
NOW = 1_800_000_000.0


def _file(path, age_days, data=b"x" * 10):
    """Write ``data`` at ``path``, last changed ``age_days`` before NOW, with its folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    when = NOW - age_days * DAY
    os.utime(path, (when, when))
    for folder in path.parents:
        if folder.name in ("cache", "elsewhere"):  # the folders under tmp_path
            break
        os.utime(folder, (when, when))


def test_a_cache_inside_its_limit_is_left_alone(tmp_path):
    _file(tmp_path / "cache" / "old" / "model", 10)
    assert prune(tmp_path / "cache", max_bytes=10, days=2, now=NOW) == []
    assert (tmp_path / "cache" / "old" / "model").exists()


def test_old_bundles_go_whole_and_new_ones_stay(tmp_path):
    cache = tmp_path / "cache"
    _file(cache / "a" / "old" / "weights" / "w.bin", 5)
    _file(cache / "a" / "old" / "plan", 5)
    _file(cache / "a" / "new" / "plan", 0)
    _file(cache / "b" / "plan", 3)
    _file(cache / "0-loose", 5)  # a file sorted before the folders is passed over
    _file(cache / "c" / "plan", 1)  # newer than the cutoff
    gone = prune(cache, max_bytes=9, days=2, now=NOW)
    assert sorted(gone) == [cache / "a" / "old", cache / "b"]
    assert sorted(p.name for p in cache.iterdir()) == ["0-loose", "a", "c"]
    assert (cache / "a" / "new" / "plan").exists()


def test_a_folder_with_one_new_file_stays(tmp_path):
    cache = tmp_path / "cache"
    _file(cache / "bundle" / "old", 5)
    _file(cache / "bundle" / "new", 0)
    assert prune(cache, max_bytes=0, days=2, now=NOW) == []
    assert (cache / "bundle" / "old").exists()  # a bundle never loses a part


def test_files_and_links_at_a_level_are_left(tmp_path):
    cache = tmp_path / "cache"
    _file(cache / "loose", 5)
    _file(tmp_path / "elsewhere" / "data", 5)
    (cache / "link").symlink_to(tmp_path / "elsewhere")
    assert prune(cache, max_bytes=0, days=2, now=NOW) == []
    assert (tmp_path / "elsewhere" / "data").exists()


def test_a_missing_cache_and_the_default_clock(tmp_path):
    assert prune(tmp_path / "missing", max_bytes=0, days=2) == []
    _file(tmp_path / "cache" / "b" / "plan", 0)
    assert prune(tmp_path / "cache", max_bytes=0, days=2) == []  # NOW is in the past


def test_the_bound_runs_once_with_its_limits_from_the_environment(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bundles, "_bounded", False)
    monkeypatch.setattr(bundles, "bundle_cache", lambda: tmp_path)
    monkeypatch.setattr(bundles, "prune", lambda *a: calls.append(a) or [tmp_path])
    monkeypatch.setenv(bundles.GB_ENV, "0.5")
    monkeypatch.setenv(bundles.DAYS_ENV, "7")
    assert bundles.bound() == [tmp_path]
    assert bundles.bound() == []
    assert calls == [(tmp_path, 2**29, 7.0)]
    monkeypatch.setattr(bundles, "_bounded", False)
    monkeypatch.delenv(bundles.GB_ENV)
    monkeypatch.delenv(bundles.DAYS_ENV)
    bundles.bound()
    assert calls[-1] == (tmp_path, int(20 * 2**30), 2.0)


def test_the_default_folder_is_macos_cache_for_python(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    want = tmp_path / "Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache"
    assert bundles.bundle_cache() == want


def test_the_cutoff_is_exactly_days_before_now(tmp_path):
    cache = tmp_path / "cache"
    _file(cache / "at" / "plan", 2)  # exactly 2 days old: not older than the cutoff
    _file(cache / "past" / "plan", 2 + 1 / DAY)  # one second older
    assert prune(cache, max_bytes=0, days=2, now=NOW) == [cache / "past"]


def test_a_bundle_that_cant_be_removed_raises_nothing(tmp_path):
    cache = tmp_path / "cache"
    _file(cache / "old" / "locked" / "plan", 5)
    locked = cache / "old" / "locked"
    locked.chmod(0o500)  # its file can't be deleted, as while another process holds it
    try:
        assert prune(cache, max_bytes=0, days=2, now=NOW) == [cache / "old"]
    finally:
        locked.chmod(0o700)
