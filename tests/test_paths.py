def test_cache_file_usable_needs_a_file_with_bytes(tmp_path):
    from openinterpretability.core.paths import cache_file_usable

    empty = tmp_path / "e.json"
    empty.write_text("")
    full = tmp_path / "f.json"
    full.write_text("0")  # one byte is enough
    assert not cache_file_usable(empty)
    assert not cache_file_usable(tmp_path / "missing.json")
    assert not cache_file_usable(tmp_path)
    assert cache_file_usable(full)
