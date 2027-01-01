"""The ANE scan backend's limits, failures and uncached builds, with Core ML replaced."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.ane import backend, cache
from openinterpretability.harness.scanning.scan_backend import AneError
from tests.test_ane import tiny_qwen2

__all__ = ["tiny_qwen2"]  # the fixture, used by name below


@pytest.fixture
def small_shapes(monkeypatch):
    monkeypatch.setattr(backend, "SEQS", (16, 32, 64))
    monkeypatch.setattr(backend, "SHAPE_TOKENS", 64)


def test_a_piece_longer_than_the_largest_shape_keeps_the_scan_on_torch(tiny_qwen2, small_shapes):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)
    assert ane.prepare([10, 100], 1, 256) == "a piece has 100 tokens, more than the ANE's 64"


def test_a_loaded_pass_counts_as_cached_and_no_cache_holds_nothing(tiny_qwen2, small_shapes):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)
    assert ane._cached(1, 4, 16) is False  # the cache is turned off
    ane._loaded[(1, 4, 16)] = []
    assert ane._cached(1, 4, 16) is True


def test_a_batch_wider_than_every_shape_is_refused(tiny_qwen2, small_shapes):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)
    batch = SimpleNamespace(ids=torch.zeros((1, 100), dtype=torch.long), pieces=[0])
    with pytest.raises(ValueError, match="no ANE shape holds 100 tokens"):
        ane.batch_acts(batch, 1)


def test_a_core_ml_failure_in_a_batch_is_an_ane_error(tiny_qwen2, small_shapes, monkeypatch):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)

    def compiled(*args):
        raise RuntimeError("the stream was reset")

    monkeypatch.setattr(ane, "compiled", compiled)
    batch = SimpleNamespace(ids=torch.zeros((2, 10), dtype=torch.long), pieces=[0, 1])
    with pytest.raises(AneError, match="RuntimeError: the stream was reset"):
        ane.batch_acts(batch, 1)


@pytest.fixture
def fake_core_ml(monkeypatch):
    """Core ML replaced: a build writes a folder, and a prediction returns ``out[0]``."""
    out = [None]

    def compile_to(net, sample, dest):
        dest.mkdir(parents=True)
        (dest / "weights.bin").write_bytes(b"w")

    monkeypatch.setattr(backend.convert, "compile_to", compile_to)
    monkeypatch.setattr(backend.convert, "load", lambda path: path)
    monkeypatch.setattr(backend.convert, "feed", lambda extra: extra)
    monkeypatch.setattr(backend.convert, "predict", lambda model, x, extra: out[0])
    return out


def test_without_the_cache_a_chunk_is_built_in_a_scratch_folder_and_close_deletes_it(
    tiny_qwen2, fake_core_ml, monkeypatch
):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)
    # Use ref != 1 so pow(2)->pow(3) and / -> * change the relative RMS error.
    net, x, ref = SimpleNamespace(extra={}), torch.zeros(2, 4), torch.full((2, 4), 2.0)
    fake_core_ml[0] = ref * (1 + cache.MAX_ERROR)  # exact MAX_ERROR must pass (<=, not <)
    checked_paths = []
    real_load = backend.convert.load
    monkeypatch.setattr(
        backend.convert, "load", lambda path: checked_paths.append(path) or real_load(path)
    )
    rm_calls = []
    real_rmtree = backend.shutil.rmtree
    monkeypatch.setattr(
        backend.shutil, "rmtree", lambda p, **kw: rm_calls.append(kw) or real_rmtree(p, **kw)
    )
    path = ane._get({}, net, x, ref)
    assert path.name == "model.mlmodelc" and (path / "weights.bin").exists()
    assert path.parent.name.startswith("openinterpretability-ane-")
    assert checked_paths == [path]
    assert ane._scratch == [path.parent]
    ane.close()
    assert not path.parent.exists() and ane._scratch == []
    assert rm_calls == [{"ignore_errors": True}]


def test_without_the_cache_a_chunk_far_from_fp32_is_rejected(tiny_qwen2, fake_core_ml):
    ane = backend.AneScan(tiny_qwen2, "tiny", None, None)
    # ref=2.0 so pow(2)->pow(3) changes relative RMS error from 1.0000 to 0.7071.
    net, x, ref = SimpleNamespace(extra={}), torch.zeros(2, 4), torch.full((2, 4), 2.0)
    fake_core_ml[0] = ref * 2  # relative error 1.0000
    with pytest.raises(cache.ConversionRejected, match="relative error 1.0000 is more than"):
        ane._get({}, net, x, ref)
    # Exact MAX_ERROR passes _uncached (<=, not <).
    ok = ane._uncached(lambda p: p.mkdir(parents=True), lambda _p: cache.MAX_ERROR)
    assert ok.exists()
    ane.close()
    assert ane._scratch == []


@pytest.fixture
def torch_core_ml(monkeypatch):
    """Core ML replaced by the torch chunk itself: a build saves ``net``, a load gets it back.

    A prediction runs the chunk with its other inputs given by position, as the traced
    model gets them. Each build is counted in the returned list.
    """
    nets, built = {}, []

    def compile_to(net, sample, dest):
        dest.mkdir(parents=True)
        (dest / "net").write_text(str(len(nets)))
        nets[str(len(nets))] = net
        built.append(net)

    def predict(model, x, extra):
        with torch.no_grad():
            return model(x, *extra.values())

    monkeypatch.setattr(backend.convert, "compile_to", compile_to)
    monkeypatch.setattr(backend.convert, "load", lambda path: nets[(path / "net").read_text()])
    monkeypatch.setattr(backend.convert, "feed", lambda extra: extra)
    monkeypatch.setattr(backend.convert, "predict", predict)
    return built


def test_a_chain_of_chunks_is_built_into_the_cache_and_matches_torch(
    tiny_qwen2, small_shapes, torch_core_ml, monkeypatch, tmp_path
):
    from openinterpretability.harness.ane import chunks
    from openinterpretability.harness.hooks import NeuronHookRunner
    from openinterpretability.harness.scanning.scan import cut_pieces, layer_chunks
    from tests.conftest import FakeTokenizer
    from tests.test_agents import TEXTS

    monkeypatch.setattr(chunks, "CHUNK_BYTES", 1)  # every layer its own chunk
    runner = NeuronHookRunner(tiny_qwen2, FakeTokenizer())
    pieces = list(cut_pieces(runner.tokenizer, TEXTS, None, None))
    want = list(layer_chunks(runner, pieces, 1, 64))
    ane = backend.AneScan(tiny_qwen2, "tiny-qwen2", None, cache.ConversionCache(tmp_path))
    got = list(ane.chunks(runner, pieces, 1, 64))
    assert [c.lengths for c in got] == [c.lengths for c in want]
    assert [c.pieces for c in got] == [c.pieces for c in want]
    assert all(torch.equal(g.ids, w.ids) for g, w in zip(got, want, strict=True))
    assert all(torch.equal(g.positions, w.positions) for g, w in zip(got, want, strict=True))
    assert all(torch.equal(g.counted, w.counted) for g, w in zip(got, want, strict=True))
    acts, ref = torch.cat([c.acts for c in got]), torch.cat([c.acts for c in want])
    assert float((acts - ref).norm() / ref.norm()) < 1e-4
    assert [net.resid_out for net in torch_core_ml] == [True, False]  # one build per chunk
    assert all(len(paths) == 2 for paths in ane.paths.values())
    assert all(path.parent.joinpath(cache.META).exists() for path in ane.paths[(1, 4, 16)])

    again = backend.AneScan(tiny_qwen2, "tiny-qwen2", None, cache.ConversionCache(tmp_path))
    assert again.compiled(1, 4, 16) and len(torch_core_ml) == 2  # read from the cache
    assert again.paths[(1, 4, 16)] == ane.paths[(1, 4, 16)]


def test_ready_in_time_fast_thread_kwargs_and_timeout(monkeypatch):
    # Dedicated fast test without a model fixture.
    # Runs first in mutmut so broken Thread targets fail in 0.01s instead of 150s.
    import threading

    monkeypatch.setenv(backend.PREPARE_ENV, "0.0002")  # 0.012 s
    thread_kw = []
    wait_timeouts = []
    real_thread = threading.Thread
    real_wait = threading.Event.wait

    def spy_thread(*args, **kwargs):
        thread_kw.append(kwargs)
        return real_thread(*args, **kwargs)

    def spy_wait(self, timeout=None):
        wait_timeouts.append(timeout)
        return real_wait(self, timeout=timeout)

    monkeypatch.setattr(backend.threading, "Thread", spy_thread)
    monkeypatch.setattr(threading.Event, "wait", spy_wait)
    ane_ok = backend.AneScan(SimpleNamespace(), "tiny", None, None)
    monkeypatch.setattr(ane_ok, "compiled", lambda *a: None)
    assert ane_ok._ready_in_time(0, [(4, 16)]) is None
    assert len(thread_kw) == 1 and callable(thread_kw[0].get("target"))
    assert thread_kw[0].get("daemon") is True and thread_kw[0].get("name") == "ane-prepare"
    assert wait_timeouts[-1] == pytest.approx(0.0002 * 60)

    ane_fail = backend.AneScan(SimpleNamespace(), "tiny", None, None)
    monkeypatch.setattr(
        ane_fail, "compiled", lambda *a: (_ for _ in ()).throw(ValueError("bad shape"))
    )
    assert ane_fail._ready_in_time(0, [(4, 16)]) == "its conversion failed (ValueError: bad shape)"


def test_ready_in_time_timeout_sets_broken(monkeypatch):
    import time

    monkeypatch.setenv(backend.PREPARE_ENV, "0.0002")  # 0.012 s
    ane_slow = backend.AneScan(SimpleNamespace(), "tiny", None, None)
    monkeypatch.setattr(ane_slow, "compiled", lambda *a: time.sleep(0.1))
    assert "took more than 0.0002 minutes" in ane_slow._ready_in_time(0, [(4, 16)])


def test_ane_scan_init_longest_memory_fields_and_needed_shapes(
    tiny_gpt2, tiny_qwen2, small_shapes, monkeypatch, tmp_path
):
    from openinterpretability.harness.ane import chunks
    from openinterpretability.harness.runtime import memory

    # __init__ flags and longest() across n_positions, max_position_embeddings, and neither.
    ane = backend.AneScan(tiny_qwen2, "tiny", "rev1", None)
    assert ane.used is False and ane.broken is None
    m_pos = SimpleNamespace(config=SimpleNamespace(n_positions=32))
    m_max = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
    m_none = SimpleNamespace(config=SimpleNamespace())
    assert backend.AneScan(m_pos, "m", None, None).longest() == 32
    assert backend.AneScan(m_max, "m", None, None).longest() == 32
    assert backend.AneScan(m_none, "m", None, None).longest() == 64

    # _prepare empty lengths default=0 when needed_shapes returns None.
    monkeypatch.setattr(backend, "needed_shapes", lambda *a: None)
    assert "a piece has 0 tokens" in ane._prepare([], 0, 64)
    monkeypatch.undo()
    monkeypatch.setattr(backend, "SEQS", (16, 32, 64))
    monkeypatch.setattr(backend, "SHAPE_TOKENS", 64)

    # _memory_short: passes "cpu", exact need <= have returns None, exact GB formatting above have.
    avail_devs = []
    largest = chunks.chunk_bytes(tiny_qwen2, 0, 1)
    need = int(largest * backend.CONVERSION_OVERHEAD)

    def fake_avail(dev=None):
        avail_devs.append(dev)
        return need

    monkeypatch.setattr(memory, "available_bytes", fake_avail)
    assert ane._memory_short(1) is None and avail_devs == ["cpu"]
    # Scale up with fake chunk_bytes so GB numbers are distinct and non-zero.
    gb = 2**30
    monkeypatch.setattr(chunks, "chunk_bytes", lambda *a: 2 * gb)
    monkeypatch.setattr(memory, "available_bytes", lambda dev=None: 3 * gb)
    expected_need = int(2 * gb * backend.CONVERSION_OVERHEAD)
    assert ane._memory_short(1) == (
        f"converting it needs about {expected_need / gb:.1f} GB and {3 * gb / gb:.1f} GB is free"
    )
    monkeypatch.undo()
    monkeypatch.setattr(backend, "SEQS", (16, 32, 64))
    monkeypatch.setattr(backend, "SHAPE_TOKENS", 64)

    # _cached, _entry, compiled, _build: exact fields, revision, seeded x, and GPT-2 start handling.
    store = cache.ConversionCache(tmp_path)
    monkeypatch.setattr(chunks, "CHUNK_BYTES", 1)
    seen_fields, seen_parts, seen_compile, seen_shapes = [], [], [], []
    real_fields, real_part = backend.fields, chunks.part
    real_shape_inputs = backend.shape_inputs

    def spy_fields(*a):
        seen_fields.append(a)
        return real_fields(*a)

    def spy_part(*a):
        seen_parts.append(a)
        return real_part(*a)

    def fake_compile(net, sample, dest):
        seen_compile.append((net.start, sample.clone()))
        dest.mkdir(parents=True)
        (dest / "weights.bin").write_bytes(b"w")

    def spy_shape_inputs(*a):
        seen_shapes.append(a)
        return real_shape_inputs(*a)

    monkeypatch.setattr(backend, "fields", spy_fields)
    monkeypatch.setattr(chunks, "part", spy_part)
    monkeypatch.setattr(backend.convert, "compile_to", fake_compile)
    monkeypatch.setattr(backend.convert, "load", lambda p: p)
    monkeypatch.setattr(backend.convert, "feed", lambda ex: ex)
    monkeypatch.setattr(backend, "shape_inputs", spy_shape_inputs)
    # Return ref-shaped zeros so _get check passes for both chunks.
    monkeypatch.setattr(
        backend.convert,
        "predict",
        lambda m, x, ex: torch.zeros(x.shape[0], x.shape[1], 32),
    )
    ane_g = backend.AneScan(tiny_gpt2, "tiny-gpt2", "rev-9", store)
    # Verify _cached passes rows & seq to _entry, and _entry forwards exact fields.
    assert ane_g._cached(1, 4, 16) is False
    assert seen_fields[0] == ("tiny-gpt2", "rev-9", 0, 4, 16, 0, True)

    seen_fields.clear()
    monkeypatch.setattr(
        store,
        "get",
        lambda kf, b, c: (
            b(store.path(kf) / cache.MODEL)
            or (store.path(kf) / cache.META).write_text("{}")
            or (store.path(kf) / cache.MODEL)
        ),
    )
    ane_g.compiled(1, 4, 16)
    assert seen_parts == [
        (tiny_gpt2, "tiny-gpt2", "rev-9", 0, 0),
        (tiny_gpt2, "tiny-gpt2", "rev-9", 1, 1),
    ]
    assert seen_fields == [
        ("tiny-gpt2", "rev-9", 0, 4, 16, 0, True),
        ("tiny-gpt2", "rev-9", 1, 4, 16, 1, False),
        ("tiny-gpt2", "rev-9", 0, 4, 16, 0, True),
        ("tiny-gpt2", "rev-9", 1, 4, 16, 1, False),
    ]
    want_x = torch.randint(
        0, tiny_gpt2.config.vocab_size, (4, 16), generator=torch.Generator().manual_seed(2)
    )
    assert seen_compile[0][0] == 0 and torch.equal(seen_compile[0][1], want_x)
    assert [a[2] for a in seen_shapes] == [0, 1]
    assert ane_g._cached(1, 4, 16) is True
    ane_g._loaded.clear()
    assert ane_g._cached(1, 4, 16) is True  # found on disk through _entry

    # needed_shapes advances start += size across 3 batches of distinct lengths.
    assert backend.needed_shapes([10, 10, 20, 20, 50], 40, 64) == {(4, 16), (2, 32), (1, 64)}
