"""The staged sister search over model pairs (harness/sister_passes.py)."""

import copy
import random

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts import sister_passes
from openinterpretability.harness.readouts.sister_passes import Job, search
from openinterpretability.harness.readouts.sisters import find_sisters
from tests.conftest import FakeTokenizer
from tests.test_sisters import _same
from tests.test_wiring import qwen_runner  # noqa: F401  (fixture)

UNITS = [(1, 5, "positive"), (2, 11, "negative"), (0, 3, "positive")]


@pytest.fixture
def texts():
    rng = random.Random(0)
    return ["".join(rng.choice("abcdefghijklmno") for _ in range(30)) for _ in range(8)]


def _pair(qwen_runner):  # noqa: F811
    other = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    runners = {"q": qwen_runner, "t": other}
    return runners, (lambda name, revision: runners[name])


def test_rotations_of_several_layers_in_one_pass_match_the_search_per_pair(
    qwen_runner,  # noqa: F811
    texts,
):
    runners, load = _pair(qwen_runner)
    job = Job(("q", None), ("t", None), UNITS, other_name="t")
    search([job], load, texts, k=3, batch_tokens=64)
    assert len({m[0].layer for m in job.matches}) > 1  # the rotations span several layers
    found, tokens = find_sisters(runners["q"], runners["t"], UNITS, texts, other_name="t", k=3)
    _same(job.found, found)
    assert job.tokens == tokens


def test_freeing_memory_empties_only_the_caches_of_present_devices(monkeypatch):
    events = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: events.append("mps"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("cuda_sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cuda_empty"))
    cases = (
        (False, 1, False, False),
        (True, 0, False, False),
        (False, 0, True, False),  # CUDA present, not initialized: do not touch GPU on CPU runs
        (True, 1, True, True),
    )
    for mps, alloc, cuda, init in cases:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda m=mps: m)
        monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda a=alloc: a)
        monkeypatch.setattr(torch.cuda, "is_available", lambda c=cuda: c)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda i=init: i)
        sister_passes._free()
    assert events == ["mps", "cuda_sync", "cuda_empty"]


def test_sister_passes_helper_boundaries_and_budget_packing(monkeypatch):

    from openinterpretability.harness.readouts.sisters import Tokens

    sp = sister_passes
    # _boundaries with empty ids on either side, even when ends are non-empty.
    assert sp._boundaries(Tokens([], [1, 2]), Tokens([1, 2], [1, 2])) == ([], [])
    assert sp._boundaries(Tokens([1, 2], [1, 2]), Tokens([], [1, 2])) == ([], [])

    # _cat handles None, zero-row tensors, zero-width non-empty tensors, and empty result width.
    assert sp._cat([None, torch.zeros(0, 3)], 3).shape == (0, 3)
    assert sp._cat([torch.ones(2, 3), None, torch.zeros(0, 3)], 3).shape == (2, 3)
    assert sp._cat([torch.ones(2, 0)], 0).shape == (2, 0)

    # _select and _split enforce matching lengths and long dtype on empty selection.
    empty_sel = sp._select([], [], [])
    assert empty_sel.dtype is torch.long and empty_sel.numel() == 0
    with pytest.raises(ValueError):
        sp._select([0], [[1]], [[1], [2]])
    with pytest.raises(ValueError):
        list(sp._split(torch.zeros(2, 1), [0], [1, 1]))

    # _take avoids copying identity selection and moves indices to rows.device.
    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    rows = torch.arange(6).reshape(3, 2)
    assert sp._take(rows, torch.tensor([0, 1, 2])) is rows
    assert sp._take(rows, torch.tensor([2, 0])).tolist() == [[4, 5], [0, 1]]
    assert sp._take(rows, torch.tensor([0, 1])).tolist() == [[0, 1], [2, 3]]
    assert sp._take(torch.empty(2, 2, device="meta"), torch.tensor([1])).device.type == "meta"

    # _job_groups and _groups pack up to exact budget, split above it, and handle 4+ items / empty.
    jobs = [
        Job(("a", None), ("b", None), [(0, 0, "positive"), (0, 1, "positive")], other_name="b")
        for _ in range(4)
    ]
    for j in jobs:
        j.match_units = [(0, 0, "positive")]
    j0, j1, j2, j3 = jobs
    assert sp._job_groups([], 10, 320, "forward") == []
    assert sp._job_groups([j0], 10, 100, "forward") == [[j0]]
    # Forward: each job needs 2 * 10 * 8 = 160 bytes; 320 holds [j0, j1] then [j2, j3].
    assert sp._job_groups(jobs, 10, 320, "forward") == [[j0, j1], [j2, j3]]
    assert sp._job_groups([j0, j1, j2], 10, 319, "forward") == [[j0], [j1], [j2]]
    # Backward: each job needs 1 * 10 * 8 = 80 bytes; 240 holds [j0, j1, j2] then [j3].
    assert sp._job_groups(jobs, 10, 240, "backward") == [[j0, j1, j2], [j3]]

    # _passes skips docs with empty ids or empty wanted positions.
    toks = [Tokens([], []), Tokens([1, 2], [1, 2])]
    assert list(sp._passes(None, toks, [[0], []], {0: None}, 16)) == []


def test_sister_passes_gather_and_stages_progress_revisions_and_devices(
    qwen_runner,  # noqa: F811
    texts,
    monkeypatch,
):
    from contextlib import contextmanager
    from types import SimpleNamespace

    sp = sister_passes
    # _gather: pad_token_id, fallback 0, attention_mask, meta device, empty rows, and early stop.
    seen_enc = []
    layers_ran = []

    class StubGather:
        def __init__(self, pad_id, device):
            self.tokenizer = SimpleNamespace(pad_token_id=pad_id)
            self.device = torch.device(device)
            self._hooks = {}

        def encode(self, enc):
            seen_enc.append(enc)
            return enc

        @contextmanager
        def hooks(self, h):
            self._hooks = h
            yield

        def forward(self, enc):
            b, seq = enc["input_ids"].shape
            for layer in (0, 1):
                layers_ran.append(layer)
                if layer in self._hooks:
                    self._hooks[layer](torch.empty(b, seq, 3, device=self.device))

    sp._gather(StubGather(7, "cpu"), [[1, 2], [3, 4, 5]], [[1], [1, 2]], {0: [1]})
    assert seen_enc[-1]["input_ids"].tolist() == [[1, 2, 7], [3, 4, 5]]
    assert seen_enc[-1]["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert layers_ran == [0]  # stopped at last = max(columns) == 0

    sp._gather(StubGather(None, "cpu"), [[1, 2], [3, 4, 5]], [[], []], {0: None})
    assert seen_enc[-1]["input_ids"].tolist() == [[1, 2, 0], [3, 4, 5]]

    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    orig_tensor = torch.tensor
    tensor_devices = []

    def spy_tensor(data, *args, **kwargs):
        if data == [0, 2]:
            tensor_devices.append(kwargs.get("device"))
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    monkeypatch.setattr(torch, "tensor", spy_tensor)
    meta_out = sp._gather(StubGather(0, "meta"), [[1, 2]], [[1]], {0: [0, 2]})
    assert meta_out[0].device.type == "meta" and meta_out[0].shape == (1, 2)
    assert tensor_devices == [torch.device("meta")]
    monkeypatch.setattr(torch, "tensor", orig_tensor)

    # Full search: default k=5, empty text readable count, source_revision, and progress ticks.
    runners, load = _pair(qwen_runner)
    monkeypatch.setattr(sp, "_revision", lambda r: "rev-abc")
    job = Job(("q", None), ("t", None), UNITS[:1], other_name="t")
    ticks = []
    search(
        [job], load, ["", *texts[:4]], batch_tokens=64, progress=lambda st, n: ticks.append((st, n))
    )
    assert len(job.found[UNITS[0]].matches) == 5
    assert job.source_revision == "rev-abc"
    assert job.check is not None and job.check_corr is None  # the check's sums are freed
    assert job.readable == sum(max(len(t) - 1, 0) for t in texts[:4])
    assert {st for st, _ in ticks} == {"source", "forward", "matches", "backward"}
    assert all(isinstance(n, int) and n > 0 for _, n in ticks)

    # _Stages edges: _sources, _incoming, _correlate columns/stage/device, _match_pass.
    stages = sp._Stages([job], load, [], 1, 16, 1024, None)
    stages.models[("q", None)] = sp._Model(
        tokens=[],
        units=UNITS[:1],
        series=[None, torch.tensor([[10.0], [20.0]])],
    )
    j = Job(("q", None), ("t", None), UNITS[:1], other_name="t")
    j.rows = [([0], [0]), ([0], [1])]  # doc 0 has series=None; doc 1 has rows[0]=[0], rows[1]=[1]
    j.match_units = [(0, 0, "positive"), (0, 1, "positive")]
    j.match_series = [None, None]
    assert stages._sources(j, [0], j.units).shape == (0, 1)
    assert stages._sources(j, [0, 1], j.units).tolist() == [[10.0]]
    assert stages._incoming(j, [0, 1], "backward").shape == (0, 2)

    # _correlate forwards exact columns = 2 * sum(widths), stage, and runner.device.
    jg_args = []
    corr_devices = []

    class SpyCorr:
        def __init__(self, n):
            self.n = 1

        def add_sources(self, x):
            corr_devices.append(x.device.type)

        def add_targets(self, layer, x, y):
            corr_devices.append(x.device.type)

    monkeypatch.setattr(
        sp, "_job_groups", lambda jobs, cols, b, st: jg_args.append((cols, st)) or [jobs]
    )
    monkeypatch.setattr(sp, "Correlations", SpyCorr)
    monkeypatch.setattr(sp, "_passes", lambda *a: [([1], {0: torch.empty(1, 2, device="meta")})])
    meta_runner = SimpleNamespace(n_layers=1, mlp_width=lambda _l: 3, device=torch.device("meta"))
    stages._correlate(meta_runner, [None, sp.Tokens([1, 2], [1, 2])], [j], "forward")
    assert jg_args == [(6, "forward")]
    assert corr_devices and all(d == "meta" for d in corr_devices)

    # _match_pass reads match and reference layers in one pass. It adds the covariance sums
    # on the runner's device. It rotates only the check layer of the check job.
    pass_cols = []
    added = []
    checked = []
    turned = []

    class SpyCov:
        def add(self, x, a):
            added.append((x.device.type, tuple(x.shape), tuple(a.shape)))

    class SpyCheck:
        def add_sources(self, xs):
            checked.append(xs.device.type)

        def add_targets(self, layer, xs, y):
            checked.append((layer, xs.device.type, y.device.type))

    j.by_layer = {1: [0]}
    j.rotated = {1: SpyCov()}
    j.check_layer, j.check_corr = 1, SpyCheck()
    monkeypatch.setattr(sp, "_split", lambda series, docs, counts: [])  # meta has no data
    monkeypatch.setattr(
        sp, "rotation", lambda name, layer, width: turned.append((name, layer)) or torch.eye(width)
    )
    monkeypatch.setattr(
        sp,
        "_passes",
        lambda r, toks, wanted, cols, bt: (
            pass_cols.append(set(cols))
            or [([1], {0: torch.empty(1, 3, device="meta"), 1: torch.empty(1, 3, device="meta")})]
        ),
    )
    stages._match_pass(meta_runner, [j], [sp.Tokens([], []), sp.Tokens([1, 2], [1, 2])])
    assert pass_cols == [{0, 1}]  # match_units' layer 0 and the reference layer 1, one pass
    assert added == [("meta", (1, 1), (1, 3))]
    assert checked == ["meta", (1, "meta", "meta")]
    assert turned == [("t", 1)]
    # Without a check job, no rotation is built.
    j.check_corr, added[:], turned[:] = None, [], []
    stages._match_pass(meta_runner, [j], [sp.Tokens([], []), sp.Tokens([1, 2], [1, 2])])
    assert turned == [] and len(added) == 1


def test_search_closes_streamed_checkpoints_after_each_stage(
    qwen_runner,  # noqa: F811
    texts,
    monkeypatch,
):
    runners, load = _pair(qwen_runner)
    closed = []
    monkeypatch.setattr(sister_passes, "close_checkpoint", lambda model: closed.append(model) or 0)
    job = Job(("q", None), ("t", None), UNITS[:1], other_name="t")
    search([job], load, texts[:4], k=2, batch_tokens=64)
    assert closed == [
        runners["q"].model,
        runners["t"].model,
        runners["t"].model,
        runners["q"].model,
    ]
