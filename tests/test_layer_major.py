"""Layer-major passes over a streamed model: the same results, fewer reads of the layers."""

import threading

import pytest
import torch

from openinterpretability.harness.hooks import ablate_pole
from openinterpretability.harness.runtime import memory
from openinterpretability.harness.runtime.layer_major import map_layer_major

TEXTS = [f"text {i} " + "abc" * i for i in range(10)]


def _bounded(fn, seconds: float = 10.0):
    """Run ``fn`` in a daemon thread so a deadlocked scheduler fails fast."""
    out: list = []
    err: list[BaseException] = []

    def run():
        try:
            out.append(fn())
        except BaseException as exc:
            err.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"deadlocked after {seconds}s")
    if err:
        raise err[0]
    return out[0]


@pytest.fixture
def runners(tiny_gpt2, tmp_path, monkeypatch):
    """The tiny GPT-2 loaded whole and streamed from disk."""
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    tiny_gpt2.save_pretrained(tmp_path / "gpt2")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def load(mode):
        memory.request(mode)
        try:
            model = memory.load_causal_lm(str(tmp_path / "gpt2"), "cpu", torch.float32, None)
        finally:
            memory.request("auto")
        return NeuronHookRunner(model.eval().requires_grad_(False), FakeTokenizer())

    return load("normal"), load("stream")


def _reads(monkeypatch) -> list[str]:
    """Every tensor read from the checkpoint, by name."""
    reads: list[str] = []
    real = memory.OpenCheckpoint.__getitem__

    def counted(self, key):
        reads.append(key)
        return real(self, key)

    monkeypatch.setattr(memory.OpenCheckpoint, "__getitem__", counted)
    return reads


def _two_passes(runner, text: str) -> tuple[float, float]:
    """A pass that stops at layer 1, then a whole pass that ablates on some items only."""
    peak = runner.max_pole_strength(text, 1, 7, "positive")
    ablate = {0: ablate_pole(3, "positive")} if len(text) % 2 else None
    logits = runner.run_with_interventions([text], ablate)
    return peak, float(logits.double().sum())


def test_layer_major_passes_measure_the_same_and_read_fewer_layers(runners, monkeypatch):
    whole, streamed = runners
    expected = [_two_passes(whole, t) for t in TEXTS]
    reads = _reads(monkeypatch)
    in_order = [_two_passes(streamed, t) for t in TEXTS]
    read_in_order = len(reads)
    reads.clear()
    layer_major = _bounded(
        lambda: map_layer_major(streamed, lambda t: _two_passes(streamed, t), TEXTS)
    )
    # Each pass computes what it computes alone, so not even rounding changes. A hook
    # registered for one item (the ablation) doesn't touch another item's pass.
    assert layer_major == in_order == expected
    assert len(reads) * 4 < read_in_order  # each layer read once per sweep, not per pass
    assert streamed.layer_loads <= 2 * streamed.n_layers  # two sweeps: one per pass


def test_an_item_that_fails_raises_in_the_caller(runners):
    _, streamed = runners

    def fn(text):
        if text == TEXTS[3]:
            raise ValueError("item 3")
        return _two_passes(streamed, text)

    with pytest.raises(ValueError, match="item 3"):
        _bounded(lambda: map_layer_major(streamed, fn, TEXTS))
    # The scheduler is gone: the model streams pass by pass again.
    assert _two_passes(streamed, TEXTS[0]) == _two_passes(runners[0], TEXTS[0])


def test_a_layer_read_that_fails_raises_in_the_caller_and_does_not_hang(runners, monkeypatch):
    # A read of a streamed layer can raise, for example a CUDA out-of-memory error on a
    # full GPU. The other passes must not wait for that layer forever (#13295).
    whole, streamed = runners
    real = memory.OpenCheckpoint.__getitem__
    reads = [0]

    def failing(self, key):
        reads[0] += 1
        if reads[0] == 5:
            raise RuntimeError("CUDA out of memory")
        return real(self, key)

    monkeypatch.setattr(memory.OpenCheckpoint, "__getitem__", failing)
    with pytest.raises(RuntimeError, match="out of memory"):
        _bounded(lambda: map_layer_major(streamed, lambda t: _two_passes(streamed, t), TEXTS))
    # No layer stays loaded: the model streams pass by pass again, with the same result.
    assert _two_passes(streamed, TEXTS[0]) == _two_passes(whole, TEXTS[0])


def test_a_loop_inside_a_running_one_runs_in_order(runners):
    _, streamed = runners

    def outer(text):
        return map_layer_major(streamed, lambda t: _two_passes(streamed, t), [text, text + "z"])

    nested = _bounded(lambda: map_layer_major(streamed, outer, TEXTS[:4]))
    whole = runners[0]
    assert nested == [[_two_passes(whole, t), _two_passes(whole, t + "z")] for t in TEXTS[:4]]


def test_a_model_that_fits_runs_the_loop_in_order(runners):
    whole, _ = runners
    assert _bounded(lambda: map_layer_major(whole, lambda t: _two_passes(whole, t), TEXTS)) == [
        _two_passes(whole, t) for t in TEXTS
    ]
    assert not hasattr(whole, "layer_loads")


def test_rescoring_a_streamed_scan_reads_each_layer_once(runners, monkeypatch):
    from openinterpretability.harness.scanning import scan_backend

    whole, streamed = runners
    texts = TEXTS * 4  # 40 pieces: three passes of RESCORE_BATCH
    want = scan_backend._measure(whole, 1, 7, "positive")(texts)
    got = _bounded(lambda: scan_backend._measure(streamed, 1, 7, "positive")(texts))
    assert got == want
    assert streamed.layer_loads <= streamed.n_layers  # one sweep for all three passes


def _patch_ops():
    """A bias edit, gated added neurons and an added layer that reads another hook point.

    Each one hands a tensor from one hook to a later hook of the same pass (#10165).
    """
    from openinterpretability.patches.schema import Op, ref
    from openinterpretability.patches.tensors import put_tensor

    torch.manual_seed(7)
    d, t = 32, lambda *shape: put_tensor(torch.randn(*shape))
    gate = {"function": {"kind": "linear_probe", "input": "blocks.0.hook_resid_post",
                         "w": t(d), "b": 0.0}, "output": "soft"}  # fmt: skip
    ops = [
        Op(op_id="g", type="gate", params=gate),
        Op(op_id="b", type="dense_add", targets=["blocks.1.mlp.b_out"], params={"delta": t(d)}),
        Op(op_id="n", type="add_neurons", targets=["blocks.1.mlp.hook_out"], gate="g",
           params={"W_in": t(4, d), "W_out": t(d, 4)}),
        Op(op_id="l", type="add_layer", targets=["blocks.1.hook_resid_post"],
           params={"W1": t(8, d), "W2": t(d, 8), "input": "blocks.0.hook_resid_post"}),
    ]  # fmt: skip
    return [(ref("p", op.op_id), op) for op in ops]


def test_a_patch_on_a_streamed_model_reads_as_on_the_whole_model(runners, tmp_path, monkeypatch):
    from openinterpretability.patches.apply import applied

    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))
    whole, streamed = runners
    ops = _patch_ops()
    same = [f"word {c} abcabc" for c in "abcdef"]  # texts of the same length
    texts = same + TEXTS  # and texts of different lengths

    def read(runner, text):
        return runner.run_with_interventions([text], None).double()

    with applied(whole.model, ops):
        expected = [read(whole, text) for text in texts]
    base = [read(whole, text) for text in texts]
    with applied(streamed.model, ops):
        got = _bounded(lambda: map_layer_major(streamed, lambda t: read(streamed, t), texts))
    assert streamed.layer_loads <= streamed.n_layers  # the passes ran at once
    for want, have, unpatched in zip(expected, got, base, strict=True):
        assert not torch.allclose(want, unpatched)  # the patch acts on each text
        assert torch.equal(have, want)
