"""Weight ops on a CUDA model give the CPU's logits (patches/deltas.py, #15125).

These run only where CUDA is available, and only with OPENINTERPRETABILITY_TEST_GPU=1: the
test session hides the GPU otherwise (tests/conftest.py, #8326). CI's runners have no GPU.
"""

import pytest
import torch

from openinterpretability.patches.apply import FLOAT32_NOISE
from tests.test_patches import IDS, tensor_store
from tests.test_patches_apply import _gpt2, _logits, _raw, _weight_op

__all__ = ["tensor_store"]  # the fixture, used by name below

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU and OPENINTERPRETABILITY_TEST_GPU=1"
)


@pytest.mark.parametrize(("kind", "shapes", "params"), [
    ("dense_add", {"delta": (8, 32)}, {}),
    ("lowrank_add", {"A": (2, 32), "B": (8, 2)}, {}),
    ("sparse_add", {"values": (2, 32)}, {"axis": "row", "index": [1, 5]}),
    ("sparse_add", {"values": (8, 2)}, {"axis": "col", "index": [3, 30]}),
    ("replace", {"value": (8, 32)}, {}),
    ("scale", {}, {"factor": 0.25}),
])  # fmt: skip
def test_a_weight_op_on_cuda_gives_the_cpus_logits(tensor_store, kind, shapes, params):
    model = _gpt2()
    torch.manual_seed(2)
    ops = _raw(_weight_op(kind, **params, **{k: torch.randn(s) for k, s in shapes.items()}))
    base, on_cpu = _logits(model, []), _logits(model, ops)
    assert (on_cpu - base).abs().max() > 100 * FLOAT32_NOISE  # the op moves the logits
    on_cuda = _logits(model.to("cuda"), ops, ids=IDS.to("cuda"))
    assert on_cuda.device.type == "cuda"
    assert (on_cuda.cpu() - on_cpu).abs().max() <= FLOAT32_NOISE
