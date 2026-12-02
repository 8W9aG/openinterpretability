"""The test session hides the machine's GPU unless asked (#8326)."""

from __future__ import annotations

import os

import torch

from tests.conftest import TEST_GPU_ENV


def test_the_session_hides_the_gpu_unless_asked():
    if os.environ.get(TEST_GPU_ENV):
        return  # asked: the GPU stays visible, for tests/test_cuda_streaming.py
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert not torch.cuda.is_available()


def test_an_optimizer_step_creates_no_cuda_context():
    # Adam.step asks for the current accelerator stream, which used to start CUDA (#8326).
    weight = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.Adam([weight], lr=0.1)
    weight.sum().backward()
    optimizer.step()
    assert os.environ.get(TEST_GPU_ENV) or not torch.cuda.is_initialized()
