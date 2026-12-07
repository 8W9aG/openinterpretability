"""Dictionary site hooks: a read-only residual hook and an unknown site."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.sites import normalize_without_affine, site_hooks
from tests.conftest import FakeTokenizer


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def test_a_residual_hook_that_returns_nothing_leaves_the_forward_unchanged(runner):
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        plain = runner.model(ids).logits
    seen = []
    handles = site_hooks(runner, 1, "resid_post", lambda x, out: seen.append(x.shape))
    try:
        with torch.no_grad():
            hooked = runner.model(ids).logits
    finally:
        for h in handles:
            h.remove()
    assert seen == [torch.Size([1, 4, 32])]
    torch.testing.assert_close(hooked, plain)


def test_an_unknown_site_is_an_error(runner):
    with pytest.raises(ValueError, match="unknown dictionary site 'nowhere'"):
        site_hooks(runner, 0, "nowhere", lambda x, out: None)


def test_normalize_without_affine_uses_variance_epsilon_and_default():
    x = torch.tensor([[3.0, 3.0]])
    # With variance_epsilon=7.0, rms = sqrt(9 + 7) = 4, so normalized values are 3 / 4 = 0.75.
    rms_norm = SimpleNamespace(variance_epsilon=7.0)
    torch.testing.assert_close(normalize_without_affine(rms_norm, x), torch.tensor([[0.75, 0.75]]))
    # Without eps or variance_epsilon, falls back to 1e-6.
    bare_norm = SimpleNamespace()
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(normalize_without_affine(bare_norm, x), expected)
    # LayerNorm forwards its own eps rather than layer_norm's 1e-5 default.
    ln = torch.nn.LayerNorm(2, eps=3.0)
    z = torch.tensor([[1.0, 3.0]])
    # Mean is 2.0, variance is 1.0, so denom is sqrt(1 + 3) = 2 -> [-0.5, 0.5].
    torch.testing.assert_close(normalize_without_affine(ln, z), torch.tensor([[-0.5, 0.5]]))
