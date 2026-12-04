"""A model's architecture with fresh weights: the null of a model that learned nothing."""

from __future__ import annotations

from typing import Any

import torch

from openinterpretability.harness.hooks import NeuronHookRunner


def random_init_runner(
    model_name: str,
    tokenizer: Any,
    seed: int,
    device: str | torch.device,
    revision: str | None = None,
) -> NeuronHookRunner:
    """Return the architecture of ``model_name`` at ``revision``, with fresh weights from ``seed``.

    The weights come from the architecture's own initialiser (``from_config``). They are
    float32 always. Without ``dtype``, ``from_config`` uses the dtype of the config, which is
    bfloat16 for Qwen2.5. In bfloat16 the fresh residual stream rounds away the token's
    embedding, which is about 2% of its norm (#3559). Use it as the null of a model that
    learned nothing (#3202, #3559).

    Args:
        model_name: The Hugging Face model whose config gives the architecture.
        tokenizer: The tokenizer to attach to the runner, usually the trained model's.
        seed: The torch seed of the fresh weights.
        device: The device to put the model on.
        revision: The Hugging Face commit of the config. None means the default branch.

    Returns:
        A runner over the fresh model, in eval mode, on ``device``.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    return NeuronHookRunner(model.to(device).eval(), tokenizer)
