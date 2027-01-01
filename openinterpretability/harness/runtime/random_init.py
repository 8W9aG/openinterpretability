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
    embedding_from: torch.nn.Module | None = None,
) -> NeuronHookRunner:
    """Return the architecture of ``model_name`` at ``revision``, with fresh weights from ``seed``.

    The weights come from the architecture's own initialiser (``from_config``). They are
    float32 always. Without ``dtype``, ``from_config`` uses the dtype of the config, which is
    bfloat16 for Qwen2.5. In bfloat16 the fresh residual stream rounds away the token's
    embedding, which is about 2% of its norm (#3559). Use it as the null of a model that
    learned nothing (#3202, #3559).

    With ``embedding_from``, the fresh model keeps the embedding of that trained model
    (#9025). See ``keep_embedding`` for what is copied. The blocks and the final norm stay
    fresh, so each layer is a random map of the real token embedding and its context.

    Args:
        model_name: The Hugging Face model whose config gives the architecture.
        tokenizer: The tokenizer to attach to the runner, usually the trained model's.
        seed: The torch seed of the fresh weights.
        device: The device to put the model on.
        revision: The Hugging Face commit of the config. None means the default branch.
        embedding_from: The trained model of the same architecture whose embedding to
            keep. None means that every weight is fresh.

    Returns:
        A runner over the fresh model, in eval mode, on ``device``.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    if embedding_from is not None:
        keep_embedding(model, embedding_from)
    return NeuronHookRunner(model.to(device).eval(), tokenizer)


def keep_embedding(fresh: torch.nn.Module, trained: torch.nn.Module) -> list[str]:
    """Copy the embedding weights of ``trained`` into ``fresh``, in ``fresh``'s dtype.

    The embedding is every ``nn.Embedding`` (the token table, and a learned position
    table such as GPT-2's ``wpe``) and the output head. A tied output head is the token
    table already. An untied one is copied too, so the model reads out through the trained
    unembedding.

    Args:
        fresh: The model with fresh weights. It is changed in place.
        trained: The trained model of the same architecture.

    Returns:
        The names of the copied weights, in the order of ``fresh``'s modules.

    Raises:
        ValueError: The trained model lacks one of the embedding modules, or a weight's
            shape differs.

    Examples:
        >>> class Tiny(torch.nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.wte = torch.nn.Embedding(3, 2)
        ...         self.mlp = torch.nn.Linear(2, 2)
        ...     def get_output_embeddings(self):
        ...         return None
        >>> trained, fresh = Tiny(), Tiny()
        >>> keep_embedding(fresh, trained)
        ['wte']
        >>> torch.equal(fresh.wte.weight, trained.wte.weight)
        True
        >>> torch.equal(fresh.mlp.weight, trained.mlp.weight)
        False
    """
    trained_modules = dict(trained.named_modules())
    head = fresh.get_output_embeddings()
    copied = []
    with torch.no_grad():
        for name, module in fresh.named_modules():
            if not isinstance(module, torch.nn.Embedding) and module is not head:
                continue
            source = trained_modules.get(name)
            if source is None:
                raise ValueError(f"the trained model has no module {name!r}")
            target = module.weight
            if target.shape != source.weight.shape:
                raise ValueError(
                    f"{name}: shape {tuple(source.weight.shape)} is not {tuple(target.shape)}"
                )
            target.copy_(source.weight.detach())  # copy_ casts to the target's dtype and device
            copied.append(name)
    return copied
