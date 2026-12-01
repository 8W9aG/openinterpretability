"""Toy PyTorch model for tests that need a real module without downloading weights (#8092)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

# Tiny models gain nothing from threads, and competing for CPU with other jobs has
# hung the suite. Covers bare `pytest` and CI too, not just `make test`.
torch.set_num_threads(1)

VOCAB, D_MODEL, D_MLP, N_LAYERS = 16, 8, 12, 3


class ToyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up_proj = nn.Linear(D_MODEL, D_MLP)
        self.act = nn.SiLU()  # signed, so both poles occur
        self.down_proj = nn.Linear(D_MLP, D_MODEL)

    def forward(self, x):
        return self.down_proj(self.act(self.up_proj(x)))


class ToyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = ToyMLP()

    def forward(self, x):
        return x + self.mlp(x)


class ToyModel(nn.Module):
    """Llama-shaped residual MLP stack: ``model.layers[i].mlp.down_proj``."""

    def __init__(self, n_layers: int = N_LAYERS) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(ToyBlock() for _ in range(n_layers))
        self.lm_head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        x = self.embed(input_ids)
        for block in self.model.layers:
            x = block(x)
        return SimpleNamespace(logits=self.lm_head(x))
