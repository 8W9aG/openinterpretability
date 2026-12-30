"""Write and reload a complete widened Pythia checkpoint with no runtime hooks."""

import json

import torch
from safetensors.torch import load_model, save_model
from torch import nn


class ExtraWidth(nn.Module):
    """Add parallel hidden neurons to the last MLP while retaining its activation."""

    def __init__(self, original, hidden, width, act):
        """Construct a wider feed-forward network.

        Args:
            original: The existing feed-forward layer.
            hidden: Residual dimension.
            width: Additional hidden units.
            act: Rectifier or jump variant.
        """
        super().__init__()
        self.original = original
        self.read = nn.Linear(hidden, width)
        self.write = nn.Linear(width, hidden, bias=False)
        if act not in ("relu", "jumprelu"):
            raise ValueError("Unsupported activation")
        self.act = act

    def forward(self, x):
        """Evaluate the two parallel branches at every position.

        Args:
            x: MLP input.
        """
        pre = self.read(x)
        h = pre.relu() if self.act == "relu" else (pre + 1) * (pre > 0)
        return self.original(x) + self.write(h)


@torch.no_grad()
def export(model, tok, p, path):
    """Export local weights and tokenizer, leaving the original model unchanged.

    Args:
        model: Base checkpoint.
        tok: Original tokenizer.
        p: Frozen patch.
        path: Local output directory.
    """
    path.mkdir(exist_ok=True, parents=True)
    layer = model.gpt_neox.layers[-1]
    original = layer.mlp
    width = len(p["k"])
    block = ExtraWidth(original, model.config.hidden_size, width, p["act"])
    block.read.weight.copy_(p["k"])
    block.read.bias.copy_(p["b"])
    block.write.weight.copy_(p["w"].T)
    # Store a distinct file name so a stock loader cannot silently drop the new branch.
    layer.mlp = block
    try:
        save_model(model, str(path / "widened.safetensors"))
        model.config.save_pretrained(path)
        tok.save_pretrained(path)
        (path / "width.json").write_text(json.dumps(dict(width=width, act=p["act"])))
    finally:
        layer.mlp = original


def reload_export(path, device):
    """Load just the exported directory without a base model, patch or remote code.

    Args:
        path: Local widened checkpoint.
        device: Replay device.
    """
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

    config = GPTNeoXConfig.from_pretrained(path, local_files_only=True)
    model = GPTNeoXForCausalLM(config)
    spec = json.loads((path / "width.json").read_text())
    layer = model.gpt_neox.layers[-1]
    layer.mlp = ExtraWidth(layer.mlp, config.hidden_size, **spec)
    load_model(model, str(path / "widened.safetensors"), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model.eval().requires_grad_(False).to(device), tokenizer
