"""Capture unedited last-block states for architecture comparisons."""

import argparse
import json
from pathlib import Path

import torch

from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.knowledge.benchmark import manifest


@torch.no_grad()
def extract(model, tok, data):
    """Keep one last position and candidate indices for every row.

    Args:
        model: Frozen Pythia.
        tok: Model tokenizer.
        data: Rows in manifest order.

    Returns:
        Last-position tensors by source.
    """
    net = model.gpt_neox
    block = net.layers[-1]
    seen = {}
    hooks = []
    for name, module in [
        ("x", block.mlp),
        ("h", block.mlp.dense_4h_to_h),
        ("a", block.attention.dense),
        ("z", net.final_layer_norm),
    ]:
        hooks.append(
            module.register_forward_pre_hook(lambda _m, args, k=name: seen.update({k: args[0]}))
        )
    saved = {k: [] for k in ("x", "h", "a", "z")}
    try:
        # Equal right padding does not affect the queried causal position.
        for start in range(0, len(data), 32):
            batch = data[start : start + 32]
            seqs = [torch.tensor(tok.encode(r["prompt"], add_special_tokens=False)) for r in batch]
            ids = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(model.device)
            net(ids, use_cache=False)
            for k in saved:
                saved[k].append(seen[k][range(len(batch)), [len(s) - 1 for s in seqs]].cpu())
    finally:
        for hook in hooks:
            hook.remove()
    return {k: torch.cat(v) for k, v in saved.items()}


def save(runner, path):
    """Store only local frozen states and the output projection.

    Args:
        runner: Pythia inference wrapper.
        path: Scratch file.

    Raises:
        ValueError: Expected single-token answers.
    """
    m, tok = runner.model, runner.tokenizer
    rows = manifest()
    cache = extract(m, tok, rows)
    options = [[tok.encode(c, add_special_tokens=False) for c in r["options"]] for r in rows]
    if any(len(t) != 1 for row in options for t in row):
        raise ValueError("Expected single-token answers")
    cache["ids"] = torch.tensor(options).squeeze(2)
    cache["y"] = torch.tensor([r["options"].index(r["answer"]) for r in rows])
    cache["w"] = m.get_output_embeddings().weight.detach().cpu()
    cache["scale"] = m.gpt_neox.final_layer_norm.weight.detach().cpu()
    cache["bias"] = m.gpt_neox.final_layer_norm.bias.detach().cpu()
    torch.save(cache, path)
    print(json.dumps({k: list(v.shape) for k, v in cache.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    save(_load_runner(MODEL, args.device, "float32"), args.path)
