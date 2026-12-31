"""Run a sealed colour branch in the model on fresh tokenized prompts."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file

from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.knowledge.compose import families, ids, latent, write
from scripts.knowledge.methods import SEEDS
from scripts.knowledge.replicate import REPEATS, fresh
from scripts.knowledge.trials import totals


@contextmanager
def install(model, p):
    """Attach the frozen branch for full-sequence evaluation with caching off.

    Args:
        model: Loaded model.
        p: Frozen tensors on the model device.

    Yields:
        Control with both hooks active.
    """
    state = {}
    net = model.base_model
    norm = net.final_layer_norm if hasattr(net, "final_layer_norm") else net.norm

    def remember(_module, _args, output):
        """Retain the embedding activations.

        Args:
            _module: Input embedding layer.
            _args: Token indices.
            output: Embedded sequence.
        """
        state["x"] = output

    def apply(_module, args):
        """Add the projected change at every position.

        Args:
            _module: Final norm.
            args: Residual stream.
        """
        x = state.pop("x")
        delta = write(p, *latent(p, x.float()))
        return (args[0] + delta.to(args[0].dtype),)

    # Remove both hooks even if inference raises.
    h = model.get_input_embeddings().register_forward_hook(remember)
    try:
        handle = norm.register_forward_pre_hook(apply)
        try:
            yield
        finally:
            handle.remove()
    finally:
        h.remove()


@torch.inference_mode()
def raw(model, tok, rows):
    """Run the actual transformer. Evaluate only the requested vocabulary columns.

    Args:
        model: Causal model.
        tok: Model tokenizer.
        rows: Questions.

    Returns:
        A matrix of four logits for each question.
    """
    ans = []
    for i in range(0, len(rows), 16):
        part = rows[i : i + 16]
        seqs = [torch.tensor(tok.encode(r["prompt"], add_special_tokens=False)) for r in part]
        batch = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(model.device)
        h = model.base_model(batch, use_cache=False).last_hidden_state
        last = h[range(len(part)), [len(s) - 1 for s in seqs]]
        labels = torch.stack([ids(tok, [" " + s for s in r["options"]]) for r in part])
        w = model.get_output_embeddings().weight[labels.to(model.device)]
        ans.append((last[:, None, :].float() * w.float()).sum(2).cpu())
    return torch.cat(ans)


def check(model, tok, folder, name, seed, rows):
    """Read the patch from disk and check exact restoration.

    Args:
        model: Frozen base.
        tok: Tokenizer.
        folder: Record directory.
        name: Experiment.
        seed: Training seed.
        rows: Inputs.

    Returns:
        Baseline, edited choices and rollback status.

    Raises:
        ValueError: Rollback failed.
    """
    p = load_file(str(folder / f"{name}-{seed}.safetensors"), device=str(model.device))
    y = torch.tensor([r["options"].index(r["answer"]) for r in rows])
    before = raw(model, tok, rows)
    with install(model, p):
        pred = raw(model, tok, rows).argmax(1)
    same = torch.equal(before, raw(model, tok, rows))
    if not same:
        raise ValueError("Rollback failed")
    return dict(
        seed=seed,
        base=totals(before.argmax(1) == y),
        edited=totals(pred == y),
        restored=same,
        choices=pred.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    runner = _load_runner(MODEL, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    for name, seeds in [("strict", REPEATS), ("pair", SEEDS)]:
        for seed in seeds:
            rows = list(fresh(seed) if name == "strict" else families())
            record = check(model, runner.tokenizer, args.folder, name, seed, rows)
            print(json.dumps(dict(name=name, **record)), flush=True)
