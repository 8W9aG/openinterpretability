"""Freeze final-block states. No fitted operation changes an earlier input."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, arc_prompt, arc_question
from openinterpretability.capability.run import encode, read_items
from openinterpretability.interference.keep import sample_windows

ROOT = Path("papers/arc-annealing")
PLAN = json.loads((ROOT / "inputs.json").read_text())
MODEL = "EleutherAI/pythia-70m"
HASHES = {
    "train": "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5",
    "validation": "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74",
}


def groups():
    """Read the fixed question sets, checking all three source files."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    test = read_items(ARC_EASY)
    fit = [test[i] for i in PLAN["test"]]
    result = {
        "target": fit,
        "rest": [q for i, q in enumerate(test) if i not in PLAN["test"]],
        "train": [],
        "dev": [],
        "gate": [],
        "lambada": read_items(LAMBADA),
    }
    result["word"] = [
        replace(q, context=arc_prompt(w)) for q, w in zip(fit, PLAN["wordings"], strict=True)
    ]
    for arm in ("bait_fit", "bait_gate"):
        result[arm] = [replace(q, context=PLAN[arm].format(context=q.context)) for q in fit]
    # Keep both source splits represented in each pool.
    for name, digest in HASHES.items():
        path = hf_hub_download(
            ARC_EASY.repo,
            f"ARC-Easy/{name}-00000-of-00001.parquet",
            revision=ARC_EASY.revision,
            repo_type="dataset",
        )
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Dataset hash mismatch")
        rows = pq.read_table(path).to_pylist()
        ids = PLAN[name]["fit"]
        n = len(ids) // 5
        for side, indices in [("dev", ids[:n]), ("train", ids[n:]), ("gate", PLAN[name]["gate"])]:
            result[side].extend(arc_question(rows[i]) for i in indices)
    return result


def examples(rows, tok, stop):
    """Store one state per distinct causal prefix and the score terms that use it.

    Args:
        rows: Ordered questions.
        tok: Model tokenizer.
        stop: Append a newline for ARC only.
    """
    sequences, refs, events, answers, owners = [], {}, [], [], []
    for j, q in enumerate(rows):
        answers.append(q.right)
        for k, opt in enumerate(q.options):
            ids, n = encode(tok, q.context, opt + ("\n" if stop else ""))
            if stop and ids[:-1] != encode(tok, q.context, opt)[0]:
                raise ValueError("The newline changed earlier tokens")
            for pos in range(len(ids) - n, len(ids)):
                key = tuple(ids[:pos])
                if key not in refs:
                    refs[key] = len(refs)
                    sequences.append(torch.tensor(key))
                    owners.append(j)
                events.append((refs[key], ids[pos], j, k, pos == len(ids) - 1))
    return sequences, dict(
        events=torch.tensor(events).T.contiguous(),
        right=torch.tensor(answers),
        owner=torch.tensor(owners),
    )


def capture_input(capture, key):
    """Make a named pre-hook.

    Args:
        capture: Batch of hooked tensors.
        key: Cache name.
    """

    def hook(_module, args):
        """Record the input tensor.

        Args:
            _module: Layer under observation.
            args: Forward inputs.
        """
        capture[key] = args[0]

    return hook


@torch.no_grad()
def read(model, seqs, all_tokens=False):
    """Collect the final MLP input and residual just before the final layer norm.

    Args:
        model: Pythia in evaluation mode.
        seqs: Prefixes in ID order.
        all_tokens: Return every position for corpus windows.
    """
    net = model.gpt_neox
    capture = {}

    hooks = [
        module.register_forward_pre_hook(capture_input(capture, k))
        for k, module in [("x", net.layers[-1].mlp), ("z", net.final_layer_norm)]
    ]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    chunks = []
    try:
        # Right padding has no causal path to the queried positions.
        for i in range(0, len(order), 48):
            batch = [seqs[j] for j in order[i : i + 48]]
            ids = pad_sequence(batch, batch_first=True).to(model.device)
            net(ids, use_cache=False)
            cols = torch.tensor([len(s) - 1 for s in batch], device=model.device)
            both = torch.stack([capture["x"], capture["z"]], dim=-2)
            selected = (
                both if all_tokens else both[torch.arange(len(batch), device=model.device), cols]
            )
            chunks.append(selected.cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(chunks)[torch.tensor(order).argsort()].reshape(-1, 2, 512).unbind(1)


def prepare(model, tok, folder):
    """Cache unedited states only in the local run directory.

    Args:
        model: Frozen Pythia.
        tok: Its tokenizer.
        folder: Local directory, outside the paper.
    """
    path = Path("corpus.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != PLAN["corpus_sha256"]:
        raise ValueError("Corpus hash mismatch")
    windows = torch.cat(sample_windows(tok, 96 * 512, path))
    if len(windows) != 96:
        raise ValueError("Need 96 full text windows")
    for side, (a, b) in PLAN["windows"].items():
        x, z = read(model, list(windows[a:b]), True)
        torch.save(dict(x=x, z=z), folder / f"text_{side}.pt")
    for name, rows in groups().items():
        seqs, info = examples(rows, tok, name != "lambada")
        print(name, len(rows), len(seqs), flush=True)
        x, z = read(model, seqs)
        torch.save(dict(x=x, z=z, **info), folder / f"{name}.pt")
