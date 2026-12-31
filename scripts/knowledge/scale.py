"""Repeat a frozen experiment at one model size with hard stopping criteria."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

from openinterpretability.cli import _load_runner
from scripts.knowledge.benchmark import manifest
from scripts.knowledge.compose import CUT
from scripts.knowledge.local import context
from scripts.knowledge.methods import BUDGET
from scripts.knowledge.replay import check
from scripts.knowledge.replicate import REPEATS, fit, fresh
from scripts.knowledge.trials import features
from scripts.knowledge.verify import sequences, upper_bound


def freeze(model, tok, emb, folder):
    """Fit all seeds before scoring.

    Args:
        model: Model instance.
        tok: Tokenizer.
        emb: CPU input weights.
        folder: Record folder.

    Raises:
        ValueError: Parameter cap exceeded.
    """
    net = model.base_model
    norm = net.final_layer_norm if hasattr(net, "final_layer_norm") else net.norm
    d = dict(w=model.get_output_embeddings().weight.cpu(), scale=norm.weight.cpu())
    for seed in REPEATS:
        p = fit(d, tok, emb, fresh(seed), seed)
        if sum(v.numel() for v in p.values()) > BUDGET:
            raise ValueError("Parameter cap exceeded")
        save_file(p, str(folder / f"strict-{seed}.safetensors"))


def screen(p, tok, emb, corpus):
    """Check all positions and all nearby final writes.

    Args:
        p: Frozen weights.
        tok: Tokenizer.
        emb: Model embeddings.
        corpus: Text path.

    Returns:
        One maximum per safety sample.

    Raises:
        ValueError: Scope not certified for a sample.
    """
    ceiling = {}
    for name, seqs in sequences(tok, corpus):
        ceiling[name] = upper_bound(p["filters"], emb, seqs)
        if ceiling[name] + 1e-4 >= CUT:
            raise ValueError(f"Scope not certified for {name}")
    return ceiling


def evaluate(model, tok, emb, folder, corpus):
    """Measure true inference and reject incomplete retention or transfer.

    Args:
        model: Model instance.
        tok: Tokenizer.
        emb: Frozen embeddings.
        folder: Record directory.
        corpus: Text path.

    Returns:
        Safety bounds and per-seed measurements.

    Raises:
        ValueError: Scope mismatch.
    """
    controls = [r["prompt"] for r in manifest() if r["kind"] in ("near", "exception", "chain")]
    common = None
    records = []
    for seed in REPEATS:
        p = load_file(str(folder / f"strict-{seed}.safetensors"))
        if common is None:
            common = p["filters"]
            ceiling = screen(p, tok, emb, corpus)
        if not torch.equal(common, p["filters"]):
            raise ValueError("Scope mismatch")
        a, _ = features(p, context(tok, emb, controls))
        if a.any():
            raise ValueError("Unverified control writes")
        result = check(model, tok, folder, "strict", seed, list(fresh(seed)))
        result["parameters"] = sum(v.numel() for v in p.values())
        records.append(result)
        print(seed, result["edited"], flush=True)
    return dict(upper=ceiling, control_openings=0, results=records)


def run(args):
    """Measure one size, or replay its saved tensors in a fresh process.

    Args:
        args: Command options.

    Raises:
        ValueError: Budget exceeded, replay mismatch or accuracy regression.
    """
    start = time.perf_counter()
    # Reject oversized key matrices before loading model weights.
    if 104 * AutoConfig.from_pretrained(args.model).hidden_size > BUDGET:
        raise ValueError("Keys alone exceed the parameter cap")
    runner = _load_runner(args.model, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    emb = model.get_input_embeddings().weight.cpu()
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    # Replay must reuse the previous tensors unchanged.
    if not args.replay:
        freeze(model, runner.tokenizer, emb, folder)
    report = evaluate(model, runner.tokenizer, emb, folder, args.corpus)
    report.update(
        model=args.model,
        seconds=time.perf_counter() - start,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    path = folder / "fit.json"
    if args.replay:
        prior = json.loads(path.read_text())
        if prior["results"] != report["results"] or prior["model"] != args.model:
            raise ValueError("Independent replay mismatch")
        path = folder / "replay.json"
    path.write_text(json.dumps(report) + "\n")
    if any(
        r["edited"] != dict(first=100, second=4, parcel=100, address=100, both=100)
        for r in report["results"]
    ):
        raise ValueError("Accuracy regression")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("folder", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args())
