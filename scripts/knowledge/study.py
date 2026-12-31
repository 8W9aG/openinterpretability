"""Rebuild the 70M measurements in an empty directory."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.knowledge import cache, campaign, compare, compose, frontier, local, replicate, verify
from scripts.knowledge.benchmark import manifest
from scripts.knowledge.methods import SEEDS


def additional(d, model, tok, folder):
    """Freeze the two-link candidates before deriving any held-out scores.

    Args:
        d: Base cache.
        model: Frozen transformer.
        tok: Model tokenizer.
        folder: Result directory.

    Returns:
        Residuals and prompts for each follow-up.

    Raises:
        ValueError: Cannot share this cache.
    """
    emb = model.get_input_embeddings().weight
    filters = next(frontier.locked(folder))["filters"]
    pair = list(compose.families())
    fit = [q for q in pair if q["kind"] in ("first", "second")]
    worlds = [list(replicate.fresh(s)) for s in replicate.REPEATS]
    for seed in SEEDS:
        p = compose.weights(d, fit, tok, emb, seed, filters)
        save_file(
            {k: v.contiguous() for k, v in p.items()}, str(folder / f"pair-{seed}.safetensors")
        )
    for seed, questions in zip(replicate.REPEATS, worlds, strict=True):
        p = replicate.fit(d, tok, emb, questions, seed)
        if not torch.equal(filters, p["filters"]):
            raise ValueError("Safety bounds no longer apply")
        save_file(p, str(folder / f"strict-{seed}.safetensors"))
    # Counterfactual assignments change labels only.
    if len({tuple(q["prompt"] for q in world) for world in worlds}) != 1:
        raise ValueError("Cannot share this cache")
    return dict(
        pair=(cache.extract(model, tok, pair)["z"], [pair] * 3),
        strict=(cache.extract(model, tok, worlds[0])["z"], worlds),
    )


def study(path, folder, corpus):
    """Repeat the original comparison then the follow-up experiments.

    Args:
        path: Base cache.
        folder: New output location.
        corpus: Ordinary text.

    Raises:
        ValueError: Cannot certify retention.
    """
    folder.mkdir(parents=True)
    runner = _load_runner(MODEL, "cpu", "float32")
    m = runner.model.eval().requires_grad_(False)
    tok = runner.tokenizer
    emb = m.get_input_embeddings().weight
    rows = manifest()
    d = torch.load(path, weights_only=True)
    local.attach(d, tok, emb, rows)
    compare.save(compare.compare(d, rows), folder / "compare.jsonl")
    frontier.freeze(d, rows, folder)
    verify.final(d, rows, folder)
    report = verify.safety(m, tok, folder, corpus)
    (folder / "safety.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(v["closed"] for v in report.values()):
        raise ValueError("Cannot certify retention")
    suites = additional(d, m, tok, folder)
    campaign.series(d, tok, emb, rows, folder, suites)
    campaign.direct(d, rows, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    study(args.cache, args.folder, args.corpus)
