"""Verify the lexical patch on every token and replay final scores from disk."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from openinterpretability.capability.run import encode
from openinterpretability.interference.keep import sample_windows
from scripts.arc_anneal.data import PLAN, groups
from scripts.knowledge.compare import measure, prepare
from scripts.knowledge.frontier import locked
from scripts.knowledge.methods import randomize


def sequences(tok, corpus):
    """Include even the final answer token in each conservative check.

    Args:
        tok: Base tokenizer.
        corpus: Ordinary text source.

    Yields:
        A sample name and list of token sequences.

    Raises:
        ValueError: Wrong corpus.
    """
    if hashlib.sha256(Path(corpus).read_bytes()).hexdigest() != PLAN["corpus_sha256"]:
        raise ValueError("Wrong corpus")
    windows = torch.cat(sample_windows(tok, 96 * 512, corpus))[32:96]
    if windows.numel() != 32768:
        raise ValueError("Incomplete sample")
    yield "ordinary", list(windows)
    data = groups()
    for name in ("lambada", "gate"):
        suffix = "" if name == "lambada" else "\n"
        yield (
            name,
            [
                torch.tensor(encode(tok, q.context, opt + suffix)[0])
                for q in data[name]
                for opt in q.options
            ],
        )


def upper_bound(filters, emb, seqs):
    """Compute the maximum scope across all positions without invoking Pythia.

    Args:
        filters: Trained scope kernel.
        emb: Frozen token vectors.
        seqs: List of independent sequences.

    Returns:
        Largest score including padding.
    """
    # Indexing the dot products saves projecting the same embedding for every occurrence.
    scores = F.normalize(emb) @ filters.flatten(0, 1).T
    scores = scores.view(len(emb), *filters.shape[:2])
    n = filters.size(1)
    counts = filters.norm(dim=2).sum(1)
    maximum = 0.0
    for start in range(0, len(seqs), 256):
        ids = torch.nn.utils.rnn.pad_sequence(seqs[start : start + 256], batch_first=True)
        terms = F.pad(scores[ids], (0, 0, 0, 0, n - 1, 0))
        dot = sum(terms[:, j : j + ids.size(1), :, j] for j in range(n))
        maximum = max(maximum, float((dot / counts).max()))
    return maximum


def safety(model, tok, folder, corpus):
    """Certify zero writes with the shared scope ceiling, or fail closed.

    Args:
        model: Frozen Pythia.
        tok: Its tokenizer.
        folder: Frozen artifacts.
        corpus: Text file.

    Returns:
        Scope ceilings and counts for each sample.

    Raises:
        ValueError: Different scopes need separate checks.
    """
    params = list(locked(folder))
    f = params[0]["filters"]
    if not all(torch.equal(p["filters"], f) for p in params):
        raise ValueError("Different scopes need separate checks")
    cut = min(p["threshold"] for p in params)
    report = {}
    for name, seqs in sequences(tok, corpus):
        high = upper_bound(f, model.gpt_neox.embed_in.weight, seqs)
        report[name] = dict(
            sequences=len(seqs),
            positions=sum(map(len, seqs)),
            upper=high,
            threshold=cut,
            closed=high + 1e-4 < cut,
        )
    return report


def final(d, rows, folder):
    """Score the locked choice and its norm-matched random control once per seed.

    Args:
        d: Unmodified states.
        rows: Manifest.
        folder: Saved choices.
    """
    held = prepare(d, rows, "final")
    result = []
    for p in locked(folder):
        for name, candidate in [("edit", p), ("random", randomize(p, p["seed"]))]:
            scores = measure(candidate, held, p["threshold"], p["strength"])
            result.append(dict(seed=p["seed"], arm=name, stats=scores))
    (folder / "final.json").write_text(json.dumps(result, indent=2) + "\n")
