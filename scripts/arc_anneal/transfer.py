"""Learn an ARC answer scorer without fitting any Challenge answers."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from openinterpretability.capability.definitions import ARC_EASY, arc_prompt, arc_question
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import HASHES, MODEL, examples, read
from scripts.arc_anneal.full_data import FULL
from scripts.arc_anneal.score import apply_patch, base, read_events, totals
from scripts.arc_anneal.text_guard import candidate

DIGEST = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"


def questions(split, challenge=None):
    """Verify the pinned input before reading it.

    Args:
        split: Source split.
        challenge: Local Challenge test parquet if supplied.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = challenge or hf_hub_download(
        ARC_EASY.repo,
        f"ARC-Easy/{split}-00000-of-00001.parquet",
        revision=ARC_EASY.revision,
        repo_type="dataset",
    )
    digest = DIGEST if challenge else {**HASHES, "test": ARC_EASY.sha256}[split]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected ARC input")
    return [arc_question(row) for row in pq.read_table(path).to_pylist()]


def capture(runner, rows):
    """Read unmodified option log probabilities including the stop.

    Args:
        runner: Original Pythia runner.
        rows: ARC questions.
    """
    seqs, d = examples(rows, runner.tokenizer, True)
    d["x"], d["z"] = read(runner.model, seqs)
    d["greedy"] = False
    base(runner.model, d)
    return d


def components(d):
    """Separate the first token, body, stop and token count.

    Args:
        d: Captured events.
    """
    v = d["values"]
    body = totals(d, v, True)
    stop = totals(d, v) - body
    n = totals(d, torch.ones_like(v), True)
    first = torch.zeros_like(v, dtype=torch.bool)
    first[0] = True
    first[1:] = d["events"][-1, :-1].bool()
    start = totals(d, v * first)
    return torch.stack((body, body / n, start, stop, n), -1).double()


def features(d, blank):
    """Contrast option scores with and without the question.

    Args:
        d: Conditional events.
        blank: The same options with an empty stem.
    """
    a, b = components(d), components(blank)
    mask = torch.isfinite(a[..., 0])
    x = torch.cat((a, b[..., :4], (a - b)[..., :4]), -1)
    return x.masked_fill(~mask[..., None], 0), mask


def fit(x, mask, y):
    """Fit one regularised conditional logit model with no position feature.

    Args:
        x: Training features.
        mask: Valid options.
        y: Correct training indices.
    """
    scale = x[mask].std(0).clamp_min(0.01)
    w = torch.zeros(x.size(-1), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        """Differentiate the mean choice loss and ridge penalty."""
        opt.zero_grad()
        scores = (x @ (w / scale)).masked_fill(~mask, -torch.inf)
        value = F.cross_entropy(scores, y) + 0.001 * w.square().sum()
        value.backward()
        return value

    opt.step(loss)
    return w.detach() / scale


def predict(x, mask, w):
    """Pick the highest scoring valid option without answer labels.

    Args:
        x: Option features.
        mask: Real options.
        w: Frozen coefficients.
    """
    return (x @ w).masked_fill(~mask, -torch.inf).argmax(1)


def empty(rows):
    """Keep the format and all choices while dropping each question.

    Args:
        rows: Original questions.
    """
    return [replace(q, context=arc_prompt("")) for q in rows]


def train(runner, folder):
    """Fit and save full and option-only scorers.

    Args:
        runner: Frozen Pythia.
        folder: Output directory.
    """
    rows = questions("train")
    print("training", len(rows), flush=True)
    d = capture(runner, rows)
    print("conditional scores ready", flush=True)
    b = capture(runner, empty(rows))
    y = d["right"]
    weights = dict(full=fit(*features(d, b), y).tolist(), blind=fit(*features(b, b), y).tolist())
    (folder / "weights.json").write_text(json.dumps(weights, indent=2) + "\n")


def answer(runner, stem, options, weights):
    """Return a zero-based choice for a new question without its answer key.

    Args:
        runner: Frozen Pythia.
        stem: Question text.
        options: Candidate answer strings.
        weights: Trained coefficient dictionary.
    """
    from openinterpretability.capability.definitions import Question

    if len(options) < 2 or any(not s.strip() for s in options):
        raise ValueError("Supply at least two nonempty options")
    rows = [Question(arc_prompt(stem), tuple(" " + s for s in options), 0)]
    x, mask = features(capture(runner, rows), capture(runner, empty(rows)))
    return int(predict(x, mask, x.new_tensor(weights["full"])).item())


def normalized(q):
    """Ignore case and punctuation in the stem overlap check.

    Args:
        q: Formatted question.
    """
    return re.sub(r"[\W_]+", "", q.context.casefold())


def paired(new, old):
    """Compute exact two-sided McNemar probabilities on discordant pairs.

    Args:
        new: Correctness of the proposed method.
        old: Correctness of a comparator.
    """
    gained = int((new & ~old).sum())
    lost = int((old & ~new).sum())
    n = gained + lost
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    return dict(gained=gained, lost=lost, p=min(1, 2 * tail / (1 << n)))


def patched(model, d, seed):
    """Rerun the output projection wherever the saved change contributes.

    Args:
        model: Frozen base model.
        d: Original events.
        seed: Frozen grouping seed.
    """
    p = candidate(seed)
    p.update(act="jumprelu", w=p["w"] / 2)
    delta, _ = apply_patch(d, p, model)
    ix = delta.ne(0).any(1).nonzero().flatten()
    v = d["values"].clone()
    if len(ix):
        selected, values = read_events(model, d, d["z"] + delta, ix)
        v[selected] = values
    return totals(d, v).argmax(1), len(ix)


def evaluate(runner, rows, weights):
    """Evaluate fixed scorers without any test-time fitting.

    Args:
        runner: Frozen base model.
        rows: Held-out questions.
        weights: Coefficients saved before evaluation.
    """
    d = capture(runner, rows)
    blank = capture(runner, empty(rows))
    swapped = [replace(q, context=rows[i - 1].context) for i, q in enumerate(rows)]
    mismatch = capture(runner, swapped)
    choices = dict(
        base=totals(d, d["values"]).argmax(1), standard=totals(d, d["values"], True).argmax(1)
    )
    for name, events in [("full", d), ("blind", blank), ("swapped", mismatch)]:
        x, mask = features(events, blank)
        w = weights["blind" if name == "blind" else "full"]
        choices[name] = predict(x, mask, x.new_tensor(w))
    changed = {}
    for seed in FULL["seeds"]:
        choices[str(seed)], changed[str(seed)] = patched(runner.model, d, seed)
    return summarize(choices, d["right"], changed)


def summarize(choices, y, changed):
    """Keep item-level predictions and count losses separately.

    Args:
        choices: Choice indices from each scorer.
        y: Test answer indices.
        changed: State counts per patch.
    """
    correct = {k: v == y for k, v in choices.items()}
    pairs = {k: paired(correct["full"], correct[k]) for k in ("base", "blind", "swapped")}
    return dict(
        n=len(y),
        right={k: int(v.sum()) for k, v in correct.items()},
        pairs=pairs,
        passed=all(v["gained"] > v["lost"] and v["p"] < 0.05 for v in pairs.values()),
        patch_vs_base={k: paired(correct[k], correct["base"]) for k in changed},
        changed_states=changed,
        choices={k: v.tolist() for k, v in choices.items()},
    )


def main():
    """Run one stage in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "test"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    runner = _load_runner(MODEL, args.device, "float32")
    runner.model.eval().requires_grad_(False)
    folder = args.folder
    if args.phase == "train":
        train(runner, folder)
        return
    # Load frozen coefficients before reading the held-out split.
    weights = json.loads((folder / "weights.json").read_text())
    seen = {normalized(q) for s in ("train", "validation", "test") for q in questions(s)}
    source = questions("test", folder / "test.parquet")
    rows = [q for q in source if normalized(q) not in seen]
    print("held out", len(rows), flush=True)
    result = evaluate(runner, rows, weights)
    result["excluded"] = len(source) - len(rows)
    (folder / "results.json").write_text(json.dumps(result) + "\n")
    print({k: v for k, v in result.items() if k != "choices"})


if __name__ == "__main__":
    main()
