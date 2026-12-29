"""Fit one bonus for seen tokens from copy proxies (#15498)."""

import json
from pathlib import Path

import click
import torch

from openinterpretability.cli import _load_runner
from openinterpretability.fix import family
from openinterpretability.fix.benchmark import repairs
from openinterpretability.interference import keep


def seen(ids, rows, cols, scores):
    """Mark distinct tokens available at each prediction, including its input token.

    Args:
        ids: Right-padded batch.
        rows: Sequence indices.
        cols: Positions of the predictions.
        scores: Logits at those positions.

    Returns:
        A binary array with one row per prediction and one column per vocabulary entry.
    """
    # Repeat the first token after the cutoff. Padding with zero would mark token zero.
    allowed = torch.arange(ids.shape[1], device=ids.device) <= cols[:, None]
    prefix = torch.where(allowed, ids[rows], ids[rows, :1])
    return torch.zeros_like(scores).scatter_(1, prefix, 1.0)


def fit(model, tok, examples):
    """Take one step of size one on mean next-token cross entropy from a zero bonus.

    Args:
        model: Frozen base model.
        tok: Its tokenizer.
        examples: A group of proxy rows.

    Returns:
        The bonus and the number of correct training answers.
    """
    ids, _, cols = family.encode(tok, [ex["prompt"] for ex in examples], model.device)
    rows = torch.arange(len(examples), device=model.device)
    targets = torch.tensor([family.token(tok, ex["token"]) for ex in examples], device=model.device)
    scores = repairs.logits(model, ids, rows, cols)
    mask = seen(ids, rows, cols, scores)
    bonus = float((mask[rows, targets] - (mask * scores.softmax(-1)).sum(-1)).mean())
    return bonus, int(((scores + bonus * mask).argmax(-1) == targets).sum())


def corrected(bonus):
    """Bind a fitted value before the benchmark sees any question.

    Args:
        bonus: Added logit for each distinct prefix token.

    Returns:
        A logit reader for the benchmark scorer.
    """

    def read(model, ids, rows, cols):
        """Change the output alone, so all neuron activations stay the same.

        Args:
            model: Frozen model.
            ids: Batch token IDs.
            rows: Sequence indices.
            cols: Prediction positions.

        Returns:
            Corrected logits.
        """
        scores = repairs.logits(model, ids, rows, cols)
        return scores + bonus * seen(ids, rows, cols, scores)

    return read


@click.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="cpu")
@torch.no_grad()
def main(out, device):
    """Compare the four proxy sets with a single output parameter.

    Args:
        out: A new JSONL file.
        device: Torch device.
    """
    tests, groups = repairs.datasets(Path("docs/analyses/lambada-proxies.jsonl"))
    runner = _load_runner(family.MODEL, device, "float32")
    model, tok = runner.model.eval(), runner.tokenizer
    fits = {name: fit(model, tok, group) for name, group in groups.items()}
    print(fits)
    batches = {name: list(repairs.prepare(tok, items)) for name, items in tests.items()}
    # Use the same windows as the weight repairs, with one prediction at every position.
    ids = keep.sample_windows(tok, 1024)[0].to(device)
    rows, cols = torch.ones_like(ids).nonzero(as_tuple=True)
    scores = repairs.logits(model, ids, rows, cols)
    mask = seen(ids, rows, cols, scores)
    base = scores.log_softmax(-1)
    with out.open("x", encoding="utf-8") as file:
        for name, (bonus, fitted) in fits.items():
            changed = (scores + bonus * mask).log_softmax(-1)
            kl = float((base.exp() * (base - changed)).sum(-1).mean())
            row = dict(
                arm="bonus",
                group=name,
                parameters=1,
                train=len(groups[name]),
                fitted=fitted,
                bonus=bonus,
                kl=kl,
            )
            for key, items in tests.items():
                row[key] = repairs.score(model, items, batches[key], corrected(bonus))
                print(name, key, row[key].count("1"))
            print(json.dumps(row), file=file, flush=True)


if __name__ == "__main__":
    main()
