"""Do Pythia-70m's late checkpoints learn new data more slowly? (#6524).

Dohare et al. (2024) tie a loss of plasticity to a falling effective rank. The paper
``papers/neuron-development/`` finds the rank of layers 2 to 5 falling after step 4,000. Rank
is only a sign of lost plasticity, so this script tests it. It fine-tunes the checkpoints at
steps :data:`STEPS` on the same new text. The seeds and the budget are the same. It records
the held-out loss of each checkpoint as the loss falls.

* The training windows are :data:`WINDOW` tokens each, cut from the first
  :data:`TRAIN_DOCS` documents of ``corpus.jsonl``.
* The held-out windows are the first :data:`HELD_OUT` windows from its last 200 documents. The
  paper measures its poles on the same documents, and no window is in the training text.
* Every update trains every weight with AdamW at a fixed learning rate, one of
  :data:`LRS`. A seed fixes the order of the training windows.

The script writes one row for each checkpoint, seed and evaluation, and one summary row for
each checkpoint and rate beside its effective rank. It saves no weights::

    uv run python scripts/late_plasticity.py --device cuda \\
        --out papers/neuron-development/results.plasticity.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_development import MODEL  # noqa: E402  (a sibling script)

from openinterpretability.harness.attention_kernels import exact_attention_grads

STEPS = (4_000, 16_000, 64_000, 143_000)  # the checkpoints that the issue names
SEEDS = (0, 1, 2, 3, 4)
WINDOW = 64  # tokens in each window
TRAIN_DOCS = 300  # documents of corpus.jsonl that give training windows
HELD_OUT = 300  # held-out windows, from the last 200 documents
UPDATES = 120  # optimiser updates for each run: 1,920 windows, so one pass over the new text
BATCH = 16  # windows in each update
LRS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)  # every checkpoint gets every rate: none is tuned for one
EVAL_EVERY = 10  # updates between two held-out losses
SPEED_AT = (10, 40, 120)  # the updates at which the summary reports the fall in loss


def cut(ids: list[int], window: int = WINDOW) -> list[list[int]]:
    """Split ``ids`` into whole windows of ``window`` tokens, and drop the rest.

    Args:
        ids: The token ids of one document.
        window: The tokens in a window.

    Returns:
        The windows.

    Examples:
        >>> cut(list(range(7)), 3)
        [[0, 1, 2], [3, 4, 5]]
    """
    return [ids[i : i + window] for i in range(0, len(ids) - window + 1, window)]


def batches(n: int, seed: int, size: int = BATCH, updates: int = UPDATES) -> list[list[int]]:
    """The window indices of each update: a fresh shuffle of ``n`` windows, cut into batches.

    The same seed gives the same order for every checkpoint. When the shuffle runs out, a new
    one starts, and a batch never mixes two shuffles.

    Args:
        n: The number of training windows.
        seed: The seed of the order.
        size: The windows in a batch.
        updates: How many batches to give.

    Returns:
        ``updates`` lists of ``size`` indices.

    Examples:
        >>> batches(4, 0, size=2, updates=3) == batches(4, 0, size=2, updates=3)
        True
        >>> sorted(i for b in batches(4, 0, size=2, updates=2) for i in b)
        [0, 1, 2, 3]
    """
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    out: list[list[int]] = []
    while len(out) < updates:
        if len(order) < size:
            order = torch.randperm(n, generator=generator).tolist()
        out.append(order[:size])
        order = order[size:]
    return out


def ramp(update: int, warmup: int) -> float:
    """The share of the learning rate to use at ``update`` (counted from 1) under a linear warmup.

    Args:
        update: The update number, from 1.
        warmup: The updates over which the rate rises from 0 to its full value. 0 means no warmup.

    Returns:
        ``update / warmup`` until the warmup ends, and 1.0 after it.

    Examples:
        >>> [ramp(u, 4) for u in (1, 2, 4, 5)]
        [0.25, 0.5, 1.0, 1.0]
        >>> ramp(1, 0)
        1.0
    """
    return min(1.0, update / warmup) if warmup else 1.0


def fall(curve: dict[int, float], update: int) -> float:
    """The fall in held-out loss from the start to ``update``, as a share of the start.

    Args:
        curve: The held-out loss at each update, with update 0 the checkpoint itself.
        update: The update to read.

    Returns:
        ``1 - curve[update] / curve[0]``.

    Examples:
        >>> fall({0: 4.0, 10: 3.0}, 10)
        0.25
    """
    return 1 - curve[update] / curve[0]


def summarise(rows: list[dict], ranks: dict[tuple[int, int], float]) -> list[dict]:
    """One summary row for each checkpoint and rate: losses, falls and rank, with the seeds' spread.

    Args:
        rows: The ``run`` rows, with ``step``, ``seed``, ``lr``, ``update`` and ``loss``.
        ranks: The effective rank of ``(step, layer)``, from ``results.dormant.jsonl``.

    Returns:
        The rows, with the ``table`` ``summary``. Each ``fall_<u>`` is the mean over the seeds
        of the fall to update ``u``, and ``fall_<u>_sd`` is its sample standard deviation.
    """
    out = []
    for lr, step, warmup in sorted({(r["lr"], r["step"], r.get("warmup", 0)) for r in rows}):
        curves: dict[int, dict[int, float]] = {}
        for r in rows:
            if r["step"] == step and r["lr"] == lr and r.get("warmup", 0) == warmup:
                curves.setdefault(r["seed"], {})[r["update"]] = r["loss"]
        row: dict = {
            "table": "summary", "step": step, "lr": lr, "warmup": warmup, "seeds": len(curves),
            "loss_start": round(statistics.mean(c[0] for c in curves.values()), 4),
        }  # fmt: skip
        for u in SPEED_AT:
            falls = [fall(c, u) for c in curves.values()]
            row[f"loss_{u}"] = round(statistics.mean(c[u] for c in curves.values()), 4)
            row[f"fall_{u}"] = round(statistics.mean(falls), 5)
            row[f"fall_{u}_sd"] = round(statistics.stdev(falls) if len(falls) > 1 else 0.0, 5)
        for (s, layer), rank in sorted(ranks.items()):
            if s == step:
                row[f"erank_L{layer}"] = rank
        out.append(row)
    return out


def read_ranks(path: Path) -> dict[tuple[int, int], float]:
    """The effective rank on 2,000 tokens of each ``(step, layer)`` in ``path``.

    Args:
        path: ``results.dormant.jsonl``.

    Returns:
        The ranks.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(r["step"], r["layer"]): r["erank"] for r in rows if r["table"] == "layer"}


@torch.no_grad()
def held_out_loss(model, windows: torch.Tensor) -> float:
    """The mean next-token loss of ``model`` on ``windows``.

    Args:
        model: A causal language model.
        windows: Token ids, windows × tokens.

    Returns:
        The mean loss over every predicted token.
    """
    model.eval()
    total = 0.0
    for chunk in windows.split(100):
        total += float(model(chunk, labels=chunk).loss) * chunk.shape[0]
    model.train()
    return total / windows.shape[0]


def fine_tune(
    step: int,
    seed: int,
    lr: float,
    train: torch.Tensor,
    held: torch.Tensor,
    device: str,
    warmup: int = 0,
) -> list[dict]:  # pragma: no cover - loads models
    """Fine-tune the checkpoint at ``step`` and read the held-out loss as it falls.

    Args:
        step: The checkpoint.
        seed: The seed of the window order.
        lr: The learning rate.
        train: The training windows, on ``device``.
        held: The held-out windows, on ``device``.
        device: Where the model runs.
        warmup: The updates of a linear warmup of the learning rate. 0 means none.

    Returns:
        One row for update 0 and for each :data:`EVAL_EVERY` updates after it.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=f"step{step}", torch_dtype=torch.float32
    ).to(device)
    model.train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rows = [{"table": "run", "step": step, "seed": seed, "lr": lr, "warmup": warmup,
             "update": 0, "loss": round(held_out_loss(model, held), 5)}]  # fmt: skip
    for update, idx in enumerate(batches(train.shape[0], seed), start=1):
        for group in optimiser.param_groups:
            group["lr"] = lr * ramp(update, warmup)
        batch = train[idx]
        with exact_attention_grads(batch.device):
            model(batch, labels=batch).loss.backward()
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        if update % EVAL_EVERY == 0:
            loss = round(held_out_loss(model, held), 5)
            rows.append(
                {
                    "table": "run",
                    "step": step,
                    "seed": seed,
                    "lr": lr,
                    "warmup": warmup,
                    "update": update,
                    "loss": loss,
                }
            )
    return rows


@click.command()
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option(
    "--ranks",
    type=click.Path(dir_okay=False, exists=True, path_type=Path),
    default=Path("papers/neuron-development/results.dormant.jsonl"),
    show_default=True,
)
@click.option("--device", default="cpu", show_default=True)
@click.option("--step", "steps", multiple=True, type=int, help="Default: each of STEPS.")
@click.option("--lr", "lrs", multiple=True, type=float, help="Default: each of LRS.")
@click.option("--seed", "seeds", multiple=True, type=int, help="Default: each of SEEDS.")
@click.option("--warmup", default=0, show_default=True, help="Updates of a linear warmup.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(corpus, ranks, device, steps, lrs, seeds, warmup, out):  # pragma: no cover - loads models
    """Fine-tune each checkpoint on new text for each rate and seed, and write the loss curves.

    Args:
        corpus: The JSONL corpus. Its first documents train and its last 200 are held out.
        ranks: The effective ranks to put beside each checkpoint's summary.
        device: Where the models run.
        steps: The checkpoints. Default: each of STEPS.
        lrs: The learning rates. Default: each of LRS.
        seeds: The seeds. Default: each of SEEDS.
        warmup: The updates of a linear warmup of the learning rate. 0 means none.
        out: The JSONL file for the rows.
    """
    from transformers import AutoTokenizer

    steps, seeds, lrs = tuple(steps) or STEPS, tuple(seeds) or SEEDS, tuple(lrs) or LRS
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    docs = [json.loads(line)["text"] for line in corpus.read_text().splitlines()]
    encode = lambda texts: [w for t in texts for w in cut(tokenizer.encode(t))]  # noqa: E731
    train = torch.tensor(encode(docs[:TRAIN_DOCS]), device=device)
    held = torch.tensor(encode(docs[-200:])[:HELD_OUT], device=device)
    click.echo(f"{train.shape[0]} training windows, {held.shape[0]} held out", err=True)
    rows: list[dict] = []
    for step in steps:
        for lr in lrs:
            for seed in seeds:
                torch.manual_seed(seed)
                rows += fine_tune(step, seed, lr, train, held, device, warmup)
                click.echo(json.dumps(rows[-1]), err=True)
    rows += summarise(rows, read_ranks(ranks))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
