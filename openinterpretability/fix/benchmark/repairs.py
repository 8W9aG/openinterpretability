"""Proxy-only Pythia-70m repairs for the missed-copy study (#15498)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import click
import torch
from torch import nn

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA
from openinterpretability.capability.run import encode, read_items
from openinterpretability.cli import _load_runner
from openinterpretability.cli.runs.cli_fix import fix_group
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.fix import arms, family
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.fix.layer import NewLayer
from openinterpretability.fix.leakage import check_no_leak
from openinterpretability.interference import keep
from openinterpretability.patches.graph import Graph

SEED = 15498


def datasets(path):
    """Exclude the diagnosis split and check both benchmarks for leaks.

    Args:
        path: JSONL from fix proxies.

    Returns:
        Test items by benchmark and four sets of training rows.

    Raises:
        click.ClickException: Wrong model or benchmark.

    Examples:
        >>> path = getfixture("tmp_path") / "empty.jsonl"
        >>> _ = path.write_text("")
        >>> datasets(path)
        Traceback (most recent call last):
        click.exceptions.ClickException: Expected LAMBADA proxies for Pythia-70m.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or rows[0].get("model") != family.MODEL or rows[0].get("benchmark") != LAMBADA.name:
        raise click.ClickException("Expected LAMBADA proxies for Pythia-70m.")
    proxies = [r for r in rows if r["table"] == "proxy"]
    tests = {}
    # A context can end inside the answer, so check the full completion too.
    for benchmark in (LAMBADA, ARC_EASY):
        items = read_items(benchmark)
        check_no_leak(
            [r["prompt"] + r["token"] for r in proxies] + [r["prompt"] for r in proxies],
            benchmark,
            [q.context for q in items],
        )
        skip = set(diagnosis_part(len(items))) if benchmark == LAMBADA else set()
        tests[benchmark.name] = [q for i, q in enumerate(items) if i not in skip]
    missed = [r for r in proxies if r["arm"] == "mechanism"]
    matched = [r for r in missed if r["matched"]]
    return tests, dict(
        matched=matched,
        missed=missed,
        surface=[r for r in proxies if r["arm"] == "surface"],
        random=random.Random(SEED).sample(missed, len(matched)),
    )


def prepare(tok, items):
    """Group options of similar length for a right-padded causal pass.

    Args:
        tok: The Pythia tokenizer.
        items: Benchmark questions.

    Yields:
        Token IDs, target positions, labels and original option indices.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.capability.definitions import Question
        >>> tok = SimpleNamespace(encode=lambda s, **kw: list(map(int, s)))
        >>> batch = next(prepare(tok, [Question("12", ("34",))]))
        >>> [part.tolist() for part in batch[:4]]
        [[[1, 2, 3]], [0, 0], [1, 2], [3, 4]]
    """
    texts = [encode(tok, q.context, choice) for q in items for choice in q.options]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i][0]))
    # Only target positions need a projection to the full vocabulary.
    for start in range(0, len(order), 64):
        group = order[start : start + 64]
        width = len(texts[group[-1]][0]) - 1
        ids, rows, cols, targets, owners = [], [], [], [], []
        for row, i in enumerate(group):
            seq, n = texts[i]
            ids.append(seq[:-1] + [0] * (width - len(seq) + 1))
            for pos in range(len(seq) - n, len(seq)):
                rows.append(row)
                cols.append(pos - 1)
                targets.append(seq[pos])
                owners.append(i)
        yield (
            torch.tensor(ids),
            torch.tensor(rows),
            torch.tensor(cols),
            torch.tensor(targets),
            owners,
        )


def logits(model, ids, rows, cols):
    """Project only the hidden states that predict target tokens.

    Args:
        model: Frozen Pythia model.
        ids: Right-padded token IDs.
        rows: Batch indices.
        cols: Positions that predict the targets.

    Returns:
        One vocabulary vector per position.

    Examples:
        >>> from types import SimpleNamespace
        >>> def read(input_ids, use_cache):
        ...     return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))
        >>> model = SimpleNamespace(gpt_neox=read, get_output_embeddings=nn.Identity)
        >>> logits(model, torch.tensor([[1, 2]]), [0], [1]).tolist()
        [[2.0]]
    """
    hidden = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
    return model.get_output_embeddings()(hidden[rows, cols]).float()


@torch.no_grad()
def score(model, items, batches, read=logits):
    """Apply the greedy or multiple-choice rule in the original order.

    Args:
        model: Frozen Pythia model.
        items: Benchmark questions.
        batches: Batches from prepare.
        read: The logit function, with an optional output correction.

    Returns:
        One bit per item, with 1 for a correct response.

    Examples:
        >>> from openinterpretability.capability.definitions import Question
        >>> from types import SimpleNamespace
        >>> batch = (torch.tensor([[1]]), torch.tensor([0]), torch.tensor([0]),
        ...          torch.tensor([1]), [0])
        >>> read = lambda *args: torch.tensor([[0.0, 1.0]])
        >>> score(SimpleNamespace(device="cpu"), [Question("a", ("b",))], [batch], read)
        '1'
    """
    size = sum(len(q.options) for q in items)
    correct = [True] * size
    probs = [0.0] * size
    for ids, rows, cols, targets, owners in batches:
        scores = read(model, ids.to(model.device), rows.to(model.device), cols.to(model.device))
        chosen = (
            scores.log_softmax(-1).gather(1, targets.to(model.device)[:, None]).flatten().tolist()
        )
        hits = (scores.argmax(-1).cpu() == targets).tolist()
        for i, p, hit in zip(owners, chosen, hits, strict=True):
            correct[i] &= hit
            probs[i] += p
    marks = []
    # ARC-Easy uses the total log probability. The first option wins a tie.
    offset = 0
    for q in items:
        count = len(q.options)
        right = (
            correct[offset]
            if count == 1
            else max(range(count), key=lambda j: probs[offset + j]) == q.right
        )
        marks.append(str(int(right)))
        offset += count
    return "".join(marks)


class Width(NewLayer):
    """Add parallel GELU units to the last MLP, with zero initial output."""

    def __enter__(self):
        mlp = self.graph.layers[-1].mlp

        def widen(_module, args, out):
            """Use the same normalised input as the existing units.

            Args:
                _module: Original MLP.
                args: Inputs to the MLP.
                out: Original MLP output.

            Returns:
                The original output plus the new branch.
            """
            x = args[0]
            return out + nn.functional.gelu(x @ self.w1.T + self.b1) @ self.w2.T + self.b2

        self.handles.append(mlp.register_forward_hook(widen))
        return self


def change(model, kind):
    """Start each repair at the unchanged model.

    Args:
        model: Frozen Pythia model.
        kind: B, C, depth or width.

    Returns:
        A context manager that removes the repair on exit.

    Examples:
        >>> from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        >>> config = GPTNeoXConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
        ...                        num_hidden_layers=6, num_attention_heads=2)
        >>> model = GPTNeoXForCausalLM(config)
        >>> change(model, "width").w2.shape
        torch.Size([16, 64])
    """
    graph = Graph(model)
    if kind in ("B", "C"):
        return arms.Adapters(graph, arms.sites(kind, graph, family.Layout()), 1, SEED).to(
            model.device
        )
    cls = Width if kind == "width" else NewLayer
    return cls(graph, 5, 64, model.config.hidden_size, SEED).to(model.device)


def fit(model, tok, rows, adapter, anneal):
    """Fit with cross entropy on proxy tokens alone.

    Args:
        model: Frozen Pythia model.
        tok: The Pythia tokenizer.
        rows: Proxy training rows.
        adapter: Active trainable branch.
        anneal: Whether to vary the learning rate.

    Returns:
        Number of correct training predictions after the last step.

    Examples:
        >>> from types import SimpleNamespace
        >>> from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        >>> config = GPTNeoXConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
        ...                        num_hidden_layers=6, num_attention_heads=2)
        >>> model = GPTNeoXForCausalLM(config).eval().requires_grad_(False)
        >>> tok = SimpleNamespace(encode=lambda s, **kw: list(map(int, s)))
        >>> with change(model, "width") as adapter:
        ...     fit(model, tok, [], adapter, False)
        Traceback (most recent call last):
        ValueError: Sample larger than population or is negative
    """
    rng = random.Random(SEED)
    params = adapter.parameters()
    optimizer = torch.optim.Adam(params, lr=0.003)

    def predictions(batch):
        """Select the last real position of each proxy.

        Args:
            batch: Proxy rows.

        Returns:
            Logits and targets for the batch.
        """
        ids, _, last = family.encode(tok, [r["prompt"] for r in batch], model.device)
        labels = torch.tensor([family.token(tok, r["token"]) for r in batch], device=model.device)
        return logits(model, ids, torch.arange(len(batch), device=model.device), last), labels

    # The annealed schedule warms up for ten steps and cools over the last twenty.
    for step in range(40):
        optimizer.zero_grad()
        scores, labels = predictions(rng.sample(rows, 16))
        nn.functional.cross_entropy(scores, labels).backward()
        factor = min(1, (step + 1) / 10, (40 - step) / 20) if anneal else 1
        optimizer.param_groups[0]["lr"] = 0.003 * factor
        optimizer.step()
    with torch.no_grad():
        scores, labels = predictions(rows)
        return int((scores.argmax(-1) == labels).sum())


@fix_group.command(name="benchmark")
@click.option(
    "--proxies",
    "path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="The Pythia-70m LAMBADA JSONL from fix proxies.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="New JSONL file for the base and eleven repairs.",
)
@click.option("--device", default="cpu", show_default=True)
def run(  # long-function: one experiment in measurement order
    path: Path, out: Path, device: str
) -> None:
    """Compare missed-copy repairs on held-out LAMBADA and ARC-Easy with Pythia-70m.

    Args:
        path: JSONL from fix proxies.
        out: New results file.
        device: Torch device.

    Raises:
        click.ClickException: Output exists or too few matches.

    Examples:
        >>> from click.testing import CliRunner
        >>> "--proxies" in CliRunner().invoke(run, ["--help"]).output
        True
    """
    from contextlib import nullcontext

    if out.exists():
        raise click.ClickException(f"Output already exists: {out}")
    tests, groups = datasets(path)
    if min(map(len, groups.values())) < 16:
        raise click.ClickException("Need at least 16 proxies per group for a batch.")
    print("guard passed", {k: len(g) for k, g in groups.items()})
    runner = _load_runner(family.MODEL, device, "float32")
    model, tok = runner.model, runner.tokenizer
    model.eval().requires_grad_(False)
    # Right padding cannot affect earlier tokens in this causal model.
    batches = {k: list(prepare(tok, v)) for k, v in tests.items()}
    windows = keep.sample_windows(tok, 1024)[0].to(device)
    with torch.no_grad():
        base = model(windows).logits.float().log_softmax(-1)
    print("registry")
    records = random.Random(SEED).sample(keep.verified_records(DEFAULT_WIKI_DIR, family.MODEL), 24)
    plans = (
        [("base", "none", False)]
        + [
            (kind, "matched", anneal)
            for kind in ("B", "C", "depth", "width")
            for anneal in (False, True)
        ]
        + [("depth", group, False) for group in ("random", "missed", "surface")]
    )
    for kind, group, anneal in plans:
        print(kind, group, anneal)
        row = dict(arm=kind, group=group, anneal=anneal)
        adapter = change(model, kind) if kind != "base" else nullcontext()
        with adapter:
            if kind != "base":
                row["parameters"] = sum(p.numel() for p in adapter.parameters())
                row["train"] = len(groups[group])
                row["fitted"] = fit(model, tok, groups[group], adapter, anneal)
            with torch.no_grad():
                row["kl"] = float(arms.corpus_kl(model, base, windows))
                print(row)
                for name, items in tests.items():
                    row[name] = score(model, items, batches[name])
                    print(name, row[name].count("1"))
                row["registry"] = "".join(
                    str(int(keep.readings(runner, r)["passes"])) for r in records
                )
        print(row["registry"])
        with out.open("a", encoding="utf-8") as file:
            print(json.dumps(row), file=file)
