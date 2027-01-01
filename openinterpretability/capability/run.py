"""Score a model on a capability benchmark: read the pinned data, then test each item."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.capability.definitions import CapabilityBenchmark, Question

BATCH_TOKENS = 8192  # the most tokens in one batch
# The most predictions in one batch. Each holds a float for each word of the vocabulary, so
# this many take 1.2 GB for Qwen2.5 in float32.
BATCH_PREDICTIONS = 2048
LOG_STEPS = 20  # about this many progress lines in a run

Text = tuple[list[int], int]  # a text's tokens, and how many of them are the target's


@dataclass(frozen=True)
class Reading:
    """What the model makes of one text's target, given the true tokens before each token."""

    top: bool  # each token of the target is the model's top prediction
    log_prob: float  # the total log-probability of the target's tokens


def read_items(benchmark: CapabilityBenchmark) -> list[Question]:
    """The benchmark's items, from its pinned file of JSON lines or parquet.

    Args:
        benchmark: The benchmark to read.

    Returns:
        The items, in the file's order.

    Raises:
        ValueError: The file's hash or its number of items is not the pinned one.

    Examples:
        >>> from dataclasses import replace
        >>> from openinterpretability.capability.definitions import LAMBADA
        >>> file = getfixture("tmp_path") / "items.jsonl"
        >>> size = file.write_text('{"text": "He sat by the fire"}')
        >>> patch = getfixture("monkeypatch")  # so that nothing is downloaded
        >>> patch.setattr("huggingface_hub.hf_hub_download", lambda *args, **kwargs: file)
        >>> sha256 = hashlib.sha256(file.read_bytes()).hexdigest()
        >>> read_items(replace(LAMBADA, sha256=sha256, items=1))
        [Question(context='He sat by the', options=(' fire',), right=0)]
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        benchmark.repo, benchmark.file, repo_type="dataset", revision=benchmark.revision
    )
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != benchmark.sha256:
        raise ValueError(f"{benchmark.file} has SHA-256 {found}, not {benchmark.sha256}")
    if benchmark.file.endswith(".parquet"):
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        rows = [json.loads(line) for line in data.splitlines()]
    items = [benchmark.question(row) for row in rows]
    if len(items) != benchmark.items:
        raise ValueError(f"{benchmark.file} has {len(items)} items, not {benchmark.items}")
    return items


def encode(tokenizer, context: str, target: str) -> Text:
    """The tokens of ``context + target``, and how many of them are the target's.

    The whole text is tokenised at once. The target's tokens are the ones after as many tokens
    as the context alone has.

    Args:
        tokenizer: The model's tokenizer.
        context: The text that the model reads.
        target: The text that it must continue with.

    Returns:
        The token ids and the target's token count.

    Raises:
        ValueError: The context or the target has no token of its own.

    Examples:
        >>> from types import SimpleNamespace
        >>> letters = SimpleNamespace(encode=lambda text, add_special_tokens: list(text))
        >>> encode(letters, "ab", "c")
        (['a', 'b', 'c'], 1)
    """
    ids = tokenizer.encode(context + target, add_special_tokens=False)
    before = len(tokenizer.encode(context, add_special_tokens=False))
    if not 0 < before < len(ids):
        raise ValueError(f"no token of its own for the context or for the target {target!r}")
    return ids, len(ids) - before


def batches(
    texts: Sequence[Text], most: int = BATCH_TOKENS, predictions: int = BATCH_PREDICTIONS
) -> Iterator[list[int]]:
    """Groups of text indices for one forward pass each, the longest texts first.

    The texts of a group have the same number of tokens. So no batch has padding, and a
    patch's hooks see only the texts' own tokens.

    Args:
        texts: The encoded texts.
        most: The most tokens in one batch. One text longer than this is a batch alone.
        predictions: The most predictions in one batch. Each text of a batch needs as many as
            the longest target of its length has tokens, and one more.

    Yields:
        Indices into ``texts``.

    Examples:
        >>> list(batches([([1, 2], 1), ([1, 2, 3], 1), ([3, 4], 1), ([5, 6], 1)], most=4))
        [[1], [0, 2], [3]]
    """
    lengths: dict[int, list[int]] = {}
    for i, (ids, _) in enumerate(texts):
        lengths.setdefault(len(ids), []).append(i)
    for length in sorted(lengths, reverse=True):
        group = lengths[length]
        each = max(texts[i][1] for i in group) + 1
        size = max(1, min(most // length, predictions // each))
        for start in range(0, len(group), size):
            yield group[start : start + size]


@torch.no_grad()
def read_targets(
    model, texts: Sequence[Text], progress: Callable[[int, int], None] | None = None
) -> list[Reading]:
    """Read each text once, and say how the model predicts its target.

    Args:
        model: A loaded causal language model, with a patch applied or not.
        texts: The encoded texts (:func:`encode`).
        progress: Called after each batch with the tokens done and the number of texts done.

    Returns:
        One reading for each text, in order.

    Examples:
        >>> from types import SimpleNamespace
        >>> class NextToken(torch.nn.Linear):  # it always predicts the token plus one
        ...     def forward(self, input_ids, use_cache, logits_to_keep):
        ...         scores = 100.0 * torch.nn.functional.one_hot(input_ids + 1, 9)
        ...         return SimpleNamespace(logits=scores[:, -logits_to_keep:])
        >>> read_targets(NextToken(1, 1), [([1, 2], 1), ([1, 5], 1)])
        [Reading(top=True, log_prob=0.0), Reading(top=False, log_prob=-100.0)]
    """
    from openinterpretability.harness.runtime.devices import batch_scale

    device = next(model.parameters()).device
    scale = batch_scale()  # above 1 after the GPU ran out of memory
    readings: dict[int, Reading] = {}
    tokens = 0
    for group in batches(texts, BATCH_TOKENS // scale, BATCH_PREDICTIONS // scale):
        ids = torch.tensor([texts[i][0] for i in group], device=device)
        longest = max(texts[i][1] for i in group)
        # The prediction of a token is at the position before it.
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=longest + 1).logits
        for row, i in enumerate(group):  # one at a time, so that no second copy fills the GPU
            count = texts[i][1]
            target, scores = ids[row, -count:], logits[row, -count - 1 : -1].float()
            picked = scores.log_softmax(-1).gather(-1, target.unsqueeze(-1))
            readings[i] = Reading(bool((scores.argmax(-1) == target).all()), float(picked.sum()))
        tokens += ids.numel()
        if progress is not None:
            progress(tokens, len(readings))
    return [readings[i] for i in range(len(texts))]


def winning_option(readings: Sequence[Reading]) -> int:
    """Return the first option with the highest total log probability.

    Args:
        readings: One result per option in question order.

    Returns:
        Zero-based index of the winning option.

    Examples:
        >>> winning_option([Reading(False, -2.), Reading(False, -1.), Reading(False, -1.)])
        1
    """
    return max(range(len(readings)), key=lambda i: readings[i].log_prob)


def score_items(
    model,
    tokenizer,
    benchmark: CapabilityBenchmark,
    items: Sequence[Question],
    say: Callable[[str], None] = lambda _: None,
) -> str:
    """Test each item by the benchmark's rule.

    In a ``greedy`` test, an item is right when each token of its option is the model's top
    prediction. In a ``choice`` test, it is right when its right option has the highest total
    log-probability. The first option wins a tie.

    Args:
        model: A loaded causal language model, with a patch applied or not.
        tokenizer: The model's tokenizer.
        benchmark: The benchmark that the items are from.
        items: The items (:func:`read_items`).
        say: Prints one line of progress.

    Returns:
        One character for each item, in order: ``1`` when the item is right, else ``0``.

    Examples:
        >>> from openinterpretability.capability.definitions import ARC_EASY
        >>> patch = getfixture("monkeypatch")  # so that no model is needed
        >>> read = [Reading(False, -3.0), Reading(False, -2.0)]
        >>> patch.setattr("openinterpretability.capability.run.read_targets", lambda *args: read)
        >>> from types import SimpleNamespace
        >>> letters = SimpleNamespace(encode=lambda text, add_special_tokens: list(text))
        >>> score_items(None, letters, ARC_EASY, [Question("It is", (" ice", " hot"), 1)])
        '1'
    """
    texts = [encode(tokenizer, item.context, option) for item in items for option in item.options]
    readings = iter(read_targets(model, texts, progress_lines(texts, say)))
    marks = []
    for item in items:
        own = [next(readings) for _ in item.options]
        if benchmark.test == "greedy":
            right = own[item.right].top
        else:
            right = winning_option(own) == item.right
        marks.append("1" if right else "0")
    return "".join(marks)


def progress_lines(
    texts: Sequence[Text],
    say: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[int, int], None]:
    """A ``progress`` function that prints ``i/N`` and the time left, about 20 times.

    The time left comes from the tokens that are left, because the longest texts go first.

    Args:
        texts: The encoded texts of the run.
        say: Prints one line.
        clock: Gives the time in seconds.

    Returns:
        The function to give to :func:`read_targets`.

    Examples:
        >>> times = iter([0.0, 10.0])
        >>> show = progress_lines([([1, 2, 3], 1), ([1], 1)], print, lambda: next(times))
        >>> show(3, 1)
        1/2 texts, about 3 s left
    """
    total, start = sum(len(ids) for ids, _ in texts), clock()
    shown = [0]

    def show(tokens: int, done: int) -> None:
        """Print a line when enough tokens are done since the last one.

        Args:
            tokens: The number of tokens done.
            done: The number of texts done.
        """
        step = tokens * LOG_STEPS // total
        if step > shown[0]:
            shown[0] = step
            left = (clock() - start) * (total - tokens) / tokens
            say(f"{done}/{len(texts)} texts, about {left:.0f} s left")

    return show
