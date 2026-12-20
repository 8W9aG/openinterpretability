"""Score a model on a capability benchmark: read the pinned data, then test each item."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import torch

from openinterpretability.capability.definitions import CapabilityBenchmark

BATCH_TOKENS = 8192  # the most tokens in one batch
LOG_STEPS = 20  # about this many progress lines in a run

Item = tuple[list[int], int]  # a passage's tokens, and how many of them are the target's


def read_items(benchmark: CapabilityBenchmark) -> list[tuple[str, str]]:
    """Each item's context and target, from the benchmark's pinned file.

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
        [('He sat by the', ' fire')]
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        benchmark.repo, benchmark.file, repo_type="dataset", revision=benchmark.revision
    )
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != benchmark.sha256:
        raise ValueError(f"{benchmark.file} has SHA-256 {found}, not {benchmark.sha256}")
    items = [benchmark.split(json.loads(line)) for line in data.splitlines()]
    if len(items) != benchmark.items:
        raise ValueError(f"{benchmark.file} has {len(items)} items, not {benchmark.items}")
    return items


def encode(tokenizer, context: str, target: str) -> Item:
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


def batches(items: Sequence[Item], most: int = BATCH_TOKENS) -> Iterator[list[int]]:
    """Groups of item indices for one forward pass each, the longest passages first.

    The passages of a group have the same number of tokens. So no batch has padding, and a
    patch's hooks see only the passages' own tokens.

    Args:
        items: The encoded items.
        most: The most tokens in one batch. One passage longer than this is a batch alone.

    Yields:
        Indices into ``items``.

    Examples:
        >>> list(batches([([1, 2], 1), ([1, 2, 3], 1), ([3, 4], 1), ([5, 6], 1)], most=4))
        [[1], [0, 2], [3]]
    """
    lengths: dict[int, list[int]] = {}
    for i, (ids, _) in enumerate(items):
        lengths.setdefault(len(ids), []).append(i)
    for length in sorted(lengths, reverse=True):
        group, size = lengths[length], max(1, most // length)
        for start in range(0, len(group), size):
            yield group[start : start + size]


@torch.no_grad()
def score_items(
    model, items: Sequence[Item], progress: Callable[[int, int], None] | None = None
) -> str:
    """Test each item: is every token of its target the model's top prediction?

    Args:
        model: A loaded causal language model, with a patch applied or not.
        items: The encoded items (:func:`encode`).
        progress: Called after each batch with the tokens done and the number of items done.

    Returns:
        One character for each item, in order: ``1`` when the item is right, else ``0``.

    Examples:
        >>> from types import SimpleNamespace
        >>> class NextToken(torch.nn.Linear):  # it always predicts the token plus one
        ...     def forward(self, input_ids, use_cache, logits_to_keep):
        ...         scores = torch.nn.functional.one_hot(input_ids + 1, 9)
        ...         return SimpleNamespace(logits=scores[:, -logits_to_keep:])
        >>> score_items(NextToken(1, 1), [([1, 2], 1), ([1, 5], 1)])
        '10'
    """
    device = next(model.parameters()).device
    right = ["0"] * len(items)
    tokens = done = 0
    for group in batches(items):
        ids = torch.tensor([items[i][0] for i in group], device=device)
        longest = max(items[i][1] for i in group)
        # The prediction of a token is at the position before it.
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=longest + 1).logits
        hits = logits[:, -longest - 1 : -1].argmax(-1) == ids[:, -longest:]
        for row, i in enumerate(group):
            if bool(hits[row, -items[i][1] :].all()):
                right[i] = "1"
        tokens, done = tokens + ids.numel(), done + len(group)
        if progress is not None:
            progress(tokens, done)
    return "".join(right)


def progress_lines(
    items: Sequence[Item],
    say: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[int, int], None]:
    """A ``progress`` function that prints ``i/N`` and the time left, about 20 times.

    The time left comes from the tokens that are left, because the longest passages go first.

    Args:
        items: The encoded items of the run.
        say: Prints one line.
        clock: Gives the time in seconds.

    Returns:
        The function to give to :func:`score_items`.

    Examples:
        >>> times = iter([0.0, 10.0])
        >>> show = progress_lines([([1, 2, 3], 1), ([1], 1)], print, lambda: next(times))
        >>> show(3, 1)
        1/2 items, about 3 s left
    """
    total, start = sum(len(ids) for ids, _ in items), clock()
    shown = [0]

    def show(tokens: int, done: int) -> None:
        """Print a line when enough tokens are done since the last one.

        Args:
            tokens: The number of tokens done.
            done: The number of items done.
        """
        step = tokens * LOG_STEPS // total
        if step > shown[0]:
            shown[0] = step
            left = (clock() - start) * (total - tokens) / tokens
            say(f"{done}/{len(items)} items, about {left:.0f} s left")

    return show
