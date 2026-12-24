"""The no-leakage rule of a benchmark fix: no fitted prompt may come from the benchmark (#15498).

A fix that targets a capability benchmark may fit only on proxy prompts. The benchmark's items
are for evaluation and diagnosis. :func:`check_no_leak` stops a plan when a prompt of the family
file is one of the benchmark's contexts, or has one inside it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from openinterpretability.capability.definitions import CapabilityBenchmark


def normalise(text: str) -> str:
    """Lower-case a text and collapse each run of white space to one space.

    Args:
        text: The text.

    Returns:
        The normalised text.

    Examples:
        >>> normalise("  The  Cat\\nsat ")
        'the cat sat'
    """
    return " ".join(text.lower().split())


def leaked(prompts: Iterable[str], contexts: Iterable[str]) -> list[str]:
    """The prompts that equal a benchmark context, or that contain one.

    An empty context never matches. A prompt that holds a context holds the benchmark's text.

    Args:
        prompts: The prompts that the fix fits or keeps.
        contexts: The benchmark items' contexts.

    Returns:
        The leaking prompts, as given, in their order.

    Examples:
        >>> leaked(["A cat sat", "A dog ran"], ["a  CAT sat", ""])
        ['A cat sat']
        >>> leaked(["Say: the cat sat down"], ["The cat sat"])
        ['Say: the cat sat down']
        >>> leaked(["the cat"], ["The cat sat"])
        []
    """
    keys = {k for k in map(normalise, contexts) if k}
    return [p for p in prompts if any(k in normalise(p) for k in keys)]


def family_prompts(family: Path) -> list[str]:
    """The prompts of the train and retain splits of a family file.

    Args:
        family: The family file, in JSON lines.

    Returns:
        The prompts, in the file's order.

    Examples:
        >>> file = getfixture("tmp_path") / "family.jsonl"
        >>> rows = [{"table": "metadata"}, {"table": "prompt", "prompt": "a", "split": "train"},
        ...         {"table": "prompt", "prompt": "b", "split": "heldout"},
        ...         {"table": "prompt", "prompt": "c", "split": "retain"}]
        >>> size = file.write_text("\\n".join(json.dumps(r) for r in rows))
        >>> family_prompts(file)
        ['a', 'c']
    """
    rows = [json.loads(line) for line in family.read_bytes().splitlines()]
    return [r["prompt"] for r in rows
            if r.get("table") == "prompt" and r.get("split") in ("train", "retain")]  # fmt: skip


def check_no_leak(
    prompts: Iterable[str], benchmark: CapabilityBenchmark, contexts: Iterable[str]
) -> None:
    """Stop when a fitted prompt comes from the benchmark.

    Args:
        prompts: The prompts that the fix fits or keeps.
        benchmark: The target benchmark, for the message.
        contexts: Its items' contexts.

    Raises:
        ValueError: A prompt equals or contains a context of the benchmark.

    Examples:
        >>> from openinterpretability.capability.definitions import LAMBADA
        >>> check_no_leak(["a dog"], LAMBADA, ["the cat sat"])
        >>> check_no_leak(["The cat sat"], LAMBADA, ["the cat sat"])
        Traceback (most recent call last):
        ValueError: 1 prompt(s) come from lambada-openai: 'The cat sat'
    """
    found = leaked(prompts, contexts)
    if found:
        shown = ", ".join(repr(p) for p in found[:3])
        raise ValueError(f"{len(found)} prompt(s) come from {benchmark.name}: {shown}")


def guard_benchmark(
    family: Path, benchmark: CapabilityBenchmark, contexts: Iterable[str], out: Path
) -> None:
    """Stop when a prompt of the family comes from the benchmark, and note the target.

    Args:
        family: The family file.
        benchmark: The target benchmark.
        contexts: Its items' contexts.
        out: The plan's folder, which gets ``benchmark.json``.

    Examples:
        >>> from openinterpretability.capability.definitions import LAMBADA
        >>> tmp = getfixture("tmp_path")
        >>> row = {"table": "prompt", "prompt": "a dog", "split": "train"}
        >>> size = (tmp / "f.jsonl").write_text(json.dumps(row))
        >>> guard_benchmark(tmp / "f.jsonl", LAMBADA, ["the cat"], tmp / "plan")
        >>> (tmp / "plan" / "benchmark.json").read_text()
        '{"benchmark": "lambada-openai"}'
    """
    check_no_leak(family_prompts(family), benchmark, contexts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_bytes(json.dumps({"benchmark": benchmark.name}).encode())
