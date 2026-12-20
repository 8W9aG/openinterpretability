"""Unit, input side: each VERIFIED pole's keep test on a changed model (issue #5230).

This is the keep test of ``docs/analyses/base-instruct.md`` (#3375). It moved here from
``scripts/base_instruct.py``, so the interference report and the script share it. Each
neuron pole that stands VERIFIED has its standing record's own probes measured on the base
model and on the changed model. On the changed model, the scale is the record's scale times
a ratio. The ratio is the pole's maximum there over its maximum on the base, over one
corpus sample. A hypothesis *keeps* when the changed readings pass the record's
specificity and sensitivity gates.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import torch

SAMPLE_TOKENS = 20_000
WINDOW = 512
BATCH = 4
GATES = ("specificity", "sensitivity")
# The messages before the probe's user turn, for each template variant (#4105). "one-turn"
# has none, so the template's default system prompt, if any, comes first. "system" puts a
# system prompt of this project's own in place of the default. "turns" puts two earlier
# user and assistant exchanges before the probe, after the default system prompt.
CONTEXTS: dict[str, tuple[dict[str, str], ...]] = {
    "one-turn": (),
    "system": ({"role": "system", "content": "You are a careful assistant. Answer briefly."},),
    "turns": (
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "Name one primary colour."},
        {"role": "assistant", "content": "Red is a primary colour."},
    ),
}


def verified_records(wiki_dir: Path, model: str) -> list:
    """The standing record of each neuron pole of ``model`` that stands VERIFIED.

    Args:
        wiki_dir: The registry wiki root that holds experiment records and errata.
        model: The model name whose VERIFIED neuron poles are collected.

    Returns:
        Standing VERIFIED audit records for all neuron poles of ``model``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     verified_records(Path(d), "openai-community/gpt2")
        []
    """
    from openinterpretability.builder.tree import build_tree
    from openinterpretability.builder.wiki import load_archive
    from openinterpretability.core.errata import load_errata

    out = []
    for node in build_tree(load_archive(wiki_dir), load_errata(wiki_dir)):
        if node.name != model:
            continue
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    if unit.is_neuron and standing.verified:
                        out.append(standing.lead.record)
    return out


def sample_windows(tokenizer, tokens: int = SAMPLE_TOKENS,
                   corpus: Path | str = "corpus.jsonl") -> list[torch.Tensor]:  # fmt: skip
    """``tokens`` tokens of ``corpus`` as rows of :data:`WINDOW` tokens, in batches.

    A batch holds :data:`BATCH` windows. After a GPU ran out of memory, a batch holds
    fewer windows (:func:`devices.batch_scale`, #13246), but always at least one.
    A corpus shorter than ``tokens`` gives the whole windows that it holds (#5909).
    :func:`text_windows` cuts the windows, and refuses a corpus shorter than one window.

    Args:
        tokenizer: Tokenizer that encodes each corpus document into token ids.
        tokens: Target number of tokens to collect before slicing into windows.
        corpus: Path to the JSONL corpus file with one ``text`` field per line.

    Returns:
        List of token-id batch tensors, each with width :data:`WINDOW`.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     p = Path(d) / "corpus.jsonl"
        ...     _ = p.write_text(json.dumps({"text": "a" * 600}), encoding="utf-8")
        ...     batches = sample_windows(lambda s: {"input_ids": list(range(len(s)))},
        ...                              tokens=WINDOW, corpus=p)
        ...     [tuple(b.shape) for b in batches]
        [(1, 512)]
    """
    with open(corpus, encoding="utf-8") as f:  # pragma: no mutate, equivalent: codec case
        return text_windows(tokenizer, (json.loads(line)["text"] for line in f), tokens, corpus)


def text_windows(tokenizer, texts: Iterable[str], tokens: int = SAMPLE_TOKENS,
                 name: object = "the corpus") -> list[torch.Tensor]:  # fmt: skip
    """``tokens`` tokens of ``texts`` as rows of :data:`WINDOW` tokens, in batches.

    :func:`sample_windows` reads a corpus file with it. ``fix reproducible`` and
    ``reproduce`` read a corpus's documents with it (#13621). It reads ``texts`` only until
    it has ``tokens`` tokens.

    Args:
        tokenizer: Tokenizer that encodes each document into token ids.
        texts: The corpus's documents, in order.
        tokens: Target number of tokens to collect before slicing into windows.
        name: The corpus's name, for the error.

    Returns:
        List of token-id batch tensors, each with width :data:`WINDOW`.

    Raises:
        ValueError: The documents hold less than one window.

    Examples:
        >>> batches = text_windows(lambda s: {"input_ids": list(range(len(s)))},
        ...                        ["a" * 600, "b" * 600], tokens=2 * WINDOW)
        >>> [tuple(b.shape) for b in batches]
        [(2, 512)]
        >>> text_windows(lambda s: {"input_ids": [1]}, ["a"], name="c")
        Traceback (most recent call last):
        ...
        ValueError: c holds 1 tokens, less than one window of 512
    """
    ids: list[int] = []
    for text in texts:
        ids += tokenizer(text)["input_ids"]
        if len(ids) >= tokens:
            break
    whole = min(len(ids), tokens) // WINDOW * WINDOW
    if not whole:
        raise ValueError(f"{name} holds {len(ids)} tokens, less than one window of {WINDOW}")
    from openinterpretability.harness.devices import batch_scale

    rows = torch.tensor(ids[:whole]).view(-1, WINDOW)
    size = max(1, BATCH // batch_scale())
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def layer_columns(runner, batches, layer: int, neurons: list[int]) -> torch.Tensor:
    """``[tokens, len(neurons)]``: the neurons' activations over every window.

    Each window's first token is left out.

    Args:
        runner: The model runner to read layer activations from.
        batches: Token-id tensors of shape ``[batch, tokens]`` from :func:`sample_windows`.
        layer: Zero-based transformer layer index to collect activations from.
        neurons: Sorted neuron indices within ``layer`` to select.

    Returns:
        Float32 CPU tensor of shape ``[tokens, len(neurons)]`` across all windows.
    """
    parts = []
    for batch in batches:
        acts = runner.layer_activations({"input_ids": batch.to(runner.device)}, [layer])[layer]
        parts.append(acts[:, 1:, neurons].float().cpu().reshape(-1, len(neurons)))
    return torch.cat(parts)


def pole_max(acts: torch.Tensor, pole: str) -> float:
    """The pole's largest strength in ``acts``.

    Args:
        acts: One-dimensional tensor of raw neuron activations across tokens.
        pole: Which pole to measure, ``"positive"`` or ``"negative"``.

    Returns:
        Maximum non-negative activation strength for ``pole``.

    Examples:
        >>> pole_max(torch.tensor([-3.0, 2.0]), "positive")
        2.0
        >>> pole_max(torch.tensor([-3.0, 2.0]), "negative")
        3.0
    """
    return float((acts.clamp(min=0) if pole == "positive" else (-acts).clamp(min=0)).max())


def pearson(a: torch.Tensor, b: torch.Tensor) -> float | None:
    """Pearson's r of two equal-length vectors, or ``None`` when one is constant.

    Args:
        a: First activation vector across sample tokens.
        b: Second activation vector across the same sample tokens.

    Returns:
        Pearson correlation rounded to four decimal places, or ``None`` when constant.

    Examples:
        >>> pearson(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0, 6.0]))
        1.0
        >>> pearson(torch.tensor([1.0, 1.0]), torch.tensor([2.0, 3.0])) is None
        True
    """
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    denom = float(a.norm() * b.norm())
    return round(float((a * b).sum()) / denom, 4) if denom > 0 else None


def sample_stats(base, instruct, batches, records) -> dict[str, dict]:
    """``{slug: {"ratio", "pearson"}}`` from one pass of each model per layer.

    Args:
        base: The base model runner used as the reference side.
        instruct: The compared model runner to measure scale ratio and correlation on.
        batches: Token-id batches from :func:`sample_windows`.
        records: Standing VERIFIED records whose neuron poles are measured.

    Returns:
        Mapping from unit slug to its scale ``ratio`` and ``pearson`` correlation.
    """
    by_layer: dict[int, list] = defaultdict(list)
    for r in records:
        by_layer[r.submission.identifier.layer].append(r.submission.identifier)
    out = {}
    for layer, idents in sorted(by_layer.items()):
        neurons = sorted({i.neuron_idx for i in idents})
        a = layer_columns(base, batches, layer, neurons)
        b = layer_columns(instruct, batches, layer, neurons)
        for ident in idents:
            col = neurons.index(ident.neuron_idx)
            top = pole_max(a[:, col], ident.pole)
            ratio = pole_max(b[:, col], ident.pole) / top if top > 0 else None
            out[ident.slug] = {"ratio": ratio, "pearson": pearson(a[:, col], b[:, col])}
        print(f"layer {layer}: {len(idents)} poles", file=sys.stderr)
    return out


def chat_strength(runner, unit, text: str, template=None, context=()) -> float | None:
    """The unit's peak over ``text``'s tokens, with ``text`` as a user turn of the template.

    ``template`` is the tokenizer whose chat template renders the turn, by default the
    runner's own. A base model and its instruct model can then read one rendered text,
    since their templates' default system prompts differ (#5126). ``context`` holds the
    messages that come before the user turn, as in :data:`CONTEXTS`. ``None`` when no
    token overlaps the text.

    Args:
        runner: The model runner that computes token strengths.
        unit: The neuron pole unit whose peak strength is read.
        text: The probe text placed inside the user turn.
        template: Optional tokenizer whose chat template renders ``text``.
        context: The messages before the user turn, each a ``role`` and ``content`` dict.

    Returns:
        Maximum strength over tokens overlapping ``text``, or ``None`` if none overlap.
    """
    tokenizer = runner.tokenizer
    turn = [*context, {"role": "user", "content": text}]
    chat = (template or tokenizer).apply_chat_template(
        turn, tokenize=False, add_generation_prompt=False
    )
    start = chat.rindex(text)  # the last user turn, after any system turn or earlier turn
    offsets = tokenizer(chat, return_offsets_mapping=True)["offset_mapping"]
    strengths = unit.strengths(runner, chat)[0]
    held = [
        float(strengths[i])
        for i, (a, b) in enumerate(offsets)
        if a < start + len(text) and b > start and i < len(strengths)
    ]
    return max(held) if held else None


def chat_probes(runner, unit, probes, scale: float, threshold: float, template=None,
                context=()):  # fmt: skip
    """:func:`measure_probes`'s results, with each probe read by :func:`chat_strength`.

    ``template`` renders the chat turn, and ``context`` comes before it, as in
    :func:`chat_strength`.

    Args:
        runner: The model runner that scores each probe.
        unit: The neuron pole unit under test.
        probes: Adversarial probes (hard negatives and positive holdouts) to evaluate.
        scale: Positive activation scale that must be above zero for a probe to fire.
        threshold: Minimum strength for a probe to count as active.
        template: Optional tokenizer whose chat template renders each probe.
        context: The messages before each probe's user turn.

    Returns:
        Three-tuple of probe results, ``None`` and ``None`` matching ``measure_probes``.
    """
    from openinterpretability.core.schemas import AdversarialTestResult

    results = []
    for probe in probes:
        strength = chat_strength(runner, unit, probe.text, template, context)
        active = strength is not None and scale > 0 and strength >= threshold
        results.append(
            AdversarialTestResult(
                kind="positive_holdout" if probe.expected_active else "hard_negative",
                prompt=probe.text, passed=strength is not None and active == probe.expected_active,
                expected_active=probe.expected_active,
                activation=None if strength is None else round(strength, 6),
                detail=probe.rationale, measured=strength is not None,
            )
        )  # fmt: skip
    return results, None, None


def readings(runner, record, scale_factor: float = 1.0, chat: bool = False,
             template=None, context=()) -> dict:  # fmt: skip
    """The record's probes measured on ``runner``: rates, and the two gates.

    With ``chat``, each probe is read inside the chat template (:func:`chat_strength`),
    rendered by ``template`` when it is given, after the messages in ``context``.

    Args:
        runner: The model runner to measure the record's probes on.
        record: The standing VERIFIED experiment record that supplies probes and policy.
        scale_factor: Multiplier applied to the settled scale, usually the pole max ratio.
        chat: Whether to wrap each probe in a chat user turn before scoring.
        template: Optional tokenizer whose chat template renders probes when ``chat`` is true.
        context: The messages before each probe's user turn when ``chat`` is true.

    Returns:
        Dict with specificity, sensitivity, balanced accuracy, ``passes`` and ``failed``.
    """
    from openinterpretability.agents.review_measurements import (
        measure_probes,
        settle_first_token_floor,
    )
    from openinterpretability.agents.reviewer import AdversarialProbe, review_metrics
    from openinterpretability.core.schemas import ReviewPolicy

    policy = record.verdict.policy or ReviewPolicy()
    probes = [
        AdversarialProbe(text=r.prompt, expected_active=r.expected_active, rationale="")
        for r in record.verdict.adversarial_test_results
        if r.kind in ("hard_negative", "positive_holdout")
    ]
    _, unit, scale = settle_first_token_floor(record.submission, runner, policy)
    scale *= scale_factor
    threshold = policy.activation_threshold * scale
    if chat:
        results, _, _ = chat_probes(runner, unit, probes, scale, threshold, template, context)
    else:
        results, _, _ = measure_probes(runner, unit, probes, scale, threshold)
    metrics = review_metrics(results, policy, independent=True)
    return {
        "specificity": metrics.specificity, "sensitivity": metrics.sensitivity,
        "balanced_accuracy": metrics.balanced_accuracy,
        "passes": all(metrics.gates[g] for g in GATES),
        "failed": [g for g in GATES if not metrics.gates[g]],
    }  # fmt: skip


def wilson(k: int, n: int) -> list[float]:
    """The 95% Wilson interval of ``k`` successes in ``n``.

    Args:
        k: Number of observed successes.
        n: Total number of trials. Zero returns ``[0.0, 1.0]``.

    Returns:
        Two-element ``[low, high]`` 95% Wilson interval rounded to four decimal places.

    Examples:
        >>> wilson(8, 10)
        [0.4902, 0.9433]
        >>> wilson(0, 0)
        [0.0, 1.0]
    """
    if n == 0:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]
