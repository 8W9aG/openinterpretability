"""Where a scan's forward pass runs, and the exact measurement of its top candidates.

A runner can carry a ``scan_backend``, an
:class:`~openinterpretability.harness.ane.backend.AneScan`. It runs the scan's forward pass on
Apple's Neural Engine (ANE). The device planner (``harness/devices.py``) adds it when the GPU is
busy. The ANE computes in fp16, about 1% from fp32. So after the pass, :func:`rescore_scan` measures
each pole's strongest candidates again on the runner's own device:

- the :data:`RESCORE_TOP` strongest pieces;
- and any piece within :data:`RESCORE_MARGIN` of the 20th strongest, up to
  :data:`RESCORE_CAP` pieces.

On ``corpus.jsonl`` that rule found the exact top 20 for every neuron and both poles. The
layers were GPT-2 L5, Qwen2.5-0.5B L12 and Qwen2.5-1.5B L8 (docs/analyses/ane-feasibility.md).
Then it makes sure that every example the scan will keep was measured again. The
numbers that ``open-interpretability reproduce`` checks are then the device's numbers. The
histogram, partners and confounds keep the ANE's values, which correlate with fp32 at
r ≥ 0.9998 for every neuron.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING

import click
import torch

from openinterpretability.harness.hooks import pole_strength

if TYPE_CHECKING:
    from openinterpretability.core.schemas import Pole
    from openinterpretability.harness.hooks import NeuronHookRunner
    from openinterpretability.harness.scanning.scan import Chunk, Piece, TopExamples

RESCORE_TOP = 60
RESCORE_MARGIN = 0.06
RESCORE_CAP = 120
RESCORE_RANK = 20  # the margin is below this rank's peak
RESCORE_BATCH = 16  # pieces per forward pass when measuring again
RESCORE_ROUNDS = 5  # rounds that add examples the selection would keep unmeasured


def ane_scan(runner: NeuronHookRunner, pieces: Sequence[Piece], layer: int, batch_tokens: int):
    """Return the runner's prepared ANE backend for this scan, or ``None``.

    If it can't run the scan, it prints why on stderr, once for each reason.

    Args:
        runner: Model runner that may carry a ``scan_backend``.
        pieces: Document or window pieces to measure.
        layer: Zero-based transformer layer index to scan.
        batch_tokens: Maximum padded token count per forward pass.

    Returns:
        Prepared ANE backend when it can run the scan, else ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> ane_scan(SimpleNamespace(scan_backend=None), [], 0, 64) is None
        True
    """
    backend = getattr(runner, "scan_backend", None)
    if backend is None or not pieces:
        return None
    every = runner.tokenizer([p.text for p in pieces], return_tensors="pt", padding=True)
    mask = every.get("attention_mask", torch.ones_like(every["input_ids"]))
    reason = backend.prepare(mask.sum(1).tolist(), layer, batch_tokens)
    if reason is None:
        return backend
    if reason not in backend.noted:
        backend.noted.add(reason)
        click.echo(f"This scan runs on {runner.device.type}, not the ANE: {reason}.", err=True)
    return None


class AneError(RuntimeError):
    """The ANE failed during a scan. The scan is then done again on torch."""


def with_ane_fallback(runner: NeuronHookRunner, run: Callable):
    """Call ``run()``, retrying on torch if the ANE raises :class:`AneError`.

    The second run starts from nothing, so no partial result of the ANE is kept.

    Args:
        runner: Model runner whose ``scan_backend`` is marked broken on ANE failure.
        run: Zero-argument callable executing one complete scan pass.

    Returns:
        Return value of ``run()`` from the first pass or the torch retry.

    Examples:
        >>> from types import SimpleNamespace
        >>> with_ane_fallback(SimpleNamespace(device=torch.device("cpu")), lambda: "ok")
        'ok'
    """
    try:
        return run()
    except AneError as exc:
        backend = runner.scan_backend
        backend.broken = f"it failed during a scan ({exc.__cause__ or exc})"
        click.echo(
            f"The ANE failed, so this scan runs again on {runner.device.type}: {exc}", err=True
        )
        return run()


def scan_device(runner: NeuronHookRunner, pieces: Sequence[Piece], layer, batch_tokens) -> str:
    """Return the device name a scan of ``pieces`` runs on.

    Args:
        runner: Model runner carrying an optional ANE backend and a torch device.
        pieces: Document or window pieces to measure.
        layer: Zero-based transformer layer index to scan.
        batch_tokens: Maximum padded token count per forward pass.

    Returns:
        Backend name when ANE runs the scan, else ``runner.device.type``.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(scan_backend=None, device=torch.device("cpu"))
        >>> scan_device(runner, [], 0, 64)
        'cpu'
    """
    backend = ane_scan(runner, pieces, layer, batch_tokens)
    return backend.name if backend is not None else runner.device.type


def forward_chunks(
    runner: NeuronHookRunner, pieces: Sequence[Piece], layer: int, batch_tokens: int
) -> Iterator[Chunk]:
    """Yield ``layer``'s chunks over ``pieces`` from the ANE or torch.

    Args:
        runner: Model runner executing the forward pass.
        pieces: Document or window pieces to scan.
        layer: Zero-based transformer layer index to capture.
        batch_tokens: Maximum padded token count per forward pass.

    Returns:
        Iterator of :class:`Chunk` batches from the prepared ANE backend or torch.

    Examples:
        >>> from types import SimpleNamespace
        >>> backend = SimpleNamespace(
        ...     prepare=lambda *a: None,
        ...     chunks=lambda *a: iter(["chunk0"]),
        ...     used=False,
        ... )
        >>> tok = lambda texts, **kw: {"input_ids": torch.ones((len(texts), 2), dtype=torch.long)}
        >>> runner = SimpleNamespace(scan_backend=backend, tokenizer=tok)
        >>> list(forward_chunks(runner, [SimpleNamespace(text="hi")], 0, 16))
        ['chunk0']
    """
    from openinterpretability.harness.scanning.scan import layer_chunks

    backend = ane_scan(runner, pieces, layer, batch_tokens)
    if backend is None:
        return layer_chunks(runner, pieces, layer, batch_tokens)
    backend.used = True
    return backend.chunks(runner, pieces, layer, batch_tokens)


def rescore_scan(
    runner, pieces, layer: int, neuron_idx: int, poles, tops, ks, batch_tokens
) -> None:
    """Measure again the top candidates of each pole when the scan ran on the ANE.

    Args:
        runner: Model runner executing exact torch forward passes.
        pieces: Scanned pieces used to check whether the ANE backend ran.
        layer: Zero-based transformer layer index of the neuron.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        poles: Sequence of poles to rescore (target and opposite).
        tops: :class:`TopExamples` collectors matching ``poles``.
        ks: Numbers of top examples kept for each entry in ``poles``.
        batch_tokens: Maximum padded token count per forward pass.

    Examples:
        >>> from types import SimpleNamespace
        >>> rescore_scan(SimpleNamespace(scan_backend=None), [], 0, 0, ("positive",), (), (5,), 64)
    """
    if ane_scan(runner, pieces, layer, batch_tokens) is None:
        return
    for pole, top, k in zip(poles, tops, ks, strict=True):
        rescore(top, _measure(runner, layer, neuron_idx, pole), k)


def _measure(runner, layer: int, neuron_idx: int, pole: Pole) -> Callable:
    """Return a callable that scores a pole on texts in batches of :data:`RESCORE_BATCH`.

    On a model that streams, the passes run layer-major (``harness/layer_major.py``), so
    each layer is read from disk once for all of them.

    Args:
        runner: Model runner executing exact torch forward passes.
        layer: Zero-based transformer layer index of the neuron.
        neuron_idx: Zero-based MLP neuron index within ``layer``.
        pole: Target pole (``"positive"`` or ``"negative"``) to measure.
    """
    from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens

    def one(texts: list[str]) -> list[list[float]]:
        """Measure per-token pole strengths for one batch of texts.

        Args:
            texts: Batch of piece strings to run in one forward pass.
        """
        encoded = runner.encode(texts)
        mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"])).bool()
        with torch.no_grad():
            acts = runner.layer_activations(encoded, [layer])[layer][..., neuron_idx]
        values = pole_strength(acts.float(), pole).cpu()
        return [values[r][mask[r].cpu()].tolist() for r in range(len(texts))]

    def measure(texts: list[str]) -> list[list[float]]:
        """Measure per-token pole strengths across all ``texts`` in rescore batches.

        Args:
            texts: Piece strings to score in groups of :data:`RESCORE_BATCH`.
        """
        parts = [texts[i : i + RESCORE_BATCH] for i in range(0, len(texts), RESCORE_BATCH)]
        tokens = RESCORE_BATCH * prompt_tokens(runner, texts)
        # Skip the output head because rescoring reads only layer activations.
        done = map_layer_major(runner, one, parts, tokens=tokens, logits=False)
        return [values for part in done for values in part]

    return measure


def rescore(top: TopExamples, measure: Callable[[list[str]], list[list[float]]], k: int) -> int:
    """Replace the values of ``top``'s strongest candidates with ``measure``'s.

    Return how many candidates it measured again.

    Args:
        top: Candidate collector whose strongest entries are updated in place.
        measure: Callable mapping piece texts to exact per-token pole strengths.
        k: Number of top non-overlapping examples that selection keeps.

    Returns:
        Number of distinct candidates re-measured by ``measure``.

    Raises:
        ValueError: When ``measure`` returns a token count that differs from the cached piece.

    Examples:
        >>> from types import SimpleNamespace
        >>> piece = SimpleNamespace(text="hi", overlaps=lambda other: False)
        >>> top = SimpleNamespace(candidates=[(piece, [1, 2], [0.1, 0.5])])
        >>> rescore(top, lambda texts: [[0.2, 0.9]], k=1)
        1
        >>> top.candidates[0][2]
        [0.2, 0.9]
    """
    done: set[int] = set()
    todo = chosen(top.candidates)
    for _ in range(RESCORE_ROUNDS):
        todo -= done
        if not todo:
            break
        order = sorted(todo)
        new = measure([top.candidates[i][0].text for i in order])  # all of them at once
        for i, values in zip(order, new, strict=True):
            piece, ids, old = top.candidates[i]
            if len(values) != len(old):
                raise ValueError(f"measured {len(values)} tokens of a {len(old)}-token piece")
            top.candidates[i] = (piece, ids, values)
        done |= todo
        todo = kept(top.candidates, k)
    top.rescored = done
    return len(done)


def chosen(candidates: list) -> set[int]:
    """Return indices of candidates to rescore, by peak with and without token 0.

    Args:
        candidates: List of ``(piece, token_ids, values)`` tuples from ``TopExamples``.

    Returns:
        Set of candidate indices selected for exact re-measurement.

    Examples:
        >>> sorted(chosen([(None, [1, 2], [0.1, 2.0]), (None, [3, 4], [0.0, 0.5])]))
        [0, 1]
    """
    if not candidates:
        return set()
    picked: set[int] = set()
    for start in (0, 1):
        peaks = torch.tensor(
            [max(v[start:]) if len(v) > start else -torch.inf for *_, v in candidates]
        )
        order = peaks.argsort(descending=True)
        ranked = peaks[order]
        nth = ranked[min(RESCORE_RANK, len(ranked)) - 1]
        line = nth - RESCORE_MARGIN * nth.abs() - 1e-3 * ranked[0].abs()
        for rank, index in enumerate(order.tolist()):
            if rank < RESCORE_TOP or (ranked[rank] >= line and rank < RESCORE_CAP):
                picked.add(index)
    return picked


def kept(candidates: list, k: int) -> set[int]:
    """Return indices of candidates the top ``k`` keeps, with and without token 0.

    As ``TopExamples.top``, it skips a piece that overlaps one it kept.

    Args:
        candidates: List of ``(piece, token_ids, values)`` tuples from ``TopExamples``.
        k: Maximum number of non-overlapping candidates kept for each ranking.

    Returns:
        Set of candidate indices kept in the top ``k`` with or without token 0.

    Examples:
        >>> from types import SimpleNamespace
        >>> p0 = SimpleNamespace(overlaps=lambda other: False)
        >>> p1 = SimpleNamespace(overlaps=lambda other: False)
        >>> sorted(kept([(p0, [1, 2], [0.1, 2.0]), (p1, [3, 4], [0.0, 0.5])], k=1))
        [0]
    """
    keep: set[int] = set()
    for start in (0, 1):
        ranked = sorted(
            (i for i, (*_, v) in enumerate(candidates) if len(v) > start),
            key=lambda i: -max(candidates[i][2][start:]),
        )
        taken: list[int] = []
        for i in ranked:
            if len(taken) == k:
                break
            if not any(candidates[i][0].overlaps(candidates[j][0]) for j in taken):
                taken.append(i)
        keep.update(taken)
    return keep
