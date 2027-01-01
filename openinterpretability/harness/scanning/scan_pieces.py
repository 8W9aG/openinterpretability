"""Document windowing, batch planning, chunks, and top-example selection for :mod:`scan`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

from openinterpretability.core.schemas import ActivatingExample
from openinterpretability.harness.scanning.annotations import TokenLabels

# Padded tokens per forward pass (pieces × the longest). Part of a cached scan's key, as
# it sets padding. On Qwen2.5-0.5B over corpus.jsonl, the model reads 27% fewer tokens
# (padding included) than with 8 pieces a pass. 2048 is near the fastest budget on
# Apple's GPU.
BATCH_TOKENS = 2048


@dataclass(frozen=True)
class Piece:
    """What one forward pass reads: a whole document, or tokens [start, end) of it."""

    doc: int
    start: int
    end: int
    text: str
    fresh: int | None = None  # trailing tokens new to the scan; None: every token is

    def overlaps(self, other: Piece) -> bool:
        """Return whether two pieces share tokens of one document.

        Args:
            other: The second piece to compare against this piece.

        Returns:
            True when both pieces belong to the same document and overlap.

        Examples:
            >>> Piece(0, 0, 4, "a").overlaps(Piece(0, 2, 6, "b"))
            True
            >>> Piece(0, 0, 4, "a").overlaps(Piece(1, 0, 4, "b"))
            False
        """
        return self.doc == other.doc and self.start < other.end and other.start < self.end


def default_stride(window_tokens: int) -> int:
    """Return half a window, so every counted token has at least half a window of context.

    Args:
        window_tokens: Maximum number of tokens in one sliding window.

    Returns:
        Step size between consecutive window starts, at least 1.

    Examples:
        >>> default_stride(128)
        64
        >>> default_stride(1)
        1
    """
    return max(window_tokens // 2, 1)


def cut_pieces(
    tokenizer, texts: Sequence[str], window_tokens: int | None, stride: int | None
) -> Iterator[Piece]:
    """Yield whole documents, or sliding windows of each document.

    Args:
        tokenizer: Tokenizer with ``encode`` and ``decode`` methods.
        texts: Input document strings to scan in order.
        window_tokens: Maximum tokens per window, or ``None`` to keep whole documents.
        stride: Step size between window starts, or ``None`` for :func:`default_stride`.

    Yields:
        :class:`Piece` objects covering ``texts`` in document and token order.

    Raises:
        ValueError: When ``stride`` is not in ``1..window_tokens``.

    Examples:
        >>> [p.text for p in cut_pieces(None, ["hi", "ok"], None, None)]
        ['hi', 'ok']
    """
    if window_tokens is None:
        yield from (Piece(doc, 0, 1, text) for doc, text in enumerate(texts))
        return
    stride = stride or default_stride(window_tokens)
    if not 0 < stride <= window_tokens:
        raise ValueError(f"stride must be in 1..{window_tokens}, got {stride}")
    for doc, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False)
        start = prev_end = 0
        while start < len(ids):
            end = min(start + window_tokens, len(ids))
            fresh = None if start == 0 else end - prev_end
            yield Piece(doc, start, end, tokenizer.decode(ids[start:end]), fresh)
            if end == len(ids):
                break
            start, prev_end = start + stride, end


@dataclass
class Batch:
    """One forward pass of pieces, with which of its tokens the scan counts."""

    pieces: list[Piece]
    encoded: dict[str, torch.Tensor]
    ids: torch.Tensor  # [b, seq], on the CPU
    mask: torch.Tensor  # real (non-padding) tokens
    counted: torch.Tensor  # real tokens new to the scan
    positions: torch.Tensor

    @property
    def first(self) -> torch.Tensor:
        """Each piece's first real token.

        Examples:
            >>> p = Piece(0, 0, 2, "ab")
            >>> m = torch.tensor([[True, True, False]])
            >>> b = Batch([p], {}, torch.zeros(1, 3, dtype=torch.long), m, m, torch.zeros(1, 3))
            >>> b.first.tolist()
            [[True, False, False]]
        """
        return self.mask & (self.mask.cumsum(1) == 1)


def plan_batches(lengths: Sequence[int], batch_tokens: int) -> list[int]:
    """Return how many consecutive pieces each forward pass takes.

    That is as many as fit in ``batch_tokens`` once padded to the longest, and at least one.

    Args:
        lengths: Token length of each piece in scan order.
        batch_tokens: Maximum padded token count per forward pass.

    Returns:
        List of piece counts for each batch, summing to ``len(lengths)``.

    Examples:
        >>> plan_batches([4, 4, 10], 12)
        [2, 1]
        >>> plan_batches([], 12)
        []
    """
    sizes: list[int] = []
    size = longest = 0
    for n in lengths:
        if size and max(longest, n) * (size + 1) > batch_tokens:
            sizes.append(size)
            size = longest = 0
        size, longest = size + 1, max(longest, n)
    return [*sizes, size] if size else sizes


@dataclass
class Chunk:
    """One forward pass, flattened to its pieces' real tokens in scan order."""

    pieces: list[Piece]
    lengths: list[int]  # real tokens of each piece
    ids: torch.Tensor  # [n]
    positions: torch.Tensor  # [n]
    counted: torch.Tensor  # [n] bool: tokens new to the scan
    acts: torch.Tensor  # [n, width] the whole layer, in the model's dtype, on the CPU

    @property
    def first(self) -> torch.Tensor:
        """``[n]`` bool: each piece's first token (pieces are padded on the right).

        Examples:
            >>> p = Piece(0, 0, 2, "ab")
            >>> pos = torch.tensor([0, 1])
            >>> c = Chunk([p], [2], pos, pos, torch.tensor([True, True]), torch.zeros(2, 1))
            >>> c.first.tolist()
            [True, False]
        """
        return self.positions == 0

    def rows(self) -> Iterator[tuple[Piece, slice]]:
        """Yield each piece and its row slice in the flattened chunk.

        Yields:
            Tuples ``(piece, rows)`` indexing the piece's tokens in this chunk.

        Examples:
            >>> p0, p1 = Piece(0, 0, 2, "ab"), Piece(1, 0, 1, "c")
            >>> z = torch.zeros(3, dtype=torch.long)
            >>> c = Chunk([p0, p1], [2, 1], z, z, z.bool(), torch.zeros(3, 1))
            >>> [(p.doc, s) for p, s in c.rows()]
            [(0, slice(0, 2, None)), (1, slice(2, 3, None))]
        """
        start = 0
        for piece, n in zip(self.pieces, self.lengths, strict=True):
            yield piece, slice(start, start + n)
            start += n


class TopExamples:
    """Collects every piece's strengths and keeps the ``k`` strongest that don't overlap."""

    def __init__(self) -> None:
        self.candidates: list[tuple[Piece, list[int], list[float]]] = []
        self.kept: list[Piece] = []  # the pieces of the last call to top()
        self.rescored: set[int] | None = None  # candidate indices re-measured on torch (#13360)

    def update(self, batch: Batch, strengths: torch.Tensor) -> None:
        """Add a batch's pieces as candidates, with their real tokens' strengths.

        Args:
            batch: Forward-pass batch holding pieces, token IDs, and real-token mask.
            strengths: Per-token pole strengths ``[batch, seq]``.

        Examples:
            >>> p = Piece(0, 0, 2, "ab")
            >>> ids = torch.tensor([[1, 2]])
            >>> m = torch.tensor([[True, True]])
            >>> b = Batch([p], {}, ids, m, m, torch.tensor([[0, 1]]))
            >>> te = TopExamples()
            >>> te.update(b, torch.tensor([[0.5, 1.5]]))
            >>> len(te.candidates)
            1
        """
        for row, piece in enumerate(batch.pieces):
            mask = batch.mask[row]
            self.add(piece, batch.ids[row][mask].tolist(), strengths[row][mask].tolist())

    def update_chunk(self, chunk: Chunk, strengths: torch.Tensor) -> None:
        """Add a chunk's pieces as candidates, with their strengths.

        Args:
            chunk: Flattened forward-pass chunk of pieces and token IDs.
            strengths: Flat per-token pole strengths ``[n]`` aligned with ``chunk``.

        Examples:
            >>> p = Piece(0, 0, 2, "ab")
            >>> ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
            >>> c = Chunk([p], [2], ids, pos, torch.tensor([True, True]), torch.zeros(2, 1))
            >>> te = TopExamples()
            >>> te.update_chunk(c, torch.tensor([0.5, 1.5]))
            >>> len(te.candidates)
            1
        """
        for piece, rows in chunk.rows():
            self.add(piece, chunk.ids[rows].tolist(), strengths[rows].tolist())

    def add(self, piece: Piece, ids: list[int], values: list[float]) -> None:
        """Add one piece as a candidate, unless it has no strengths.

        Args:
            piece: Document or window piece to record.
            ids: Non-padding token IDs for ``piece``.
            values: Pole strengths aligned with ``ids``.

        Examples:
            >>> te = TopExamples()
            >>> te.add(Piece(0, 0, 1, "a"), [1], [2.0])
            >>> len(te.candidates)
            1
        """
        if values:
            self.candidates.append((piece, ids, values))

    def top(
        self, tokenizer, k: int, skip_first: bool = False, labels: TokenLabels | None = None
    ) -> list[ActivatingExample]:
        """Return the ``k`` strongest pieces by their peak.

        With ``skip_first``, the peak is after the first token. Each has its peak token's
        ``labels``.

        Args:
            tokenizer: Tokenizer whose ``decode`` renders single token IDs.
            k: Maximum number of non-overlapping examples to return.
            skip_first: Whether to skip token 0 when finding each piece's peak.
            labels: Optional token-label store attaching peak token labels to examples.

        Returns:
            Up to ``k`` non-overlapping :class:`ActivatingExample` entries, strongest first.

        Examples:
            >>> from types import SimpleNamespace
            >>> tok = SimpleNamespace(decode=lambda ids: f"t{ids[0]}")
            >>> te = TopExamples()
            >>> te.add(Piece(0, 0, 2, "ab"), [1, 2], [0.5, 2.0])
            >>> [e.max_activation for e in te.top(tok, 1)]
            [2.0]
        """
        start = int(skip_first)
        ranked = [
            (max(v[start:]), p, i, v)
            for idx, (p, i, v) in enumerate(self.candidates)
            if len(v) > start and (self.rescored is None or idx in self.rescored)
        ]
        examples: list[ActivatingExample] = []
        chosen: list[Piece] = []
        # Skip pieces that overlap an already chosen window so one peak is not counted twice.
        for peak_value, piece, row_ids, row_vals in sorted(ranked, key=lambda c: -c[0]):
            if len(examples) == k:
                break
            if any(piece.overlaps(c) for c in chosen):
                continue
            chosen.append(piece)
            peak = row_vals.index(peak_value, start)
            examples.append(
                ActivatingExample(
                    text=piece.text,
                    tokens=[tokenizer.decode([i]) for i in row_ids],
                    activations=[round(v, 5) for v in row_vals],
                    max_activation=peak_value,
                    max_token_index=peak,
                    peak_labels=labels.at(piece, row_ids, peak) if labels else None,
                )
            )
        self.kept = chosen
        return examples
