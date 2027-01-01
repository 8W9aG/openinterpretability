"""A scan's forward pass on Apple's Neural Engine (ANE), through Core ML.

:class:`AneScan` gives the same :class:`~openinterpretability.harness.scanning.scan.Chunk` objects
as the
torch pass. It reads the same batches (``batches`` in ``harness/scan.py``), so the
tokens, padding and counted tokens are the same. The ANE needs input shapes that do not
change. So each batch goes in the smallest of :data:`SEQS` tokens that holds its longest
piece, with ``2,048 / seq`` rows. With causal attention, padding on the right does not
change the real tokens' activations. If a piece is longer than the largest shape, the
scan runs on torch.

The ANE computes in fp16, so its activations are about 1% from fp32. The scan therefore
measures its top candidates again on the torch device (``TopExamples.rescore`` in
``harness/scan.py``). Then the numbers that ``open-interpretability reproduce`` checks are exact.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from openinterpretability.harness.ane import bundles, chunks, convert
from openinterpretability.harness.ane.cache import (
    MAX_ERROR,
    META,
    MODEL,
    ConversionCache,
    ConversionRejected,
    fields,
)
from openinterpretability.harness.ane.forward import (
    ToLayer,
    calibration_ids,
    shape_inputs,
    supported,
)
from openinterpretability.harness.ane.qualified import qualified, too_deep

if TYPE_CHECKING:
    from openinterpretability.harness.hooks import NeuronHookRunner
    from openinterpretability.harness.scanning.scan import Chunk, Piece

NAME = "coreml-ane"  # recorded as the scan's backend
SEQS = (128, 256, 512, 1024, 2048)
SHAPE_TOKENS = 2048  # rows × seq of each shape, as BATCH_TOKENS
PREPARE_ENV = "OPENINTERPRETABILITY_ANE_PREPARE_MINUTES"
# The longest that a scan waits for its models to convert and compile, before it runs on
# torch. A first compile can take minutes for each shape (Qwen2.5-0.5B: about 1-3 min).
DEFAULT_PREPARE_MINUTES = 20.0
# Peak memory of a conversion, as a multiple of the fp32 weights it converts. Measured:
# 4.2 (GPT-2 L11), 3.1 (Qwen2.5-0.5B L23) and 2.5 (Qwen2.5-1.5B L14), with a margin.
CONVERSION_OVERHEAD = 4.5


def shape_for(length: int, longest: int) -> tuple[int, int] | None:
    """``(rows, seq)`` of the smallest shape that holds ``length`` tokens, or None.

    Args:
        length: Token count of the widest piece in the batch.
        longest: Largest sequence length the model and ANE can run.

    Returns:
        ``(rows, seq)`` tuple for the smallest valid shape, or None when none fits.

    Examples:
        >>> shape_for(200, 1024)
        (8, 256)
    """
    for seq in SEQS:
        if length <= seq <= longest:
            return SHAPE_TOKENS // seq, seq
    return None


class AneScan:
    """Runs a scan's forward pass on the ANE, for one model.

    Args:
        model: Loaded or streamed Hugging Face causal language model.
        model_name: Hugging Face model identifier used for qualification and cache keys.
        revision: Optional checkpoint revision pin, or None for the default revision.
        cache: :class:`ConversionCache` for compiled models, or None to use temp directories.
    """

    name = NAME

    def __init__(self, model, model_name: str, revision: str | None, cache) -> None:
        self.model = model
        self.model_name = model_name
        self.revision = revision
        self.cache: ConversionCache | None = cache
        self._loaded: dict[tuple[int, int, int], list] = {}
        self.paths: dict[tuple[int, int, int], list[Path]] = {}  # each pass's chunk models
        self._scratch: list[Path] = []
        self.used = False  # True once a scan ran on it
        self.noted: set[str] = set()  # reasons already shown, so each shows once
        self.broken: str | None = None  # why it may not run again in this process
        self._decided: dict[tuple, str | None] = {}

    @classmethod
    def for_model(cls, model, model_name: str, revision: str | None) -> AneScan | None:
        """An :class:`AneScan` for ``model``, or None if it can't or may not use the ANE.

        It needs coremltools, a supported architecture, and a model that passed
        qualification (``harness/ane/qualified.py``).

        Args:
            model: Loaded or streamed Hugging Face causal language model.
            model_name: Hugging Face model identifier to check for ANE qualification.
            revision: Optional checkpoint revision pin, or None for the default revision.

        Returns:
            An :class:`AneScan` backend instance, or None when the model cannot use the ANE.
        """
        if not convert.available() or not supported(model) or not qualified(model_name):
            return None
        bundles.bound()  # macOS keeps every compiled model: bound its cache (#7552)
        return cls(model, model_name, revision, ConversionCache.default())

    def longest(self) -> int:
        """The longest piece it can run: the largest shape, or the model's context.

        Returns:
            Maximum token length supported for this model on the ANE.

        Examples:
            >>> from types import SimpleNamespace
            >>> model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))
            >>> AneScan(model, "m", None, None).longest()
            1024
        """
        cfg = self.model.config
        context = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None)
        return min(SEQS[-1], context or SEQS[-1])

    def prepare(self, lengths: Sequence[int], layer: int, batch_tokens: int) -> str | None:
        """Make ready every model a scan of pieces of these token lengths needs.

        Return why the ANE can't run that scan, or None if it can. The answer is kept,
        so every part of one scan (its cache key, its pass, its rescoring) agrees.

        Args:
            lengths: Token length of each piece in the scan corpus.
            layer: Zero-based decoder layer to scan.
            batch_tokens: Token budget per scan batch used to plan batch widths.

        Returns:
            A reason string when the ANE cannot run the scan, or None when ready.
        """
        if self.broken:
            return self.broken
        key = (layer, batch_tokens, tuple(lengths))
        if key not in self._decided:
            self._decided[key] = self._prepare(lengths, layer, batch_tokens)
        return self._decided[key]

    def _prepare(self, lengths: Sequence[int], layer: int, batch_tokens: int) -> str | None:
        """Check qualification, shapes, and memory, then compile needed ANE models.

        Args:
            lengths: Token length of each piece in the scan corpus.
            layer: Zero-based decoder layer to scan.
            batch_tokens: Token budget per scan batch used to plan batch widths.
        """
        if deep := too_deep(self.model_name, layer):
            return deep
        shapes = needed_shapes(lengths, batch_tokens, self.longest())
        if shapes is None:
            too_long = max(lengths, default=0)
            return f"a piece has {too_long} tokens, more than the ANE's {self.longest()}"
        missing = any(not self._cached(layer, *shape) for shape in shapes)
        if missing and (short := self._memory_short(layer)):
            return short
        return self._ready_in_time(layer, sorted(shapes))

    def _ready_in_time(self, layer: int, shapes: list) -> str | None:
        """Load or convert ``shapes`` within the time limit, or explain why it failed.

        The work runs on a background thread, because a call into Core ML can't be
        stopped. If it takes longer than the limit, the ANE is not used again in this
        process, and the scan runs on torch.

        Args:
            layer: Zero-based decoder layer to load or convert.
            shapes: Sorted ``(rows, seq)`` shapes needed for the scan.
        """
        done, failed = threading.Event(), []

        def work() -> None:
            """Compile and load every requested shape on the worker thread."""
            try:
                for shape in shapes:
                    self.compiled(layer, *shape)
            except Exception as exc:  # any failure to convert: the scan runs on torch
                failed.append(exc)
            finally:
                done.set()

        threading.Thread(target=work, daemon=True, name="ane-prepare").start()
        minutes = prepare_minutes()
        if not done.wait(timeout=minutes * 60):
            self.broken = (
                f"converting and compiling for the ANE took more than {minutes:g} minutes "
                f"(${PREPARE_ENV}); a later run tries again"
            )
            return self.broken
        if failed:
            return f"its conversion failed ({type(failed[0]).__name__}: {failed[0]})"
        return None

    def _cached(self, layer: int, rows: int, seq: int) -> bool:
        """Return whether every chunk for ``(layer, rows, seq)`` is loaded or cached.

        Args:
            layer: Zero-based target decoder layer.
            rows: Fixed batch row count of the compiled shape.
            seq: Fixed sequence length of the compiled shape.
        """
        if (layer, rows, seq) in self._loaded:
            return True
        return all(self._entry(link, rows, seq) for link in chunks.chain(self.model, layer))

    def _entry(self, link: tuple[int, int, bool], rows: int, seq: int) -> Path | None:
        """The cached compiled model of one chunk, or None if the cache has none.

        Args:
            link: Chunk tuple ``(start, last, final)`` from :func:`chunks.chain`.
            rows: Fixed batch row count of the compiled shape.
            seq: Fixed sequence length of the compiled shape.
        """
        if self.cache is None:
            return None
        start, last, final = link
        key_fields = fields(self.model_name, self.revision, last, rows, seq, start, not final)
        entry = self.cache.path(key_fields)
        return entry / MODEL if (entry / META).exists() else None

    def _memory_short(self, layer: int) -> str | None:
        """Why converting the chunks of a pass to ``layer`` would not fit in memory, or None.

        Chunks are converted one at a time, so the largest chunk sets the need.

        Args:
            layer: Zero-based target decoder layer whose chunk chain is sized.
        """
        from openinterpretability.harness.runtime.memory import available_bytes

        links = chunks.chain(self.model, layer)
        largest = max(chunks.chunk_bytes(self.model, start, last) for start, last, _ in links)
        need = int(largest * CONVERSION_OVERHEAD)
        have = available_bytes("cpu")
        if have is None or need <= have:
            return None
        return f"converting it needs about {need / 2**30:.1f} GB and {have / 2**30:.1f} GB is free"

    def chunks(
        self, runner: NeuronHookRunner, pieces: Sequence[Piece], layer: int, batch_tokens: int
    ) -> Iterator[Chunk]:
        """``layer``'s activations over ``pieces``, batch by batch, from the ANE.

        Args:
            runner: Hook runner supplying the tokenizer and model metadata for batching.
            pieces: Tokenized corpus pieces to score.
            layer: Zero-based decoder layer whose MLP activations are yielded.
            batch_tokens: Token budget per scan batch.

        Yields:
            One :class:`~openinterpretability.harness.scanning.scan.Chunk` per scan batch.
        """
        from openinterpretability.harness.scanning.scan import Chunk, batches

        for batch in batches(runner, pieces, batch_tokens):
            acts = self.batch_acts(batch, layer)
            mask = batch.mask
            yield Chunk(
                pieces=batch.pieces,
                lengths=mask.sum(1).tolist(),
                ids=batch.ids[mask],
                positions=batch.positions[mask],
                counted=batch.counted[mask],
                acts=acts[mask],
            )

    def batch_acts(self, batch, layer: int) -> torch.Tensor:
        """``layer``'s activations on one scan batch, ``[pieces, width, d_mlp]`` in fp32.

        The batch goes in the smallest shape that holds it, in parts of that shape's rows.
        Each part goes through the chain of chunks (``chunks.py``).

        Args:
            batch: Padded scan batch with token ids and piece metadata.
            layer: Zero-based decoder layer whose MLP activations are computed.

        Returns:
            Float32 activation tensor with shape ``[pieces, width, d_mlp]``.

        Raises:
            ValueError: When no ANE shape holds the batch's width.
            AneError: When loading or running a compiled Core ML chunk fails.
        """
        width = batch.ids.shape[1]
        shape = shape_for(width, self.longest())
        if shape is None:
            raise ValueError(f"no ANE shape holds {width} tokens")
        rows, seq = shape
        from openinterpretability.harness.scanning.scan_backend import AneError

        try:
            models = self.compiled(layer, rows, seq)
            parts = []
            for start in range(0, len(batch.pieces), rows):
                x = torch.zeros((rows, seq), dtype=torch.long)
                part = batch.ids[start : start + rows]
                x[: len(part), :width] = part
                for model, extra in models:
                    x = convert.predict(model, x, extra)
                parts.append(x[: len(part), :width])
        except Exception as exc:  # Core ML's errors have no common type
            raise AneError(f"{type(exc).__name__}: {exc}") from exc
        return torch.cat(parts)

    def compiled(self, layer: int, rows: int, seq: int) -> list:
        """The loaded Core ML models of a pass to ``layer`` at ``(rows, seq)``, chunk by chunk.

        Each comes with its other inputs (``forward.shape_inputs``), ready for ``predict``.

        Args:
            layer: Zero-based target decoder layer.
            rows: Fixed batch row count of the compiled shape.
            seq: Fixed sequence length of the compiled shape.

        Returns:
            List of ``(compiled_model, extra_arrays)`` pairs in chunk order.
        """
        key = (layer, rows, seq)
        if key not in self._loaded:
            links = chunks.chain(self.model, layer)
            paths = [self._entry(link, rows, seq) for link in links]
            if not all(paths):
                paths = self._build(links, rows, seq)
            self.paths[key] = paths
            cfg = self.model.config
            pairs = zip(paths, links, strict=True)  # pragma: no mutate, equivalent: same len
            self._loaded[key] = [
                (convert.load(path), convert.feed(shape_inputs(cfg, seq, start)))
                for path, (start, _, _) in pairs
            ]
        return self._loaded[key]

    def _build(self, links: list, rows: int, seq: int) -> list[Path]:
        """Convert and check each chunk that the cache doesn't hold, in order.

        Each chunk's fp32 output is the next chunk's input. On the calibration tokens it
        sets the next chunk's scales, the same for every shape. On random tokens of the
        shape, it checks the next chunk. Only one chunk's weights are in memory at a time.

        Args:
            links: Ordered chunk tuples ``(start, last, final)`` from :func:`chunks.chain`.
            rows: Fixed batch row count compiled into each chunk.
            seq: Fixed sequence length compiled into each chunk.
        """
        cfg = self.model.config
        x = torch.randint(cfg.vocab_size, (rows, seq), generator=torch.Generator().manual_seed(2))
        calibration = calibration_ids(cfg)
        paths = []
        for start, last, final in links:
            source = chunks.part(self.model, self.model_name, self.revision, start, last)
            net = ToLayer(source, last, rows, seq, start, not final, sample=calibration).eval()
            with torch.no_grad():
                ref = net(x)
                with net.shaped(*calibration.shape[:2]):
                    calibrated = net(calibration)
            key_fields = fields(self.model_name, self.revision, last, rows, seq, start, not final)
            paths.append(self._get(key_fields, net, x, ref))
            x, calibration = ref, calibrated
            del source, net
        return paths

    def _get(self, key_fields: dict, net: ToLayer, x: torch.Tensor, ref: torch.Tensor) -> Path:
        """One chunk's compiled model, from the cache or built now, and checked if built.

        Args:
            key_fields: Cache key dictionary for this chunk and shape.
            net: :class:`ToLayer` chunk module to compile on a cache miss.
            x: Reference input tensor used for tracing and accuracy verification.
            ref: Expected fp32 output of ``net`` on ``x``.
        """

        def build(dest: Path) -> None:
            """Compile ``net`` into a Core ML bundle at ``dest``.

            Args:
                dest: Target ``.mlmodelc`` directory path.
            """
            convert.compile_to(net, x, dest)

        def check(path: Path) -> float:
            """Measure relative RMS error of the compiled bundle against ``ref``.

            Args:
                path: Compiled ``.mlmodelc`` bundle path to load and evaluate.
            """
            got = convert.predict(convert.load(path), x, convert.feed(net.extra))
            return float((ref - got).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())

        # Route through temporary directories when the persistent cache is disabled.
        if self.cache is None:
            return self._uncached(build, check)
        return self.cache.get(key_fields, build, check)

    def _uncached(self, build, check) -> Path:
        """Build into a temporary directory, for a run with the cache turned off.

        Args:
            build: Callback that writes the compiled ``.mlmodelc`` bundle.
            check: Callback that validates the compiled model and returns relative RMS error.
        """
        work = Path(tempfile.mkdtemp(prefix="openinterpretability-ane-"))
        self._scratch.append(work)
        path = work / "model.mlmodelc"
        build(path)
        error = check(path)
        if not error <= MAX_ERROR:
            raise ConversionRejected(f"relative error {error:.4f} is more than {MAX_ERROR}")
        return path

    def close(self) -> None:
        """Delete the temporary models of a run with the cache turned off.

        Examples:
            >>> scan = AneScan(None, "m", None, None)
            >>> scan.close()
            >>> scan._scratch
            []
        """
        for work in self._scratch:
            shutil.rmtree(work, ignore_errors=True)
        self._scratch.clear()


def needed_shapes(lengths: Sequence[int], batch_tokens: int, longest: int) -> set | None:
    """The ``(rows, seq)`` shapes that a scan's batches need, or None if one has none.

    The batches are those of ``batches`` in ``harness/scan.py``: each is as wide as its
    longest piece.

    Args:
        lengths: Token length of each piece in the scan corpus.
        batch_tokens: Token budget per scan batch.
        longest: Largest sequence length the model and ANE can run.

    Returns:
        Set of required ``(rows, seq)`` shapes, or None when a piece exceeds ``longest``.

    Examples:
        >>> sorted(needed_shapes([100, 200], 512, 1024))
        [(8, 256)]
    """
    from openinterpretability.harness.scanning.scan import plan_batches

    shapes, start = set(), 0
    for size in plan_batches(list(lengths), batch_tokens):
        shape = shape_for(max(lengths[start : start + size]), longest)
        if shape is None:
            return None
        shapes.add(shape)
        start += size
    return shapes


def prepare_minutes() -> float:
    """``$OPENINTERPRETABILITY_ANE_PREPARE_MINUTES``, else :data:`DEFAULT_PREPARE_MINUTES`.

    Returns:
        Maximum minutes to wait for ANE model conversion and compilation.
    """
    return float(os.environ.get(PREPARE_ENV) or DEFAULT_PREPARE_MINUTES)
