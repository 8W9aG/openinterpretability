"""One cached layer scan of :mod:`openinterpretability.harness.scanning.layer_cache`, read back."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from openinterpretability.harness.scanning.scan import Chunk, Piece

# numpy has no bfloat16: store its bits as int16 and view them back.
_BITS = {torch.bfloat16: torch.int16}


@dataclass(frozen=True)
class Entry:
    """One cached layer scan."""

    path: Path
    meta: dict

    @property
    def size(self) -> int:
        """The entry's size on disk, in bytes.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "acts.bin").write_bytes(np.arange(4, dtype="float32").tobytes())
            >>> meta = {"rows": 2, "width": 2, "storage": "float32", "dtype": "float32"}
            >>> Entry(tmp, meta).size
            16
        """
        return sum(f.stat().st_size for f in self.path.iterdir())

    @property
    def last_used(self) -> float:
        """When the entry was last read or written, as a timestamp.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "meta.json").write_text("{}")
            >>> Entry(tmp, {}).last_used > 0
            True
        """
        return (self.path / "meta.json").stat().st_mtime

    def pieces(self) -> list[Piece]:
        """The pieces that the entry scanned, in scan order.

        Returns:
            The pieces.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "pieces.json").write_text("[]")
            >>> Entry(tmp, {}).pieces()
            []
        """
        return [Piece(**p) for p in json.loads((self.path / "pieces.json").read_text())]

    def rows(self, name: str) -> np.ndarray:
        """A per-row array: ``ids``, ``positions``, ``piece`` or ``counted``.

        Args:
            name: Stem name of the saved NumPy array file to memory-map.

        Returns:
            The array, memory-mapped.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> np.save(tmp / "ids.npy", np.array([5, 6]))
            >>> Entry(tmp, {}).rows("ids").tolist()
            [5, 6]
        """
        return np.load(self.path / f"{name}.npy", mmap_mode="r")

    def acts(self) -> np.memmap:
        """The whole layer's activations, ``[rows, width]``, memory-mapped.

        Returns:
            The array.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "acts.bin").write_bytes(np.arange(4, dtype="float32").tobytes())
            >>> meta = {"rows": 2, "width": 2, "storage": "float32", "dtype": "float32"}
            >>> Entry(tmp, meta).acts().tolist()
            [[0.0, 1.0], [2.0, 3.0]]
        """
        shape = (self.meta["rows"], self.meta["width"])
        return np.memmap(self.path / "acts.bin", dtype=self.meta["storage"], mode="r", shape=shape)

    def column(self, neuron_idx: int) -> torch.Tensor:
        """One neuron's activation on every row, as float32 (as the scan reads it).

        Args:
            neuron_idx: Coordinate of the MLP neuron column to read.

        Returns:
            A ``[rows]`` tensor.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "acts.bin").write_bytes(np.arange(4, dtype="float32").tobytes())
            >>> meta = {"rows": 2, "width": 2, "storage": "float32", "dtype": "float32"}
            >>> Entry(tmp, meta).column(1).tolist()
            [1.0, 3.0]
        """
        return self._tensor(np.ascontiguousarray(self.acts()[:, neuron_idx])).float()

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        """Convert a stored NumPy slice back into its recorded PyTorch dtype.

        Args:
            array: NumPy slice read from ``acts.bin``.
        """
        tensor = torch.from_numpy(np.array(array))
        dtype = getattr(torch, self.meta["dtype"])
        return tensor.view(dtype) if dtype in _BITS else tensor

    def chunks(self) -> Iterator[Chunk]:
        """The scan's batches again, as the model produced them.

        Yields:
            One chunk for each forward pass of the scan.
        """
        pieces = self.pieces()
        acts = self.acts()
        ids, positions = self.rows("ids"), self.rows("positions")
        counted, piece = self.rows("counted"), self.rows("piece")
        lengths = np.bincount(piece, minlength=len(pieces)).tolist()
        start = row = 0
        for size in self.meta["batches"]:
            batch_lengths = lengths[start : start + size]
            end = row + sum(batch_lengths)
            yield Chunk(
                pieces=pieces[start : start + size],
                lengths=batch_lengths,
                ids=torch.from_numpy(np.array(ids[row:end])).long(),
                positions=torch.from_numpy(np.array(positions[row:end])).long(),
                counted=torch.from_numpy(np.array(counted[row:end])),
                acts=self._tensor(acts[row:end]),
            )
            start, row = start + size, end
