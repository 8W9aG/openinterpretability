"""Bound the number of decoded slim records in a site build (#4805).

The tree keeps every experiment, but each step usually reads only a few at a time.
Only the build packs records, after the disk cache, claim hash and probe counts have
read them. The record file remains the source for full evidence.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

from openinterpretability.core.schemas import AuditRecord


@dataclass(frozen=True, slots=True)
class PackedRecord:
    """A slim record whose fields come from a bounded cache of validated records."""

    data: bytes

    @classmethod
    def pack(cls, record: AuditRecord) -> PackedRecord:
        """Keep the slim record in compressed form between reads.

        Args:
            record: A validated slim record.

        Returns:
            The packed record.

        Examples:
            >>> record = AuditRecord.model_construct(verdict=None)
            >>> data = PackedRecord.pack(record).data
            >>> zlib.decompress(data) == record.model_dump_json().encode()
            True
        """
        return cls(zlib.compress(record.model_dump_json().encode(), level=1))

    def unpack(self) -> AuditRecord:
        """Read the record for the current step.

        Returns:
            The decoded slim record.

        Examples:
            >>> from pydantic import ValidationError
            >>> try:
            ...     PackedRecord(zlib.compress(b"{}")).unpack()
            ... except ValidationError as exc:
            ...     print(exc.errors()[0]["loc"])
            ('submission',)
        """
        return _unpack(self.data)

    def __getattr__(self, name: str):
        """Read a field or property of the original record.

        Args:
            name: The attribute to read.
        """
        return getattr(self.unpack(), name)


@lru_cache(maxsize=64)
def _unpack(data: bytes) -> AuditRecord:
    """Decode recent records once across repeated field lookups.

    Args:
        data: The compressed JSON of one slim record.
    """
    return AuditRecord.model_validate_json(zlib.decompress(data))
