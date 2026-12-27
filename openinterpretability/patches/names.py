"""Canonical names of hook points and parameters, with no torch (issue #5229).

:mod:`.graph` documents the names and finds them in a loaded model. This module only reads
them. So the site build can tell which layer and which units an op changes, and it loads no
model library (#15079).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from openinterpretability.patches.schema import PatchError

_NAME = re.compile(r"^(?:blocks\.(\d+)\.)?([\w.]+?)(?:\[(head|index)=(\d+)\])?$")


@dataclass(frozen=True)
class Name:
    """A parsed canonical name: its layer, its part, and an optional head or unit."""

    layer: int | None
    part: str
    select: str | None = None
    index: int | None = None


def parse(name: str) -> Name:
    """Split ``blocks.3.mlp.hook_post[index=5]`` into its layer, part and selector.

    Args:
        name: Canonical hook point or parameter name to parse.

    Returns:
        Parsed :class:`Name` with layer, part, selector kind, and selector index.

    Raises:
        PatchError: When ``name`` does not match the canonical grammar.

    Examples:
        >>> parse("blocks.3.mlp.hook_post[index=5]")
        Name(layer=3, part='mlp.hook_post', select='index', index=5)
    """
    found = _NAME.match(name)
    if found is None:
        raise PatchError(f"not a canonical name: {name!r}")
    layer, part, select, index = found.groups()
    return Name(None if layer is None else int(layer), part, select,
                None if index is None else int(index))  # fmt: skip
