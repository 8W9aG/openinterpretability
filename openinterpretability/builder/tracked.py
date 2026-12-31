"""Hash a value by its content, and record what a render looks up in its inputs (#13791).

:func:`digest` hashes dataclasses, pydantic models, mappings, sequences and sets by
content. :class:`Tracked` wraps a dict, a set or an object, and records each lookup with
a digest of what it found. :func:`changed` makes the same lookups again. The unit-page
cache (``builder/page_cache.py``) uses them to find out if a unit's pages can stay.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_json

from openinterpretability.builder.archive.packed_record import PackedRecord

IGNORED_FIELDS = frozenset({"loaded"})  # Experiment.loaded is a Python object id, not content
# The lookup key of a view that the render iterated. A key with no text also uses it.
WHOLE = "*"
EMPTY = "?"  # the lookup key of a truth test, such as ``rows or {}``
_MISSING = "<missing>"


def _plain(obj: Any, active: set[int]) -> Any:  # noqa: PLR0911 (one return for each kind)
    """Return ``obj`` as JSON data with a fixed order, for :func:`digest`.

    Args:
        obj: The value to convert.
        active: The ids of the containers that enclose ``obj``. A cycle back to one of
            them becomes the text ``<cycle>``.

    Examples:
        >>> _plain(date(2026, 12, 18), set())
        '2026-12-18'
    """
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, Enum):
        return _plain(obj.value, active)
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, Path):
        return {"path": str(obj), "sha256": _file_sha(obj)}  # a record file: its content
    if id(obj) in active:
        return "<cycle>"
    active.add(id(obj))
    try:
        return _container(obj, active)
    finally:
        active.discard(id(obj))


def _container(obj: Any, active: set[int]) -> Any:
    """Return a model, a dataclass, a mapping, a sequence or a set as JSON data.

    Args:
        obj: The value to convert.
        active: The ids of the containers that enclose ``obj`` (:func:`_plain`).

    Raises:
        TypeError: ``obj`` is of a kind with no stable content, such as a function.
    """
    if isinstance(obj, PackedRecord):
        obj = obj.unpack()
    if isinstance(obj, BaseModel):
        return [type(obj).__name__, _model_sha(obj)]
    if is_dataclass(obj) and not isinstance(obj, type):
        content = {
            f.name: getattr(obj, f.name) for f in fields(obj) if f.name not in IGNORED_FIELDS
        }
        return [type(obj).__name__, _plain(content, active)]
    if isinstance(obj, Mapping):
        pairs = [(_text(_plain(k, active)), _plain(v, active)) for k, v in obj.items()]
        return {"map": dict(pairs)}  # each key is text, which _text sorts
    if isinstance(obj, list | tuple):
        return [_plain(v, active) for v in obj]
    if isinstance(obj, set | frozenset):
        return {"set": sorted(_text(_plain(v, active)) for v in obj)}
    raise TypeError(f"no stable content for a {type(obj).__name__}")


def _model_sha(model: BaseModel) -> str:
    """Return the SHA-256 of a pydantic model's content as JSON, which pydantic writes.

    A unit's records are pydantic models. Pydantic dumps them and writes the JSON in
    compiled code, about 12 times as fast as :func:`_plain` walks ``model_dump()``. It
    also keeps no tree of the record in memory (#13791). The JSON keeps the order of the
    fields and of each dict, so one record that loads from one file gives one hash. A
    changed value always changes the hash. ``NaN`` and infinities are written as such.
    The model's own JSON writes them as ``null``, which is why this dumps the model first.

    Args:
        model: The model to hash.

    Examples:
        >>> from pydantic import BaseModel
        >>> class M(BaseModel):
        ...     x: float | None
        >>> _model_sha(M(x=float("nan"))) == _model_sha(M(x=None))
        False
        >>> _model_sha(M(x=1.0)) == _model_sha(M(x=1.0))
        True
    """
    return hashlib.sha256(to_json(model.model_dump())).hexdigest()


def _text(data: Any) -> str:
    """Return JSON data as one line of JSON with sorted keys.

    Args:
        data: The JSON data.
    """
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _file_sha(path: Path) -> str | None:
    """Return the SHA-256 of a file's bytes, or None when ``path`` is not a file.

    The hash is kept for each path, change time and size, so a changed file hashes again.

    Args:
        path: The file.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return _bytes_sha((path, stat.st_mtime_ns, stat.st_size))


@functools.lru_cache(maxsize=65536)
def _bytes_sha(stamp: tuple[Path, int, int]) -> str | None:
    """Return the SHA-256 of a file's bytes, or None when it cannot be read.

    Args:
        stamp: The file, its change time and its size. The cache keys on all three, so a
            changed file hashes again.
    """
    try:
        return hashlib.sha256(stamp[0].read_bytes()).hexdigest()
    except OSError:
        return None


def digest(obj: Any) -> str:
    """Return a SHA-256 of the content of ``obj``. Equal content gives an equal hash.

    The hash follows dataclasses, pydantic models, mappings, sequences and sets. The order
    of a mapping or a set does not change it. A path stands for the bytes of its file. A
    pydantic model stands for its JSON (:func:`_model_sha`). So the order of its dicts and
    sets is part of its hash, and a path in it is only its text.

    Args:
        obj: The value to hash.

    A value with no stable content, such as a function, gives a :class:`TypeError`.

    Returns:
        The hex digest.

    Examples:
        >>> digest({"b": 1, "a": {2, 1}}) == digest({"a": {1, 2}, "b": 1})
        True
        >>> digest([1, 2]) == digest([2, 1])
        False
    """
    return hashlib.sha256(_text(_plain(obj, set())).encode()).hexdigest()


def _key_text(key: Any) -> str | None:
    """Return a lookup key as text, or None for a key that :func:`_key_from_text` can't read.

    Args:
        key: A string, an int, or a tuple of them.

    Examples:
        >>> _key_text(("gpt2/L0/N1", "e1")), _key_text(3), _key_text(1.5)
        ('{"tuple":["gpt2/L0/N1","e1"]}', '3', None)
    """
    if isinstance(key, str | int) and not isinstance(key, bool):
        return _text(key)
    if isinstance(key, tuple) and all(_key_text(k) is not None for k in key):
        return _text({"tuple": list(key)})
    return None


def _key_from_text(text: str) -> Any:
    """Return the key that :func:`_key_text` wrote as ``text``.

    Args:
        text: The key as text.

    Examples:
        >>> _key_from_text(_key_text(("a", 1))), _key_from_text(_key_text("a"))
        (('a', 1), 'a')
    """

    def back(data):
        """Turn each ``{"tuple": [...]}`` in ``data`` back into a tuple.

        Args:
            data: A decoded key.
        """
        if isinstance(data, dict):
            return tuple(back(k) for k in data["tuple"])
        return data

    return back(json.loads(text))


class Tracked:
    """A read-only view of a dict, a set or an object that records each lookup.

    Each lookup records its key and a :func:`digest` of what it found, in ``seen``. An
    iteration records the digest of all of the input under the key ``*``. :func:`changed`
    makes the same lookups in the next build.

    Examples:
        >>> seen = {}
        >>> rows = Tracked({"a": 1, "b": 2}, seen)
        >>> rows.get("a"), "c" in rows, rows.get("c", 0)
        (1, False, 0)
        >>> sorted(seen)
        ['"a"', '"c"']
        >>> changed({"a": 1, "b": 3}, seen), changed({"a": 9}, seen)
        (False, True)
    """

    def __init__(self, data: Any, seen: dict[str, str]) -> None:
        """Wrap ``data``, and record each lookup in ``seen``.

        Args:
            data: The dict, set or object to read.
            seen: Each lookup's key as text, to the digest of what it found.
        """
        self._data = data
        self._seen = seen

    def _found(self, key: Any) -> Any:
        """Return what ``data`` holds at ``key`` (``_MISSING`` if nothing), and record it.

        Args:
            key: The key to look up.
        """
        value = _lookup(self._data, key)
        text = _key_text(key)
        if text is None:
            self._seen[WHOLE] = digest(self._data)
        else:
            self._seen[text] = digest(value)
        return value

    def _whole(self) -> Any:
        """Return the wrapped data, and record a digest of all of it."""
        self._seen[WHOLE] = digest(self._data)
        return self._data

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the value at ``key``, else ``default``, like :meth:`dict.get`.

        Args:
            key: The key to look up.
            default: What to return when ``key`` is not there.

        Returns:
            The value, or ``default``.

        Examples:
            >>> seen = {}
            >>> Tracked({"a": 1}, seen).get("a"), Tracked({"a": 1}, seen).get("b", 0)
            (1, 0)
            >>> changed({"a": 1}, seen), changed({"a": 1, "b": 2}, seen)
            (False, True)
        """
        value = self._found(key)
        return default if value is _MISSING else value

    def __getitem__(self, key: Any) -> Any:
        """Return the value at ``key``, or raise :class:`KeyError`.

        Args:
            key: The key to look up.
        """
        value = self._found(key)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __contains__(self, key: Any) -> bool:
        """Return True when ``key`` is in the data.

        Args:
            key: The key to look up.
        """
        return self._found(key) is not _MISSING

    def __bool__(self) -> bool:
        """Return True when the data is not empty (``rows or {}``), and record that."""
        self._seen[EMPTY] = digest(bool(self._data))
        return bool(self._data)

    def __iter__(self):
        """Iterate over all of the data."""
        return iter(self._whole())

    def __len__(self) -> int:
        """Return the size of all of the data."""
        return len(self._whole())

    def keys(self):
        """Return the keys of all of the data, and record a lookup of all of it.

        Returns:
            A view of the keys of the wrapped mapping.

        Examples:
            >>> seen = {}
            >>> list(Tracked({"a": 1}, seen).keys()), changed({"a": 1, "b": 2}, seen)
            (['a'], True)
        """
        return self._whole().keys()

    def values(self):
        """Return the values of all of the data, and record a lookup of all of it.

        Returns:
            A view of the values of the wrapped mapping.

        Examples:
            >>> seen = {}
            >>> list(Tracked({"a": 1}, seen).values()), changed({"a": 1, "b": 2}, seen)
            ([1], True)
        """
        return self._whole().values()

    def items(self):
        """Return the pairs of all of the data, and record a lookup of all of it.

        Returns:
            A view of the pairs of the wrapped mapping.

        Examples:
            >>> seen = {}
            >>> list(Tracked({"a": 1}, seen).items()), changed({"a": 1, "b": 2}, seen)
            ([('a', 1)], True)
        """
        return self._whole().items()

    def __getattr__(self, name: str) -> Any:
        """Return an attribute of a wrapped object, such as ``model.name``.

        Args:
            name: The attribute.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        value = getattr(self._data, name)
        if callable(value):  # its result can depend on any part of the object
            self._whole()
        else:
            self._seen[f".{name}"] = digest(value)
        return value


def _lookup(data: Any, key: Any) -> Any:
    """Return what ``data`` holds at ``key``: a dict's value, or True for a set's member.

    Args:
        data: A mapping or a set.
        key: The key to look up.

    Returns ``_MISSING`` when ``key`` is not there.
    """
    if isinstance(data, Mapping):
        return data.get(key, _MISSING)
    if isinstance(data, set | frozenset):
        return True if key in data else _MISSING
    raise TypeError(f"no lookup by key in a {type(data).__name__}")


def changed(data: Any, seen: Mapping[str, str]) -> bool:
    """Return True when a lookup that :class:`Tracked` recorded gives another result now.

    Args:
        data: The input as this build has it.
        seen: The lookups that the earlier render recorded.

    Returns:
        True when any lookup differs.

    Examples:
        >>> seen = {}
        >>> "x" in Tracked({"x"}, seen)
        True
        >>> changed({"x", "y"}, seen), changed({"y"}, seen)
        (False, True)
    """
    for text, was in seen.items():
        if text == WHOLE:
            now = digest(data)
        elif text == EMPTY:
            now = digest(bool(data))
        elif text.startswith("."):
            now = digest(getattr(data, text[1:], _MISSING))
        else:
            now = digest(_lookup(data, _key_from_text(text)))
        if now != was:
            return True
    return False
