"""Every kind of record under ``wiki/``, and how CI can check it (issue #4792).

This is the one list that decides which records CI reproduces and which records a
contributor's PR may add and auto-merge. ``ci.yml`` (its *Record changes* job),
``auto-merge.yml``, ``checks.changed_records`` and ``experiment_loop.merge_blockers`` all
read it. ``docs/PROTOCOL.md`` §5 gives the same table in words.

It imports only the standard library. Run as a script, it prints the reproducible prefixes,
one a line. So a workflow can read it without installing the package. And ``auto-merge.yml``
can read it from the base branch, without running a pull request's code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REMEASURED = "re-measured by reproduce"  # CI runs the model again and compares
DERIVED = "re-derived from its own stored measures"  # a consistency check, not a re-run
SIGNED = "signed by a key in .github/allowed_signers"
UNCHECKED = "not checked"


@dataclass(frozen=True)
class RecordKind:
    """One kind of wiki record: where it lives, and how CI checks it."""

    name: str
    prefix: str  # its path under the repository root, with a trailing slash
    check: str  # one of the constants above
    note: str = ""
    suffixes: tuple[str, ...] = ()  # allowed file suffixes for reproducible records


RECORD_KINDS = (
    RecordKind(
        "experiment", "wiki/experiments/", REMEASURED, suffixes=(".json", ".md", ".json.sig")
    ),
    RecordKind(
        "circuit", "wiki/circuits/", REMEASURED, "its review is run again (#4314)", (".json",)
    ),
    RecordKind("answer", "wiki/answers/", DERIVED, "the stored measures give the status"),
    RecordKind(
        "explanation",
        "wiki/explanations/",
        REMEASURED,
        "records since #4793",
        suffixes=(".json", ".json.sig"),
    ),
    RecordKind("draw", "wiki/draws/", UNCHECKED),
    RecordKind("stop", "wiki/stops/", UNCHECKED),
    RecordKind("ledger entry", "wiki/ledger/", UNCHECKED),
    RecordKind("erratum", "wiki/errata.jsonl", SIGNED),
    RecordKind(
        "patch",
        "wiki/patches/",
        UNCHECKED,
        "a fix to a base model (#5229)",
        suffixes=(".json", ".json.sig"),
    ),
    RecordKind(
        "patch units",
        "wiki/patch-units/",
        DERIVED,
        "the units that a patch changes, read from its tensors when it is sealed (#15079)",
        suffixes=(".json",),
    ),
    RecordKind(
        "fix",
        "wiki/fixes/",
        REMEASURED,
        "the chosen patch is measured again (#13621)",
        suffixes=(".json", ".json.sig"),
    ),
    RecordKind(
        "capability score",
        "wiki/capability/",
        DERIVED,
        "each item's result gives the score and its interval (#15061)",
        suffixes=(".json", ".json.sig"),
    ),
)

# The kinds that ``open-interpretability sign`` signs: the ones that may hold ``.json.sig``
# files (#13618), and the errata file (docs/PROTOCOL.md §5).
SIGNABLE = (
    *(k.prefix for k in RECORD_KINDS if ".json.sig" in k.suffixes),
    *(k.prefix for k in RECORD_KINDS if k.check == SIGNED),
)

# The prefixes whose records CI re-runs. A contributor's PR auto-merges only when every file
# it adds is under one of them, so that CI has reproduced each record.
REPRODUCIBLE_KINDS = tuple(k for k in RECORD_KINDS if k.check == REMEASURED)
REPRODUCIBLE = tuple(k.prefix for k in REPRODUCIBLE_KINDS)
EXPERIMENT_SUFFIXES = next(k.suffixes for k in RECORD_KINDS if k.name == "experiment")
_RECORD_FOLDERS = frozenset(Path(prefix).name for prefix in REPRODUCIBLE)


def record_model_slug(path: str | Path) -> str | None:
    """Return the model-slug folder name for a reproducible record path, or ``None``.

    Both ``wiki/experiments/<model-slug>/...`` and ``wiki/explanations/<model-slug>/...``
    place the model slug immediately under the record-kind folder.

    Args:
        path: Repository-relative or absolute path to a record JSON file.

    Returns:
        The model-slug directory name, or ``None`` when ``path`` has none.

    Examples:
        >>> record_model_slug("wiki/explanations/Qwen--Qwen2.5-3B/abc/1.json")
        'Qwen--Qwen2.5-3B'
        >>> record_model_slug("wiki/experiments/stray.json") is None
        True
    """
    parts = Path(path).parts
    for i in range(len(parts) - 3, -1, -1):
        if parts[i] in _RECORD_FOLDERS:
            return parts[i + 1]
    return None


def reproducible(path: str) -> bool:
    """True when ``path`` is a record file that CI checks and re-runs.

    Args:
        path: Repository-relative POSIX path to test against reproducible record prefixes.

    Returns:
        True when ``path`` matches a reproducible record prefix and suffix, except ``README.md``.

    Examples:
        >>> reproducible("wiki/experiments/m/L0/N0-positive/20261019T000000Z.json")
        True
        >>> reproducible("wiki/experiments/m/README.md")
        False
    """
    if path.endswith("/README.md"):
        return False
    return any(path.startswith(k.prefix) and path.endswith(k.suffixes) for k in REPRODUCIBLE_KINDS)


def signable(path: str | Path) -> bool:
    """True when ``path`` is a record of a kind that ``open-interpretability sign`` signs.

    Args:
        path: Repository-relative or absolute path to a record JSON file.

    Returns:
        True for a ``.json`` file under one of the folders in :data:`SIGNABLE`, or for one
        of its files (the errata file).

    Examples:
        >>> signable("wiki/fixes/m/abc/1.json"), signable("/r/wiki/explanations/m/a/1.json")
        (True, True)
        >>> signable("wiki/errata.jsonl"), signable("wiki/draws/m/1.json")
        (True, False)
        >>> signable("wiki/fixes/m/abc/1.md")
        False
    """
    posix = "/" + Path(path).as_posix()
    if any(posix.endswith(f"/{name}") for name in SIGNABLE):  # a file kind; no path ends in /
        return True
    folders = [p for p in SIGNABLE if p.endswith("/")]
    return posix.endswith(".json") and any(f"/{folder}" in posix for folder in folders)


# The CI reproduce job's shards (#13618). A model with more records than one shard holds is
# split across runners. Then a large PR ends inside the job's 90-minute limit. At about
# 20 s a record, plus the model load, a shard takes about 20 minutes. The cap keeps one PR
# from taking every runner.
RECORDS_PER_SHARD = 60
MAX_SHARDS = 6


def shard_count(records: int) -> int:
    """How many CI shards reproduce ``records`` records of one model.

    Args:
        records: The number of records.

    Returns:
        ``ceil(records / RECORDS_PER_SHARD)``, at least 1 and at most :data:`MAX_SHARDS`.

    Examples:
        >>> shard_count(0), shard_count(60), shard_count(61), shard_count(251), shard_count(9999)
        (1, 1, 2, 5, 6)
    """
    return max(1, min(MAX_SHARDS, -(-records // RECORDS_PER_SHARD)))


def shard_matrix(counts: dict[str, int], models: list[str]) -> list[dict[str, str]]:
    """The reproduce job's matrix: one entry for each shard of each model in ``models``.

    Args:
        counts: The number of changed records for each model slug.
        models: The model slugs that need a reproduction, or ``["_all"]`` for every record.

    Returns:
        ``{"model": slug, "shard": "i/N"}`` entries, in the order of ``models``.

    Examples:
        >>> shard_matrix({"a": 61, "b": 3}, ["a", "b"])  # doctest: +NORMALIZE_WHITESPACE
        [{'model': 'a', 'shard': '1/2'}, {'model': 'a', 'shard': '2/2'},
         {'model': 'b', 'shard': '1/1'}]
        >>> shard_matrix({"a": 61, "b": 3}, ["_all"])
        [{'model': '_all', 'shard': '1/2'}, {'model': '_all', 'shard': '2/2'}]
    """
    matrix = []
    for model in models:
        # A default of 1 in place of 0 gives the same single shard, so that mutant is equivalent.
        n = sum(counts.values()) if model == "_all" else counts.get(model, 0)  # pragma: no mutate
        total = shard_count(n)
        matrix += [{"model": model, "shard": f"{i}/{total}"} for i in range(1, total + 1)]
    return matrix


if __name__ == "__main__":
    print("\n".join(REPRODUCIBLE))
