"""Capability scores: one model's result on one capability benchmark (#15061).

A record is write-once:
``wiki/capability/<benchmark>/<model slug>/<base or patch id>/<UTC stamp>.json``. The folder is
``base`` for the model itself, else the start of the patch's id. The newest file is the
current score. A record keeps each item's result, so that two scores on the same items give
a paired difference (:func:`change`). It holds no text of the benchmark.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.records.explanation_records import MODEL_NAME
from openinterpretability.core.records.fix_records import SHA256
from openinterpretability.core.runtime.run_environment import RunEnvironment
from openinterpretability.core.stats import paired_difference, wilson
from openinterpretability.core.strict import StrictModel, UnitFloat

CAPABILITY_WIKI = "capability"  # records live in wiki/capability/
BASE = "base"  # the folder of a model with no patch
PATCH_ID_LENGTH = 12  # the characters of a patch's id in its folder's name


class BenchmarkPin(StrictModel):
    """The data and the rule that a score used."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    repo: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    file: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256)
    rule_id: str = Field(min_length=1)
    rule: str = Field(min_length=1)

    @property
    def key(self) -> tuple[str, str, str]:
        """What two scores must share to be of the same items and rule.

        The rule's id counts, and not its words, so a clearer wording keeps the old scores.

        Examples:
            >>> BenchmarkPin.model_construct(name="b", sha256="0", rule_id="r").key
            ('b', '0', 'r')
        """
        return self.name, self.sha256, self.rule_id


class CapabilityScore(StrictModel):
    """One model's score on one benchmark, with each item's result."""

    benchmark: BenchmarkPin
    model_name: str = Field(pattern=MODEL_NAME)
    patch_id: str | None = Field(default=None, pattern=SHA256)
    items: int = Field(gt=0)
    right: int = Field(ge=0)
    score: UnitFloat
    interval: tuple[UnitFloat, UnitFloat] = Field(description="95% Wilson interval.")
    results: str = Field(pattern=r"^[01]+$", description="1 for each right item, in order.")
    environment: RunEnvironment
    written: datetime

    @model_validator(mode="after")
    def _derived(self) -> CapabilityScore:
        """Refuse a count, a score or an interval that the items' results don't give."""
        n, k = len(self.results), self.results.count("1")
        if (self.items, self.right) != (n, k):
            raise ValueError(f"the results give {k} of {n} right, not {self.right} of {self.items}")
        want, got = (k / n, *wilson(k, n)), (self.score, *self.interval)
        if not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(want, got, strict=True)):
            raise ValueError("the results don't give the score and its interval")
        return self


def from_results(
    benchmark: BenchmarkPin,
    model_name: str,
    patch_id: str | None,
    results: str,
    environment: RunEnvironment,
    written: datetime,
) -> CapabilityScore:
    """The record of one run, with the score and its interval from ``results``.

    Args:
        benchmark: The data and the rule of the run.
        model_name: The model that ran.
        patch_id: The patch that was applied, or None.
        results: One character for each item: ``1`` when it is right.
        environment: Where the run was.
        written: When the run ended, in UTC.

    Returns:
        The record.

    Examples:
        >>> pin = BenchmarkPin(name="b", repo="r", revision="0" * 40, file="f",
        ...                    sha256="0" * 64, rule_id="r1", rule="The rule.")
        >>> env = RunEnvironment.model_construct(dtype="float32")
        >>> from datetime import UTC
        >>> written = datetime(2026, 12, 1, tzinfo=UTC)
        >>> record = from_results(pin, "org/m", None, "1101", env, written)
        >>> record.right, record.score
        (3, 0.75)
    """
    n, k = len(results), results.count("1")
    return CapabilityScore(
        benchmark=benchmark, model_name=model_name, patch_id=patch_id, items=n, right=k,
        score=k / n, interval=wilson(k, n), results=results, environment=environment,
        written=written,
    )  # fmt: skip


def record_path(wiki_dir: Path, record: CapabilityScore) -> Path:
    """Where ``record`` belongs (see the module docstring).

    Args:
        wiki_dir: Root wiki directory.
        record: The record.

    Returns:
        The record's path.

    Examples:
        >>> pin = BenchmarkPin.model_construct(name="b")
        >>> record = CapabilityScore.model_construct(
        ...     benchmark=pin, model_name="org/m", patch_id=None, written=datetime(2026, 12, 1))
        >>> record_path(Path("w"), record).as_posix()
        'w/capability/b/org--m/base/20261201T000000Z.json'
    """
    what = record.patch_id[:PATCH_ID_LENGTH] if record.patch_id else BASE
    folder = wiki_dir / CAPABILITY_WIKI / record.benchmark.name / model_slug(record.model_name)
    return folder / what / f"{record.written:%Y%m%dT%H%M%SZ}.json"


def write(wiki_dir: Path, record: CapabilityScore) -> Path:
    """Write ``record`` and sign it, if this machine holds a trusted key.

    A second record with the same stamp stops with ``FileExistsError``: records are write-once.

    Args:
        wiki_dir: Root wiki directory.
        record: The record.

    Returns:
        The record's path.

    Examples:
        >>> patch = getfixture("monkeypatch")  # so that the example signs nothing
        >>> patch.setattr("openinterpretability.checking.signing.sign_written", lambda path: None)
        >>> record = CapabilityScore.model_construct(
        ...     benchmark=BenchmarkPin.model_construct(name="b"), model_name="org/m",
        ...     patch_id=None, written=datetime(2026, 12, 1))
        >>> write(getfixture("tmp_path"), record).name
        '20261201T000000Z.json'
    """
    from openinterpretability.checking.signing import sign_written

    path = record_path(wiki_dir, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:  # "x" refuses a file that exists: records are write-once
        file.write(record.model_dump_json(indent=1) + "\n")
    sign_written(path)
    return path


@dataclass(frozen=True)
class Change:
    """What a patch does to a score: the two records on the same items, and the difference."""

    before: CapabilityScore
    after: CapabilityScore
    gained: int  # items that only the patched model gets right
    lost: int  # items that only the base model gets right
    difference: float
    low: float
    high: float

    @property
    def verdict(self) -> str:
        """The change in words: a gain or a drop only when the interval leaves out zero.

        Examples:
            >>> Change(None, None, 1, 9, -0.08, -0.14, -0.02).verdict
            'drop'
            >>> Change(None, None, 4, 5, -0.01, -0.07, 0.05).verdict
            'no clear change'
        """
        if self.low > 0:
            return "gain"
        return "drop" if self.high < 0 else "no clear change"


def change(before: CapabilityScore, after: CapabilityScore) -> Change | None:
    """The paired difference of two scores, or None when their settings differ.

    Both must use the same data, rule, model revision, dtype and kind of device.

    Args:
        before: The base model's score.
        after: The patched model's score.

    Returns:
        The change, or None.

    Examples:
        >>> pin = BenchmarkPin.model_construct(name="b", sha256="0", rule_id="r")
        >>> env = RunEnvironment.model_construct(model_revision="0", dtype="float32", device="cpu")
        >>> before, after = (
        ...     CapabilityScore.model_construct(
        ...         benchmark=pin, model_name="org/m", results=results, environment=env)
        ...     for results in ("110", "011"))
        >>> found = change(before, after)
        >>> found.gained, found.lost, found.verdict
        (1, 1, 'no clear change')
    """
    if _settings(before) != _settings(after):
        return None
    pairs = list(zip(before.results, after.results, strict=True))
    gained, lost = pairs.count(("0", "1")), pairs.count(("1", "0"))
    return Change(before, after, gained, lost, *paired_difference(gained, lost, len(pairs)))


def _settings(record: CapabilityScore) -> tuple[object, ...]:
    """What two scores must share before their items can be compared.

    Args:
        record: The record to read.
    """
    env = record.environment
    return (record.benchmark.key, record.model_name, env.model_revision, env.dtype,
            env.device.partition(":")[0])  # fmt: skip


class Scores:
    """Every capability score of a wiki, oldest first."""

    def __init__(self, records: Iterable[CapabilityScore]):
        """Keep ``records``, oldest first.

        Args:
            records: The records, in any order.
        """
        self.records = sorted(records, key=lambda record: record.written)

    def _of(self, pin: BenchmarkPin, model: str, patch_id: str | None) -> list[CapabilityScore]:
        """A subject's scores on the pinned data and rule, newest first.

        Args:
            pin: The benchmark's data and rule.
            model: The model's name.
            patch_id: The patch, or None for the model itself.
        """
        want = (pin.key, model, patch_id)
        return [r for r in reversed(self.records)
                if (r.benchmark.key, r.model_name, r.patch_id) == want]  # fmt: skip

    def newest(
        self, pin: BenchmarkPin, model: str, patch_id: str | None = None
    ) -> CapabilityScore | None:
        """A subject's newest score, or None when it was not measured.

        Args:
            pin: The benchmark's data and rule. A score on other data does not count.
            model: The model's name.
            patch_id: The patch, or None for the model itself.

        Returns:
            The score, or None.

        Examples:
            >>> pin = BenchmarkPin.model_construct(name="b", sha256="0", rule_id="r")
            >>> Scores([]).newest(pin, "org/m") is None
            True
        """
        return next(iter(self._of(pin, model, patch_id)), None)

    def change(self, pin: BenchmarkPin, model: str, patch_id: str) -> Change | None:
        """What a patch does to the model's score, or None when a score is missing.

        The base model's score is the newest one with the same settings as the patched one.

        Args:
            pin: The benchmark's data and rule.
            model: The model's name.
            patch_id: The patch.

        Returns:
            The change, or None.

        Examples:
            >>> pin = BenchmarkPin.model_construct(name="b", sha256="0", rule_id="r")
            >>> Scores([]).change(pin, "org/m", "a" * 64) is None
            True
        """
        after = self.newest(pin, model, patch_id)
        if after is None:
            return None
        changes = (change(before, after) for before in self._of(pin, model, None))
        return next((c for c in changes if c is not None), None)


def load_scores(wiki_dir: Path) -> Scores:
    """Read every capability score, and leave out an invalid one with a warning.

    ``open-interpretability check`` rejects an invalid record.

    Args:
        wiki_dir: Root wiki directory that holds ``capability/``.

    Returns:
        The scores. There are none without the folder.

    Examples:
        >>> load_scores(Path("no-such-wiki")).records
        []
    """
    records = []
    for path in (wiki_dir / CAPABILITY_WIKI).rglob("*.json"):
        try:
            records.append(CapabilityScore.model_validate_json(path.read_bytes()))
        except ValidationError:
            print(f"warning: skipping an invalid capability score: {path}", file=sys.stderr)
    return Scores(records)
