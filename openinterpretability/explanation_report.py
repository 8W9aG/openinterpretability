"""The report of one explanation record's reproduction: what was compared, and what differs.

:mod:`openinterpretability.reproduce_explanation` fills it in and exports it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.core.records.explanation_records import ExplanationRecord
from openinterpretability.reproduce import Tolerance


@dataclass
class ExplanationReport:
    """The result of reproducing one explanation record."""

    path: Path | None
    record: ExplanationRecord
    tolerance: Tolerance
    mismatches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    compared: int = 0

    @property
    def ok(self) -> bool:
        """True when nothing differed beyond tolerance, and every conclusion agreed.

        Examples:
            >>> report = ExplanationReport(None, None, Tolerance())
            >>> report.ok
            True
        """
        return not self.mismatches

    def number(self, what: str, recorded, reproduced, scale: float, *, warn=False) -> None:
        """Compare one number.

        A difference is a mismatch, or with ``warn`` a warning.

        Args:
            what: Label for the value under comparison.
            recorded: Value stored in the record.
            reproduced: Newly measured value.
            scale: Reference scale for the tolerance check.
            warn: If true, record a difference as a warning instead of a mismatch.

        Examples:
            >>> report = ExplanationReport(None, None, Tolerance())
            >>> report.number("logit", 9.0, 9.0, scale=9.0)
            >>> report.number("share", 0.5, 0.9, scale=1.0)
            >>> report.compared, report.mismatches
            (2, ['share: recorded 0.5, reproduced 0.9'])
        """
        self.compared += 1
        if not self.tolerance.close(recorded, reproduced, scale):
            message = f"{what}: recorded {recorded}, reproduced {reproduced}"
            (self.warnings if warn else self.mismatches).append(message)

    def same(self, what: str, recorded, reproduced, *, warn=False) -> None:
        """Compare one conclusion, which must agree exactly.

        Args:
            what: Label for the conclusion under comparison.
            recorded: Conclusion stored in the record.
            reproduced: Newly computed conclusion.
            warn: If true, record a difference as a warning instead of a mismatch.

        Examples:
            >>> report = ExplanationReport(None, None, Tolerance())
            >>> report.same("answer", " cat", " dog", warn=True)
            >>> report.ok, report.warnings
            (True, ["answer: recorded ' cat', reproduced ' dog'"])
        """
        self.compared += 1
        if recorded != reproduced:
            message = f"{what}: recorded {recorded!r}, reproduced {reproduced!r}"
            (self.warnings if warn else self.mismatches).append(message)
