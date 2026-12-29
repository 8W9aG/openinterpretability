"""Checks of circuit records in ``wiki/circuits/`` (issue #4284), run by ``check_registry``.

Each record must validate as a
:class:`~openinterpretability.core.records.circuit_records.CircuitRecord`.
It must sit at the path that its model, circuit id and timestamp give. Under the current
circuit rule version, its status and gates must be what :func:`decide` gives from its
stored measures. Write-once applies to it as to every archived record.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from openinterpretability.core.records.circuit_records import (
    CIRCUIT_PROTOCOL_VERSION,
    CIRCUITS_WIKI,
    CircuitPolicy,
    CircuitRecord,
    decide,
    record_path,
)


def check_circuits(wiki_dir: Path, report, scope: set[Path] | None = None) -> None:
    """Add a problem to ``report`` for each circuit record that fails a check.

    Args:
        wiki_dir: Root wiki directory that holds ``circuits/``.
        report: Check report that collects every failure.
        scope: Optional set of record paths to check. ``None`` checks every record.

    Examples:
        >>> from types import SimpleNamespace
        >>> tmp = getfixture("tmp_path")
        >>> (tmp / "circuits").mkdir()
        >>> _ = (tmp / "circuits" / "bad.json").write_text("{}")
        >>> issues = []
        >>> check_circuits(tmp, SimpleNamespace(add=lambda p, m: issues.append((p.name, m))))
        >>> issues[0][0], issues[0][1].startswith("not a valid circuit record:")
        ('bad.json', True)
    """
    root = wiki_dir / CIRCUITS_WIKI
    if not root.exists():
        return
    for path in sorted(root.rglob("*.json")):
        if scope is not None and path not in scope:
            continue
        try:
            record = CircuitRecord.model_validate_json(path.read_bytes())
        except ValidationError as error:
            report.add(path, f"not a valid circuit record: {error.errors()[0]['msg']}")
            continue
        if record_path(wiki_dir, record) != path:
            report.add(path, f"should be at {record_path(wiki_dir, record)}")
        verdict = record.verdict
        # Older rule versions keep their recorded verdicts; re-judge only the current rule.
        if verdict.policy.protocol_version == CIRCUIT_PROTOCOL_VERSION:
            if verdict.policy != CircuitPolicy():
                report.add(
                    path,
                    f"its circuit policy is not protocol {CIRCUIT_PROTOCOL_VERSION}'s "
                    f"default policy",
                )
            status, gates = decide(verdict.measures, verdict.policy)
            if (status, gates) != (verdict.status, verdict.gates):
                report.add(path, f"the measures give {status}, not {verdict.status}")
