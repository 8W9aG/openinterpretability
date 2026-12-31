"""Reproduce a circuit record: run its review again, and compare (#4314).

``reproduce`` reaches :func:`check_path` for a record under ``wiki/circuits/``, as it
reaches ``reproduce_explanation.check_path`` for an explanation. The check:

1. loads the hypothesis's model at the revision that it pins, in float32, as
   ``circuits review`` does;
2. runs :func:`openinterpretability.circuit_review.review` again on the record's own
   hypothesis, probes and policy. The review makes no LLM calls, and its random member
   sets come from the same seed;
3. compares the status and each gate exactly, and each measure within the tolerance.

Each measure is a share of the task's logit difference, so its scale is 1
(:data:`MEASURE_SCALE`). On a CPU, the record on main re-measured within 2e-6 of its
stored measures. The default tolerance (1e-3 + 1%) fails an edited number, but not
float32 noise.

A record judged under another ``CIRCUIT_PROTOCOL_VERSION`` fails: its decision rule
was different.
"""

from __future__ import annotations

from pathlib import Path

from openinterpretability.core.records.circuit_records import (
    CIRCUIT_PROTOCOL_VERSION,
    CIRCUITS_WIKI,
    CircuitMeasures,
    CircuitPolicy,
    CircuitRecord,
)

CIRCUIT_DTYPE = "float32"  # circuits review measures in float32 (cli_circuits._model_runner)
MEASURE_SCALE = 1.0  # necessities and faithfulness are shares of the logit difference


def is_circuit(path: Path) -> bool:
    """True when ``path`` is a circuit record, under ``wiki/circuits/<model>/<id>/``.

    Args:
        path: File path to check.

    Returns:
        Whether the path's folders are those of a circuit record.

    Examples:
        >>> is_circuit(Path("wiki/circuits/m/C4/20261116T232532Z.json"))
        True
        >>> is_circuit(Path("wiki/fixes/m/abc/20261216T000000Z.json"))
        False
    """
    return CIRCUITS_WIKI in Path(path).parts[-4:-3]


def _values(measures: CircuitMeasures) -> dict[str, float]:
    """Every number of ``measures``, by a name that a mismatch line can give.

    Args:
        measures: The measures of one circuit verdict.

    Returns:
        Each measure by name. A null necessity's name is its rank.

    Examples:
        >>> m = CircuitMeasures(holdout_faithfulness=0.5, holdout_necessity=0.9,
        ...                     null_necessities=[0.1], negative_necessities={"t": 0.2},
        ...                     member_necessities={"L1/N2": 0.3})
        >>> _values(m)  # doctest: +NORMALIZE_WHITESPACE
        {'holdout_faithfulness': 0.5, 'holdout_necessity': 0.9, 'null_necessities[0]': 0.1,
         'negative_necessities[t]': 0.2, 'member_necessities[L1/N2]': 0.3}
    """
    out = {
        "holdout_faithfulness": measures.holdout_faithfulness,
        "holdout_necessity": measures.holdout_necessity,
    }
    out |= {f"null_necessities[{i}]": v for i, v in enumerate(measures.null_necessities)}
    out |= {f"negative_necessities[{k}]": v for k, v in measures.negative_necessities.items()}
    out |= {f"member_necessities[{k}]": v for k, v in measures.member_necessities.items()}
    return out


def mismatches(recorded: CircuitRecord, reproduced: CircuitRecord, tolerance) -> list[str]:
    """Each difference between a circuit record and its review run again.

    Args:
        recorded: The record as stored.
        reproduced: The record that the review gives again.
        tolerance: A :class:`~openinterpretability.reproduction.reproduce.Tolerance` for the
            measures.

    Returns:
        One line per difference: the status, a gate, a measure that is missing on one
        side, or a measure outside the tolerance.

    Examples:
        >>> from openinterpretability.reproduction.reproduce import Tolerance
        >>> from types import SimpleNamespace as NS
        >>> m = CircuitMeasures(holdout_faithfulness=0.5, holdout_necessity=0.9,
        ...                     null_necessities=[0.1], negative_necessities={"t": 0.2})
        >>> rec = NS(verdict=NS(status="VERIFIED", gates={"g": True}, measures=m))
        >>> mismatches(rec, rec, Tolerance())
        []
        >>> moved = m.model_copy(update={"holdout_necessity": 0.8, "null_necessities": []})
        >>> again = NS(verdict=NS(status="REJECTED", gates={"g": False}, measures=moved))
        >>> print("\\n".join(mismatches(rec, again, Tolerance())))
        status: recorded VERIFIED, reproduced REJECTED
        gate g: recorded True, reproduced False
        holdout_necessity: recorded 0.9, reproduced 0.8
        null_necessities[0]: recorded 0.1, reproduced None
    """
    then, now = recorded.verdict, reproduced.verdict
    out = []
    if then.status != now.status:
        out.append(f"status: recorded {then.status}, reproduced {now.status}")
    for gate in sorted(then.gates.keys() | now.gates.keys()):
        if then.gates.get(gate) != now.gates.get(gate):
            out.append(f"gate {gate}: recorded {then.gates.get(gate)}, "
                       f"reproduced {now.gates.get(gate)}")  # fmt: skip
    old, new = _values(then.measures), _values(now.measures)
    for name in [*old, *(k for k in new if k not in old)]:
        if not tolerance.close(old.get(name), new.get(name), MEASURE_SCALE):
            out.append(f"{name}: recorded {old.get(name)}, reproduced {new.get(name)}")
    return out


def check_path(reproducer, path: Path) -> tuple[str, list[str], list[str]]:
    """(status, mismatches, warnings) for the circuit record at ``path``.

    ``reproducer`` is ``cli_reproduce_helpers._Reproducer``: its allow-list, tolerance
    and runners.

    Args:
        reproducer: Reproducer holding the allow-list, the tolerance and the runners.
        path: Path to the circuit record's JSON file.

    Returns:
        ``REPRODUCED`` or ``FAILED``, then the mismatches and the warnings.

    Examples:
        >>> bad = getfixture("tmp_path") / "20261220T000000Z.json"
        >>> _ = bad.write_text("{}")
        >>> check_path(None, bad)
        ('FAILED', ['invalid circuit record'], [])
    """
    from pydantic import ValidationError

    from openinterpretability.circuit_review import review

    try:
        raw = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
        record = CircuitRecord.model_validate_json(raw)
    except ValidationError:
        return "FAILED", ["invalid circuit record"], []
    version = record.verdict.policy.protocol_version
    if version != CIRCUIT_PROTOCOL_VERSION:
        return (
            "FAILED",
            [
                f"judged under circuit protocol {version}, but this harness implements "
                f"{CIRCUIT_PROTOCOL_VERSION}"
            ],
            [],
        )
    if record.verdict.policy != CircuitPolicy():
        return (
            "FAILED",
            [f"its circuit policy is not protocol {CIRCUIT_PROTOCOL_VERSION}'s default policy"],
            [],
        )
    hypothesis = record.hypothesis
    reason = reproducer.model_refusal(hypothesis.model_name, hypothesis.model_revision)
    if reason:
        return "FAILED", [reason], []
    runner = reproducer.load(hypothesis.model_name, hypothesis.model_revision, CIRCUIT_DTYPE, None)
    try:
        again = review(runner, hypothesis, record.probes, record.verdict.policy)
    except ValueError as exc:  # a pair whose two prompts differ in token count
        return "FAILED", [str(exc)], []
    problems = mismatches(record, again, reproducer.tolerance)
    return ("FAILED" if problems else "REPRODUCED"), problems, []
