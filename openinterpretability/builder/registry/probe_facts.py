"""What a site build reads from a record's probe results (#4805).

The probe results (``verdict.adversarial_test_results``) took about 52 KiB of each slim
record in memory. Outside the unit pages, which load a record in full, the build reads
only three things from them:

- the record's :func:`~openinterpretability.builder.registry.significance.significance`;
- the set of hard-negative and holdout probes, to find an experiment that reuses an
  earlier probe set (:func:`reuse_key`);
- the number of measured probes and the number that passed (:func:`probe_counts`), for
  the registry's ``tests_total`` and ``tests_passed``.

:func:`probe_facts` gives all three. ``build_archive.BuildArchive`` keeps them for each slim
record as it loads, and then empties the record's probe results.
"""

from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

from openinterpretability.builder.registry.significance import Significance, significance
from openinterpretability.core.schemas import AuditRecord, VerificationVerdict

REUSED_KINDS = ("hard_negative", "positive_holdout")
"""The probe kinds whose prompts make a probe set that a later experiment can reuse."""


class ProbeFacts(NamedTuple):
    """What the build reads from one record's probe results (see the module docstring)."""

    sig: Significance
    reuse_key: str
    """:func:`reuse_key` of the record."""
    tests: tuple[int, int]
    """:func:`probe_counts` of the record's verdict."""


def reuse_key(record: AuditRecord) -> str:
    """Return a hash of ``record``'s hard-negative and holdout probes, in any order.

    Two records with the same probes, each with the same expected activity, get the same
    hash. A hash takes less memory than the probes.

    Args:
        record: The audit record whose probes to hash.

    Returns:
        A SHA-256 as a hex string, or ``""`` when the record has no such probe.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> def rec(*probes):
        ...     return Box(verdict=Box(adversarial_test_results=[
        ...         Box(kind=k, prompt=p, expected_active=a) for k, p, a in probes]))
        >>> one = ("hard_negative", "x", False)
        >>> two = ("positive_holdout", "y", True)
        >>> reuse_key(rec(one, two)) == reuse_key(rec(two, one, one))
        True
        >>> reuse_key(rec(one)) == reuse_key(rec(("hard_negative", "x", True)))
        False
        >>> reuse_key(rec(("counterfactual", "z", True)))
        ''
    """
    probes = sorted(
        {
            json.dumps([r.prompt, r.expected_active])
            for r in record.verdict.adversarial_test_results
            if r.kind in REUSED_KINDS
        }
    )
    return hashlib.sha256("\n".join(probes).encode()).hexdigest() if probes else ""


def probe_counts(verdict: VerificationVerdict | None) -> tuple[int, int]:
    """Return the number of measured probes in ``verdict``, and the number that passed.

    A one-token prompt (protocol 0.8) is recorded but not measured, so it is not a test.

    Args:
        verdict: The verdict whose probe results to count, or ``None``.

    Returns:
        ``(tests_total, tests_passed)``.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> probes = [Box(measured=True, passed=True), Box(measured=True, passed=False),
        ...           Box(measured=False, passed=True)]
        >>> probe_counts(Box(adversarial_test_results=probes)), probe_counts(None)
        ((2, 1), (0, 0))
    """
    tests = [t for t in verdict.adversarial_test_results if t.measured] if verdict else []
    return len(tests), sum(t.passed for t in tests)


def probe_facts(record: AuditRecord) -> ProbeFacts:
    """Return what the build reads from ``record``'s probe results.

    Args:
        record: A reviewed audit record, with its probe results.

    Returns:
        Its significance, reuse key and probe counts.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> probes = [Box(kind="hard_negative", prompt="x", expected_active=False,
        ...               measured=True, passed=True)]
        >>> facts = probe_facts(Box(verdict=Box(policy=None, adversarial_test_results=probes)))
        >>> facts.tests, len(facts.reuse_key), facts.sig.negatives.passed
        ((1, 1), 64, 1.0)
    """
    return ProbeFacts(significance(record), reuse_key(record), probe_counts(record.verdict))
