"""The review policy that a reproducible record must hold (issue #4750).

``reproduce`` re-reviews a record under the policy stored in its verdict. So a record that
stored easier thresholds than its protocol's would pass its own re-review. A record of the
current protocol must hold the protocol's default policy.
"""

from __future__ import annotations

from openinterpretability.core.schemas import PROTOCOL_VERSION, ReviewPolicy

# The only review policy that a reproducible record may hold. None turns the check off:
# the tests' toy records are reviewed under smaller policies (tests/conftest.py).
REVIEW_POLICY: ReviewPolicy | None = ReviewPolicy()


def policy_problem(policy: ReviewPolicy | None) -> str | None:
    """Why ``policy`` can't be reproduced, or ``None`` if it is the protocol's own.

    Args:
        policy: Review policy from the record's verdict, or ``None``.

    Returns:
        A reason string when ``policy`` differs from :data:`REVIEW_POLICY`, or ``None``.

    Examples:
        >>> policy_problem(ReviewPolicy()) is None
        True
    """
    if REVIEW_POLICY is not None and policy != REVIEW_POLICY:
        return f"its review policy is not protocol {PROTOCOL_VERSION}'s default policy"
    return None


def preset_dictionary(record) -> bool:
    """Check that a feature record's dictionary is on the allow-list.

    A feature record pins the weights of its dictionary's preset. So the allow-list also
    limits which dictionaries are downloaded. Other records have none to check.

    Args:
        record: Audit record to check for a preset dictionary.

    Returns:
        True when the record needs no dictionary preset or matches the allow-list, else False.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(
        ...     identifier=SimpleNamespace(kind="mlp_neuron_pole"), dictionary_profile=None
        ... )
        >>> preset_dictionary(SimpleNamespace(submission=sub))
        True
    """
    from openinterpretability.harness.dictionaries import DICTIONARIES

    ident, profile = record.submission.identifier, record.submission.dictionary_profile
    if ident.kind != "dictionary_feature" or profile is None:
        return True
    spec = DICTIONARIES.get(ident.dictionary)
    return spec is not None and (spec.repo, spec.revision) == (profile.repo, profile.revision)


def missing_local_weights_note(record) -> str | None:
    """Return why a local-only dictionary's weights cannot be read here, or ``None``.

    Args:
        record: The experiment record to check.

    Returns:
        A message naming the missing local file, or ``None`` when weights are available.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(submission=SimpleNamespace(dictionary_profile=None))
        >>> missing_local_weights_note(rec) is None
        True
    """
    from openinterpretability.harness.dictionaries import missing_local_weights

    missing = missing_local_weights(record.submission.dictionary_profile)
    return f"local dictionary weights {missing} are not present here" if missing else None
