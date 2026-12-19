"""The probes that a reviewer writes, as the JSON that it answers with.

:mod:`openinterpretability.agents.reviewer` asks for them and exports every name here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from openinterpretability.core.schemas import MAX_PROBES


class AdversarialProbe(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    text: str
    # The rationale comes before the label, so that the reviewer reasons before it commits
    # to a label (#7005).
    rationale: str = Field(
        description="Write this before expected_active. Name the part of the hypothesis that "
        "this probe tests. Then say if the probe's text matches the hypothesis's trigger "
        "literally. If it matches, the hypothesis predicts active, even when the probe was "
        "written as a near miss."
    )
    expected_active: bool = Field(
        description="What the *hypothesis* predicts. Hard negatives are near-misses predicted "
        "inactive; positive holdouts are novel cases predicted active."
    )
    rival_expected_active: list[bool] = Field(
        default_factory=list,
        description="What each rival reading predicts for this probe, in the order the prompt "
        "lists them. Empty if the prompt lists none.",
    )


class ProbeSet(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    probes: list[AdversarialProbe] = Field(min_length=10, max_length=MAX_PROBES)
