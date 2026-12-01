"""The proposer's distilled method reaches every proposer call (#8208)."""

from __future__ import annotations

from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent
from openinterpretability.agents.proposer_method import METHOD_BUDGET_CHARS, PROPOSER_METHOD
from openinterpretability.core.fence import FENCE_RULE


def test_the_method_comes_before_the_fence_rule_in_the_system_prompt():
    prompt = ProposerAgent.system_prompt
    assert PROPOSER_METHOD in prompt and prompt.endswith(FENCE_RULE)


def test_the_method_stays_within_its_budget():
    assert 0 < len(PROPOSER_METHOD) <= METHOD_BUDGET_CHARS


def test_the_written_prompt_file_carries_the_method(tmp_path):
    rendered = ProposerAgent.render_prompt(HypothesisDraft, "UNIT-EVIDENCE", tmp_path / "ev")
    assert PROPOSER_METHOD in rendered
    assert rendered.index(PROPOSER_METHOD) < rendered.index("UNIT-EVIDENCE")  # in the cached prefix


def test_the_method_keeps_the_rules_of_each_skill():
    # One rule from each distilled skill, so a careless edit can't drop a skill whole.
    for rule in ("Jacobian kurtosis", "suppression unit", "Describe the shared pattern"):
        assert rule in PROPOSER_METHOD
