"""The reviewer's distilled method reaches every reviewer call (#8812)."""

from __future__ import annotations

from openinterpretability.agents.proposer_method import METHOD_BUDGET_CHARS
from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent
from openinterpretability.agents.reviewer_method import REVIEWER_METHOD
from openinterpretability.core.fence import FENCE_RULE


def test_the_method_comes_before_the_fence_rule_in_the_system_prompt():
    prompt = ReviewerAgent.system_prompt
    assert REVIEWER_METHOD in prompt and prompt.endswith(FENCE_RULE)


def test_the_method_stays_within_its_budget():
    assert 0 < len(REVIEWER_METHOD) <= METHOD_BUDGET_CHARS


def test_the_written_prompt_file_carries_the_method(tmp_path):
    rendered = ReviewerAgent.render_prompt(ProbeSet, "UNIT-TASK", tmp_path / "review")
    assert REVIEWER_METHOD in rendered
    assert rendered.index(REVIEWER_METHOD) < rendered.index("UNIT-TASK")  # in the cached prefix


def test_the_method_keeps_the_checklist_rules():
    # One phrase from each part of the skill's checklist, so a careless edit can't drop one.
    rules = ("other senses", "Paraphrase holdouts", "first-token floor", "Long-context")
    rules += ("Jaccard", "trivial baselines", "Label by the hypothesis", "broad hypothesis")
    rules += ("two-concept", "strongest rival")
    for rule in rules:
        assert rule in REVIEWER_METHOD


def test_the_method_says_a_probe_is_scored_by_its_peak_over_the_whole_text():
    # Protocol 0.11 (#9044): a hard negative with an active region anywhere is active.
    assert "peak over all of its tokens" in REVIEWER_METHOD
    assert "anywhere in its text" in REVIEWER_METHOD
