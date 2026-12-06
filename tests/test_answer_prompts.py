"""The proposer's prompt for an answer experiment (openinterpretability/answer_prompts.py)."""

import json

from openinterpretability.answer_prompts import _explanation, proposer_prompt
from tests.test_reproduce_explanation import recorded  # noqa: F401  (fixture)


def test_the_proposer_prompt_leaves_out_a_minimal_set_and_paths_it_does_not_have(
    recorded,  # noqa: F811
):
    _, record, _ = recorded
    full = proposer_prompt("c.json", "toy", "a b c", 3, " d", record, [], 1)
    assert "- Minimal set (" in full and "\n\nStrongest paths between top units" in full
    bare = record.model_copy(update={"coverage_detail": None, "figures": None})
    text = proposer_prompt("c.json", "toy", "a b c", 3, " d", bare, [], 1)
    assert "- Minimal set (" not in text and "Strongest paths between top units" not in text
    assert "Top units (share of |attribution|" in text
    lines = _explanation(record)
    idx = lines.index("Strongest paths between top units (source → target, weight):")
    assert lines[idx - 1] == ""


def test_the_proposer_prompt_renders_the_instructions_and_indented_claim_template():
    text = proposer_prompt("c.json", "toy", "a b c", 3, " d", None, [], 1, "m-1")
    assert "move information (`L2/H6`) and neuron poles that write the answer (`L3/N7+`," in text
    assert (
        "\n- Each of your 4–8 counterfactuals says if the answer stays the top token (`kept`)\n"
        "  or not (`changed`). All of them must come out as you say. A reviewer then writes\n"
    ) in text
    assert "\n\n## Evidence\n" in text
    assert (
        "\nDon't repeat a claim that failed. Change the route or the claim where its gates\n"
        "failed.\n\n## Output\n"
    ) in text
    expected_template = {
        "model_name": "toy",
        "prompt": "a b c",
        "position": 3,
        "answer": " d",
        "sources": ["<a prompt token the route reads>"],
        "route": ["L2/H6", "L3/N1920+"],
        "roles": {"L2/H6": "<what it does here>"},
        "explanation": "<the route in a few sentences>",
        "corrupted": "<the prompt with the sources changed, same token count>",
        "counterfactuals": [{"prompt": "<a changed prompt>", "expect": "kept", "why": "<why>"}],
        "attempt": 1,
        "supersedes": None,
        "submitting_agent_model": "m-1",
    }
    expected_block = (
        "Write the claim as JSON to `c.json`, in this form:\n\n```json\n"
        + json.dumps(expected_template, indent=1)
        + "\n```"
    )
    assert expected_block in text
