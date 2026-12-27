"""Agents that write a circuit's task and the reviewer's probes, as API calls (issue #4488).

:class:`TaskWriter` is the proposer of a circuit experiment. :class:`ProbeWriter` is its
reviewer. :mod:`openinterpretability.circuit_draws.write` checks what they write on the model.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from openinterpretability.agents.base import LLMAgent
from openinterpretability.core.fence import FENCE_RULE, fence
from openinterpretability.core.records.circuit_records import (
    CircuitHypothesis,
    CircuitTask,
    PromptPair,
)

_PAIRS = """A pair is a clean prompt and a corrupted prompt. They differ only in the words \
that decide the answer. `good` is the model's next token after the clean prompt, and `bad` is \
its next token after the corrupted one. Write each as text, with its leading space if it has \
one. They must differ. Both prompts must have the same number of tokens for the model's \
tokenizer. Swap a word for one of the same length, or add a neutral filler word, to get this."""


class TaskDraft(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    name: str = Field(min_length=1, description="A short hyphenated name of the behaviour.")
    description: str = Field(min_length=1, description="The behaviour, and what the pairs vary.")
    explanation: str = Field(
        min_length=1, description="What the circuit's members compute together on this task."
    )
    corrupted: str = Field(min_length=1, description="The corrupted twin of the given prompt.")
    bad: str = Field(min_length=1, description="The model's next token after that twin.")
    pairs: list[PromptPair] = Field(description="More pairs of the same task.")


class ProbesDraft(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    holdouts: list[PromptPair] = Field(description="New pairs of the proposer's task.")
    negative_tasks: list[CircuitTask] = Field(
        description="Other behaviours, each with its own pairs, that the circuit should not carry."
    )


class TaskWriter(LLMAgent):
    """Writes the task of a circuit experiment from one prompt."""

    system_prompt = f"""You propose what a circuit of a language model does. A circuit is a \
set of neurons and attention heads that the network wires together. You write a task: a \
behaviour, and prompt pairs that measure it.

{_PAIRS}

You get one clean prompt, its exact `token_pieces` and the model's answer to it. Decide \
which part of the prompt carries that answer. Write its corrupted twin, which changes only \
that part, so that the model prefers another answer. Then write more pairs of the same \
behaviour with other words. Every prompt of the task must have the token count that you are \
given; swap tokens one-for-one using `token_pieces` to keep the count exact (replace a \
multi-token word with a phrase of the same token count). The model must \
prefer `good` to `bad` after the clean prompt, and `bad` to `good` after the corrupted one. \
Other tokens don't matter.

{FENCE_RULE}"""
    role = "proposer"

    def draft(self, given: dict, members: str, faults: list[str], note: str = "") -> TaskDraft:
        """One draft of the task.

        Args:
            given: The clean prompt, its answer, the token count and the pairs to write.
            members: What the registry says of the circuit's members.
            faults: What was wrong with the last draft.
            note: Trusted progress and retry instructions kept outside the untrusted fence.

        Returns:
            The draft.

        Examples:
            >>> from types import SimpleNamespace as N
            >>> create = lambda **call: call["response_model"].__name__  # noqa: E731
            >>> client = N(chat=N(completions=N(create=create)))
            >>> TaskWriter("a/p", client=client).draft({"clean": "a"}, "", [])
            'TaskDraft'
        """
        body = json.dumps(
            given, indent=1, ensure_ascii=False
        )  # pragma: no mutate, equivalent: None is falsy  # noqa: E501
        task = (
            "Write the task for this prompt.\n\n"
            f"{fence(body)}\n\n"
            f"The circuit's members:\n\n{fence(members)}"
        )
        return self.structured(TaskDraft, task + _faults(faults) + _note(note))


class ProbeWriter(LLMAgent):
    """Writes the reviewer's holdouts and negative tasks for a circuit hypothesis."""

    system_prompt = f"""You review a claim that a circuit of a language model carries one \
behaviour. You write the tests, and the harness measures them. Try to break the claim.

{_PAIRS}

- `holdouts` are new pairs of the claimed task. Use other words, names and sentence forms \
than the proposer. Don't copy a proposer's prompt. All holdouts have one token count.
- `negative_tasks` are other behaviours that the claim says nothing about. Include some \
that look like the task but need another mechanism. All prompts of one task have one token \
count. Give each task its own name.
- The model can be small, with no instruction training. Use behaviours that a small model \
has: capitals of countries, opposites, subject and verb agreement, a repeated phrase, a \
common idiom. End each prompt just before the target, with no space at its end. Don't put \
the target in the prompt unless the task copies it.
- The model must prefer `good` to `bad` after the clean prompt, and `bad` to `good` after \
the corrupted one. Other tokens don't matter.

{FENCE_RULE}"""
    role = "reviewer"

    def draft(
        self, hypothesis: CircuitHypothesis, wanted: dict, faults: list[str], note: str = ""
    ) -> ProbesDraft:
        """One draft of the probes.

        Args:
            hypothesis: The claim under review.
            wanted: How many holdouts, tasks and pairs to write.
            faults: What was wrong with the last draft, from the intact model only.
            note: Trusted progress and retry instructions kept outside the untrusted fence.

        Returns:
            The draft.

        Examples:
            >>> from types import SimpleNamespace as N
            >>> create = lambda **call: call["response_model"].__name__  # noqa: E731
            >>> client = N(chat=N(completions=N(create=create)))
            >>> pair = PromptPair(clean="a", corrupted="b", good="A", bad="B")
            >>> task = CircuitTask(name="t", description="d", pairs=[pair])
            >>> claim = CircuitHypothesis(model_name="m", circuit_id="C1", task=task,
            ...                           members=["L0/N1"], explanation="e",
            ...                           submitting_agent_model="a/p")
            >>> ProbeWriter("b/r", client=client).draft(claim, {"holdouts": 1}, [])
            'ProbesDraft'
        """
        claim = {"task": hypothesis.task.model_dump(), "explanation": hypothesis.explanation}
        task = (
            f"Write the probes: {json.dumps(wanted)}.\n\nThe claim:\n\n"
            f"{fence(json.dumps(claim, indent=1, ensure_ascii=False))}"
        )
        return self.structured(ProbesDraft, task + _faults(faults) + _note(note))


def _note(note: str) -> str:
    """Trusted retry instructions appended outside the untrusted fence.

    Args:
        note: Progress summary and next-draft instructions, or "".

    Returns:
        The text with leading blank line, or "" for none.

    Examples:
        >>> _note(""), _note("add 2 more")
        ('', '\\n\\nadd 2 more')
    """
    return f"\n\n{note}" if note else ""


def _faults(faults: list[str]) -> str:
    """The faults of the last draft as a part of the next prompt.

    Args:
        faults: One line for each fault.

    Returns:
        The text, or "" for none.

    Examples:
        >>> _faults([])
        ''
    """
    if not faults:
        return ""
    return (
        "\n\nThe sound pairs of your earlier drafts are kept. These checks failed. Write new "
        f"pairs in their place:\n\n{fence(chr(10).join(faults))}"
    )
