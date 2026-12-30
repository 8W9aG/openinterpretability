"""The capability benchmarks, each with its data pinned and its scoring rule written down.

A benchmark uses one of two tests. ``greedy`` asks if the model continues a context with the
one right target. ``choice`` asks which of several options the model finds most probable after
the context. A new benchmark of either type needs one entry in :data:`BENCHMARKS`. The runner,
the records, the checks and the site read this list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class Question:
    """One item: what the model reads, and the texts that can follow it."""

    context: str
    options: tuple[str, ...]  # one option alone for a greedy test
    right: int = 0  # the index of the right option


@dataclass(frozen=True)
class CapabilityBenchmark:
    """One benchmark: what it measures, its pinned data and its scoring rule."""

    name: str  # its folder in wiki/capability/ and its page's name
    title: str
    measures: str
    rule_id: str  # changes when the rule changes, so that old scores no longer count
    rule: str
    repo: str  # the Hugging Face dataset
    revision: str  # its full commit hash
    file: str
    sha256: str  # of the file
    items: int
    licence: str
    paper: str
    paper_url: str
    comparison: str  # how the registry's scores compare with published ones
    test: Literal["greedy", "choice"]  # how an item is marked (run.py, mark)
    question: Callable[[dict], Question]  # a row of the file as an item

    @property
    def source_url(self) -> str:
        """The data file's page on the Hugging Face Hub, at the pinned revision.

        Examples:
            >>> LAMBADA.source_url.startswith("https://huggingface.co/datasets/EleutherAI/")
            True
        """
        return f"https://huggingface.co/datasets/{self.repo}/blob/{self.revision}/{self.file}"


def last_word(row: dict) -> Question:
    """Split a passage at its last space: the context, and the last word with its space.

    Args:
        row: A row of the data file, with the passage in ``text``.

    Returns:
        The item, with the last word as its one option.

    Examples:
        >>> last_word({"text": "She can do it, Shane"})
        Question(context='She can do it,', options=(' Shane',), right=0)
    """
    context, _, word = row["text"].rpartition(" ")
    return Question(context, (f" {word}",))


def arc_prompt(question: str) -> str:
    """The zero-shot prompt of one ARC question.

    Args:
        question: The question's text.

    Returns:
        The prompt.

    Examples:
        >>> arc_prompt("Why?")
        'Question: Why?\\nAnswer:'
    """
    return f"Question: {question.strip()}\nAnswer:"


def arc_question(row: dict) -> Question:
    """One ARC question with its options.

    Args:
        row: A row of the data file. The labels of its options are letters or digits, and
            ``answerKey`` is the right one's label.

    Returns:
        The item.

    Examples:
        >>> choices = {"text": ["ice", "steam"], "label": ["1", "2"]}
        >>> arc_question({"question": "What is hot?", "choices": choices, "answerKey": "2"})
        Question(context='Question: What is hot?\\nAnswer:', options=(' ice', ' steam'), right=1)
    """
    choices = row["choices"]
    return Question(arc_prompt(row["question"]), tuple(f" {text}" for text in choices["text"]),
                    choices["label"].index(row["answerKey"]))  # fmt: skip


LAMBADA = CapabilityBenchmark(
    name="lambada-openai",
    title="LAMBADA (OpenAI version)",
    measures="Predicting the last word of a passage from a novel. People can guess the word "
    "when they read the whole passage, but not from its last sentence alone. So a model must "
    "use the wider context.",
    rule_id="last-word-top1-v1",
    rule="The passage is split at its last space. The model reads the passage with no special "
    "token added. An item is right when each token of the last word is the model's top "
    "prediction, given the true tokens before it. The score is the share of items that are "
    "right. This is the accuracy of the task lambada_openai in EleutherAI's "
    "lm-evaluation-harness.",
    repo="EleutherAI/lambada_openai",
    revision="900124bf3b8235c6daf21033af9948b3f07346c4",
    file="data/lambada_test.jsonl",
    sha256="4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    items=5153,
    licence="MIT, as its dataset card states. The original LAMBADA is CC BY 4.0.",
    paper="Paperno et al. (2016)",
    paper_url="https://arxiv.org/abs/1606.06031",
    comparison="EleutherAI published the scores of the three Pythia models on this data and "
    "rule, from runs in float16. In float16, this runner gives their scores to within 0.2 "
    "points. The scores on this page are from float32 runs. There Pythia-70m scores 4.2 points "
    "higher, Pythia-160m 2.5 points higher, and Pythia-410m the same.",
    test="greedy",
    question=last_word,
)

ARC_EASY = CapabilityBenchmark(
    name="arc-easy",
    title="ARC-Easy",
    measures="Answering grade-school science questions with several options. It tests what a "
    "model knows, and not how it uses a long text. Guessing gives 25.0%.",
    rule_id="choice-sum-logprob-v1",
    rule="The model reads the question as 'Question: ...', then 'Answer:' on a new line, with "
    "no special token added. Each option follows it after a space. The model's answer is the "
    "option whose tokens have the highest total log-probability. An item is right when that "
    "is the correct option. The score is the share of items that are right. This is the "
    "measure acc of the task arc_easy in EleutherAI's lm-evaluation-harness.",
    repo="allenai/ai2_arc",
    revision="210d026faf9955653af8916fad021475a3f00453",
    file="ARC-Easy/test-00000-of-00001.parquet",
    sha256="4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    items=2376,
    licence="CC BY-SA 4.0, as its dataset card states. The paper says that its largest source "
    "gave its questions for non-commercial research.",
    paper="Clark et al. (2018)",
    paper_url="https://arxiv.org/abs/1803.05457",
    comparison="EleutherAI published the scores of the three Pythia models on this data and "
    "rule, from runs in float16. In float16, this runner gives their scores to within 0.5 "
    "points. Half precision gives many options exactly the same score, so rounding decides "
    "those items. The scores on this page are from float32 runs, where no item of these models "
    "ties. They are within 0.3 points of the published ones.",
    test="choice",
    question=arc_question,
)


def stopped_arc_question(row: dict) -> Question:
    """Require the model to end each answer, even when one option begins another.

    Args:
        row: One ARC-Easy source row.

    Returns:
        The standard question with a newline after each option.

    Examples:
        >>> choices = {"text": ["CO", "CO2"], "label": ["A", "B"]}
        >>> stopped_arc_question({"question": "Gas?", "choices": choices, "answerKey": "B"}).options
        (' CO\\n', ' CO2\\n')
    """
    item = arc_question(row)
    return replace(item, options=tuple(option + "\n" for option in item.options))


ARC_EASY_STOP = replace(
    ARC_EASY,
    name="arc-easy-stop",
    title="ARC-Easy with a newline",
    rule_id="choice-sum-logprob-newline-v1",
    rule="Use the ARC-Easy prompt and leading space. Sum the log probabilities of all option "
    "tokens and a final newline. The first option with the highest total wins.",
    comparison="The standard ARC-Easy score omits the newline. The newline lets a longer "
    "option beat an option that matches its beginning.",
    question=stopped_arc_question,
)

BENCHMARKS = {b.name: b for b in (LAMBADA, ARC_EASY, ARC_EASY_STOP)}
