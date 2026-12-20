"""The capability benchmarks, each with its data pinned and its scoring rule written down.

A new benchmark of the same type (a context, and a target that the model must continue it
with) needs one entry in :data:`BENCHMARKS`. The runner, the records, the checks and the site
read this list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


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
    split: Callable[[dict], tuple[str, str]]  # a row of the file as (context, target)

    @property
    def source_url(self) -> str:
        """The data file's page on the Hugging Face Hub, at the pinned revision.

        Examples:
            >>> LAMBADA.source_url.startswith("https://huggingface.co/datasets/EleutherAI/")
            True
        """
        return f"https://huggingface.co/datasets/{self.repo}/blob/{self.revision}/{self.file}"


def last_word(row: dict) -> tuple[str, str]:
    """Split a passage at its last space: the context, and the last word with its space.

    Args:
        row: A row of the data file, with the passage in ``text``.

    Returns:
        The context and the target.

    Examples:
        >>> last_word({"text": "She can do it, Shane"})
        ('She can do it,', ' Shane')
    """
    context, _, word = row["text"].rpartition(" ")
    return context, f" {word}"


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
    split=last_word,
)

BENCHMARKS = {b.name: b for b in (LAMBADA,)}
