"""Which source position carries an answer: attention-edge knockout by layer window (#5059).

Geva et al. (2023, §5) block the answer position's attention to source positions in a window
of layers. Then they read the change in the prediction. A large cut in a
window says that the answer moves from those positions to the answer's position in those
layers. For example, #5015 asks whether pythia-70m reads " days" or " year" for its answer.

:func:`scan` gives the cut for each window. The cut is the clean log-probability of the
answer minus its log-probability with the edges blocked. The measure is reported, not
gated: no answer rule reads it. Information that moved to other positions in earlier
layers is not blocked (the paper's "information leakage").
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.explain.explain_coverage import _log_prob
from openinterpretability.knockout.mask import edge_knockout

WINDOW = 9  # layers in a window: the paper's choice for GPT-2


def source_positions(runner, prompt: str, source: str) -> list[int]:
    """The positions of the prompt's tokens that decode to ``source`` exactly.

    The positions are those of the model's input, so a BOS token that the tokenizer adds
    counts.

    Args:
        runner: Model runner whose ``encode`` and tokenizer the model's input comes from.
        prompt: Prompt text.
        source: One token's text, with its leading space, such as ``" year"``.

    Returns:
        Every matching position, from zero.

    Raises:
        ValueError: No token of the prompt is ``source``.

    Examples:
        >>> from types import SimpleNamespace
        >>> import torch
        >>> words = ["The", " sky", " is", " sky"]
        >>> runner = SimpleNamespace(
        ...     encode=lambda p: {"input_ids": torch.tensor([[0, 1, 2, 1]])},
        ...     tokenizer=SimpleNamespace(decode=lambda ids: words[ids[0]]))
        >>> source_positions(runner, "The sky is sky", " sky")
        [1, 3]
    """
    ids = runner.encode(prompt)["input_ids"][0].tolist()
    found = [i for i, t in enumerate(ids) if runner.tokenizer.decode([t]) == source]
    if not found:
        raise ValueError(f"no token of the prompt is {source!r}")
    return found


def windows(n_layers: int, window: int) -> list[range]:
    """One window of ``window`` layers centred on each layer, clipped at both ends.

    An even window has one more layer after its centre than before it.

    Args:
        n_layers: Number of layers in the model.
        window: Number of layers in a window. A window at either end has fewer.

    Returns:
        The windows, in the order of their centre layers.

    Raises:
        ValueError: ``window`` is less than one.

    Examples:
        >>> [(w.start, w.stop) for w in windows(4, 3)]
        [(0, 2), (0, 3), (1, 4), (2, 4)]
        >>> [(w.start, w.stop) for w in windows(3, 4)]
        [(0, 3), (0, 3), (1, 3)]
    """
    if window < 1:
        raise ValueError(f"a window needs at least one layer, not {window}")
    before = (window - 1) // 2
    return [range(max(0, c - before), min(n_layers, c - before + window)) for c in range(n_layers)]


def knockout_cut(runner, prompt: str, token: int, position: int, keys: Sequence[int],
                 layers: Sequence[int], clean: float | None = None) -> float:  # fmt: skip
    """The fall in the answer's log-probability when ``position`` can't read ``keys``.

    Args:
        runner: Model runner for the forward passes.
        prompt: Prompt text.
        token: The answer's token id.
        position: Position where the answer is predicted. It is the blocked query.
        keys: Key positions that ``position`` may not read.
        layers: Layer indices where the edges are blocked.
        clean: The answer's clean log-probability, if known, to save a pass.

    Returns:
        The clean log-probability minus the blocked one. A positive cut means that the
        blocked edges helped the answer.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.harness.hooks import NeuronHookRunner
        >>> _ = torch.manual_seed(0)
        >>> config = GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=10, eos_token_id=0,
        ...                     bos_token_id=0)
        >>> runner = NeuronHookRunner(GPT2LMHeadModel(config).eval())
        >>> ids = torch.tensor([1, 2, 3])
        >>> knockout_cut(runner, ids, 4, -1, [], [0, 1])
        0.0
        >>> knockout_cut(runner, ids, 4, -1, [0, 1], [0, 1]) != 0.0
        True
    """
    clean = _log_prob(runner, prompt, token, position) if clean is None else clean
    with edge_knockout(runner, layers, position, keys):
        return clean - _log_prob(runner, prompt, token, position)


def scan(runner, prompt: str, token: int, position: int, keys: Sequence[int],
         window: int = WINDOW) -> list[float]:  # fmt: skip
    """The cut of :func:`knockout_cut` in each window of :func:`windows`.

    Args:
        runner: Model runner for the forward passes.
        prompt: Prompt text.
        token: The answer's token id.
        position: Position where the answer is predicted.
        keys: Key positions that ``position`` may not read.
        window: Number of layers in each window.

    Returns:
        One cut for each centre layer, from the first layer to the last.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.harness.hooks import NeuronHookRunner
        >>> _ = torch.manual_seed(0)
        >>> config = GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=10, eos_token_id=0,
        ...                     bos_token_id=0)
        >>> runner = NeuronHookRunner(GPT2LMHeadModel(config).eval())
        >>> ids = torch.tensor([1, 2, 3])
        >>> cuts = scan(runner, ids, 4, -1, [0], window=1)
        >>> len(cuts), cuts == [knockout_cut(runner, ids, 4, -1, [0], [i]) for i in range(2)]
        (2, True)
    """
    clean = _log_prob(runner, prompt, token, position)
    return [knockout_cut(runner, prompt, token, position, keys, w, clean)
            for w in windows(runner.n_layers, window)]  # fmt: skip
