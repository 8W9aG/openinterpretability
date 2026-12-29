"""What a checkpoint of an edit sequence measures on the model itself (#5362, #15703).

``rome_sequence`` tests the explanations. This module holds the model's own measures, such as
the recall of the edited facts and the loss. It also holds the cache of the texts' tokens.
"""

from __future__ import annotations

import torch


def top_share(model, tokenizer, facts) -> float:
    """The share of ``facts`` whose new object is the model's top prediction, with no prefix.

    Args:
        model: The model, as it is now.
        tokenizer: Its tokenizer.
        facts: The facts.
    """
    if not facts:
        return 0.0
    device = next(model.parameters()).device
    hits = 0
    with torch.no_grad():
        for subject, relation, obj in facts:
            ids = torch.tensor([tokenizer(subject + relation)["input_ids"]], device=device)
            hits += int(model(ids).logits[0, -1].argmax()) == tokenizer(obj)["input_ids"][0]
    return hits / len(facts)


def sample_loss(model, batches: list[torch.Tensor]) -> float:
    """The model's mean next-token loss on the corpus sample.

    Args:
        model: The model, as it is now.
        batches: The corpus sample.
    """
    device = next(model.parameters()).device
    with torch.no_grad():
        losses = [float(model(b.to(device), labels=b.to(device)).loss) for b in batches]
    return sum(losses) / len(losses)


def distance(delta: torch.Tensor | dict, weight: torch.Tensor | dict) -> float:
    """‖ΔW‖ / ‖W_0‖, the normalised weight distance of the edited layer or layers.

    Args:
        delta: The summed change of the layer's output matrix. For edits of several layers,
            each layer's change by parameter name, and the norms are over all of them.
        weight: The base output matrix, or each layer's by parameter name.
    """

    def norm(value: torch.Tensor | dict) -> float:
        """The Frobenius norm over one matrix, or over all the matrices of a dict.

        Args:
            value: The matrix or matrices.
        """
        parts = value.values() if isinstance(value, dict) else [value]
        return sum(float(p.double().norm()) ** 2 for p in parts) ** 0.5

    return norm(delta) / norm(weight)


def encode_once(runner) -> None:
    """Make ``runner`` keep the tokens of each text, so that it encodes the text once.

    A checkpoint encodes each probe text twice, and each time sends its tokens to the GPU.
    That was most of a checkpoint's time on a shared GPU (#15703). An edit changes weights
    and not the tokenizer, so the tokens hold for the whole run.

    Args:
        runner: The loaded model's runner. Its ``encode`` is replaced on this object alone.
    """
    encode, kept = runner.encode, {}

    def cached(inputs):
        """``encode``, from the kept tokens when ``inputs`` is one text.

        Args:
            inputs: As ``encode`` takes them. Only a single text is kept, alone or
                in a list of one, which ``encode`` treats the same.
        """
        one = [inputs] if isinstance(inputs, str) else inputs
        if not isinstance(one, list) or len(one) != 1 or not isinstance(one[0], str):
            return encode(inputs)
        if one[0] not in kept:
            kept[one[0]] = encode(inputs)
        return kept[one[0]]

    runner.encode = cached
