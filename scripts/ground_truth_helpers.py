"""Probe fitting, installation, and gating helpers for ``ground_truth.py``."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from ground_truth_gate import gate_scores, line_fit, passes  # noqa: E402
from ground_truth_head import set_head  # noqa: E402
from ground_truth_rules import label  # noqa: E402
from untrained_null import CORPUS  # noqa: E402

TARGET_LOGIT = 4.0  # the median pre-activation on labelled tokens, well into GELU's range


def documents(tokenizer) -> list[list[int]]:
    """The corpus's documents as token ids, cut to GPT-2's window of 1,024.

    Args:
        tokenizer: Tokenizer used to encode each corpus document.

    Returns:
        Token id lists for each corpus document with at least two tokens.
    """
    from openinterpretability.evidence import read_corpus

    return [ids[:1024] for t in read_corpus(CORPUS)[0] if len(ids := tokenizer.encode(t)) > 1]


@torch.no_grad()
def mlp_inputs(runner, docs, layer: int) -> torch.Tensor:
    """``[tokens, d_model]``: what ``layer``'s MLP reads, first tokens left out.

    Args:
        runner: Model runner used to execute forward passes.
        docs: Token id lists for the corpus documents.
        layer: Zero-based layer index whose MLP input to capture.

    Returns:
        Concatenated MLP input tensor across all documents.
    """
    rows = []

    def record(_module, args):
        """Append the current document's MLP input activations, without the first token.

        Args:
            _module: Hooked MLP module (unused).
            args: Forward pre-hook input tuple whose first item holds hidden states.
        """
        rows.append(args[0][0, 1:].cpu())

    handle = runner.mlp(layer).register_forward_pre_hook(record)
    try:
        for ids in docs:
            runner.forward({"input_ids": torch.tensor([ids], device=runner.device)})
    finally:
        handle.remove()
    return torch.cat(rows)


def install(runner, plants: list[dict], weights: dict) -> None:
    """Write each plant's input column and bias into the model, in place.

    Args:
        runner: Model runner whose MLP weights are modified.
        plants: Plant dicts naming ``layer``, ``neuron``, and ``rule``.
        weights: Map from rule name to ``(weight, bias)`` tensors.
    """
    for p in plants:
        fc = runner.mlp(p["layer"]).c_fc  # GPT-2's Conv1D: weight is [d_model, d_mlp]
        w, b = weights[p["rule"]]
        fc.weight.data[:, p["neuron"]] = w.to(fc.weight)
        fc.bias.data[p["neuron"]] = b.to(fc.bias)
        if head := p.get("head"):  # a plant of a head and a neuron (#9081)
            set_head(runner.model, head["layer"], head["index"], weights[f"{p['rule']}:head"])


def unstudied(
    layer: int, rng: random.Random, model: str = "openai-community/gpt2", width: int = 3072
) -> int:
    """A random neuron of ``layer`` of ``model`` with no experiment in the registry.

    Args:
        layer: Zero-based layer index to sample from.
        rng: Random number generator for sampling a neuron index.
        model: The model's name. The default is GPT-2 small.
        width: The number of neurons in one layer. The default is that of GPT-2 small.

    Returns:
        Neuron index not yet present in the registry for ``layer``.
    """
    studied = Path("wiki/experiments") / model.replace("/", "--") / f"L{layer}"
    taken = (
        {int(d.name[1:].split("-")[0]) for d in studied.glob("N*")} if studied.exists() else set()
    )
    while (n := rng.randrange(width)) in taken:
        pass
    return n


def fit_plants(
    run, docs, labels: dict, fit: torch.Tensor, rng: random.Random, specs: list, line: bool = False
):
    """Fit each plant's probe on the ``fit`` tokens. Return the plants and their weights.

    ``specs`` holds one ``(rule, layer, description)`` per plant, as ``PLANTS`` does.

    Args:
        run: Model runner used to collect MLP inputs.
        docs: Token id lists for the corpus documents.
        labels: Map from rule name to boolean token label tensors.
        fit: Boolean mask selecting tokens from the fit split.
        rng: Random number generator for picking unstudied neurons.
        specs: List of ``(rule, layer, description)`` tuples to plant.
        line: Whether to put the probe's decision point at the gate's line (#9080), with
            ``line_fit``. By default the plant is only scaled so that its median positive
            reads ``TARGET_LOGIT``.

    Returns:
        Tuple of plant metadata dicts and rule-to-``(weight, bias)`` dict.
    """
    from openinterpretability.harness.probing import fit_logistic

    plants, weights = [], {}
    for rule, layer, description in specs:
        y, x = labels[rule], mlp_inputs(run, docs, layer)
        w, b = fit_logistic(x[fit], y[fit])
        z = x[fit] @ w + b
        median = float(z[y[fit]].median())
        if line:
            gain, offset = line_fit(median, float(z.max()), TARGET_LOGIT)
        else:
            gain, offset = TARGET_LOGIT / median, 0.0
        weights[rule] = (w * gain, b * gain + offset)
        neuron = unstudied(layer, rng)
        plants.append({"rule": rule, "layer": layer, "neuron": neuron, "description": description})
        click.echo(f"fitted {rule} at L{layer}: {int(y.sum())} labelled tokens")
    return plants, weights


def gate_plants(run, docs, labels: dict, test: torch.Tensor, plants: list[dict]) -> None:
    """Score each installed plant on the ``test`` tokens, and mark whether it passes the gate.

    It runs on the model with every plant installed, which is the model that the audit uses.

    Args:
        run: Model runner with all plants installed.
        docs: Token id lists for the corpus documents.
        labels: Map from rule name to boolean token label tensors.
        test: Boolean mask selecting tokens from the held-out split.
        plants: Plant dicts updated in place with ``gate`` and ``passed``.
    """
    for p in plants:
        x = mlp_inputs(run, docs, p["layer"])
        fc = run.mlp(p["layer"]).c_fc
        pre = x @ fc.weight[:, p["neuron"]].cpu() + fc.bias[p["neuron"]].cpu()
        act = torch.nn.functional.gelu(pre, approximate="tanh")
        p["gate"] = gate_scores(act, labels[p["rule"]], test, float(act.max()))
        p["passed"] = passes(p["gate"])
        click.echo(f"{p['rule']}: {p['gate']} -> {'pass' if p['passed'] else 'DROP'}")


def model_score(run, docs, labels: dict, test: torch.Tensor, weights: dict):
    """The ``score`` of ``gate_stable`` on ``run``: install the plants, read one, restore.

    Args:
        run: The model runner, with no plant installed.
        docs: The documents, as token ids.
        labels: Each rule's labels over the documents' tokens.
        test: The mask of the held-out tokens.
        weights: Each rule's planted input column and bias.

    Returns:
        Callable scoring a single plant with only ``installed`` plants active.
    """

    def score(installed: list[dict], plant: dict) -> dict:
        """``plant``'s gate scores with the plants of ``installed``, and only those, in place.

        Args:
            installed: The plants to install for this score.
            plant: The plant to score.

        Returns:
            Gate metric dict for ``plant``.
        """
        # Keep each column that the install writes over, so that the model is clean again
        # after the score, whatever happens.
        saved = []
        for p in installed:
            fc, n = run.mlp(p["layer"]).c_fc, p["neuron"]
            saved.append((fc, n, fc.weight.data[:, n].clone(), fc.bias.data[n].clone()))
        install(run, installed, weights)
        try:
            x = mlp_inputs(run, docs, plant["layer"])
            fc = run.mlp(plant["layer"]).c_fc
            pre = x @ fc.weight[:, plant["neuron"]].cpu() + fc.bias[plant["neuron"]].cpu()
            act = torch.nn.functional.gelu(pre, approximate="tanh")
            return gate_scores(act, labels[plant["rule"]], test, float(act.max()))
        finally:
            for fc, n, w, b in reversed(saved):
                fc.weight.data[:, n], fc.bias.data[n] = w, b

    return score


def split_labels(run, rules) -> tuple[list, torch.Tensor, dict]:
    """The documents, the mask of the fit (even) documents' tokens, and each rule's labels.

    First tokens are left out, as ``mlp_inputs`` leaves them out.

    Args:
        run: The model runner, for its tokenizer.
        rules: The names of the rules to label.

    Returns:
        Tuple of document token id lists, fit mask tensor, and rule label dict.
    """
    docs = documents(run.tokenizer)
    doc_of = torch.cat([torch.full((len(ids) - 1,), d) for d, ids in enumerate(docs)])
    labels = {
        r: torch.cat([torch.tensor(label(r, run.tokenizer, ids)[1:]) for ids in docs])
        for r in rules
    }
    return docs, doc_of % 2 == 0, labels
