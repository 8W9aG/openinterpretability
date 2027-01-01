"""Registry coverage: how much of each MLP layer's effect on the loss the VERIFIED poles keep.

For one layer, mean-ablating every neuron raises the model's next-token loss. The rise
is what that layer contributes. The coverage of the layer is the share of that rise that
comes back when only the VERIFIED poles keep their real activations:

    recovered = (loss_ablated - loss_kept) / (loss_ablated - loss_clean)

A neuron's activation has two poles: its positive part and its negative part. Each part is
replaced by its own mean over a separate sample of the corpus, unless that pole is
VERIFIED. So a neuron whose positive pole is VERIFIED keeps its positive part only.

Resample ablation (``ablation="resample"``) is the other choice. Each pole outside the kept
set takes its value at a random token position of the fit windows. One whole row of the layer
is drawn for each position, so the joint values of the neurons stay as in the data. The
ablated, kept-VERIFIED and kept-random runs use the same draws.

Both ablations keep a VERIFIED pole's real activations, so they test the units. The
simulated run (``coverage_simulation.py``) gives each VERIFIED pole the value that a
simulator predicts from its explanation alone, so it tests the explanations.

The same number of poles, drawn at random from the layer's other poles, gives a baseline.
It is the mean over several draws.
VERIFIED poles that recover no more than random ones explain no more of the loss than
any poles would.

This is a running measure of how much of the model the registry explains. It is
reported, not gated. ``open-interpretability coverage`` writes one row per layer.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import torch

from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.harness.hooks import NeuronHookRunner

CE_CHUNK = 512  # token positions per cross-entropy chunk: Qwen2.5's vocabulary is 151,936


def verified_standings(model_name: str, wiki_dir: Path = DEFAULT_WIKI_DIR):
    """Yield each pole of ``model_name`` that stands VERIFIED.

    Standing uses the site's rules, errata included (``builder/registry/standing.py``).

    Args:
        model_name: The Hugging Face model ID.
        wiki_dir: The registry folder that holds the experiment records.

    Yields:
        ``(layer, neuron_idx, pole, standing)`` for each VERIFIED pole.

    Examples:
        >>> list(verified_standings("m", getfixture("tmp_path")))
        []
    """
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.core.errata import load_errata
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.paths import experiments_dir

    folder = experiments_dir(Path(wiki_dir))
    model_folder = folder / model_slug(model_name)
    records = load_records(model_folder if model_folder.is_dir() else folder)
    for model in build_tree(records, load_errata(wiki_dir)):
        if model.name != model_name:
            continue
        for layer in model.layers:
            for neuron in layer.neurons:
                for side, standing in neuron.standings.items():
                    if standing.verified:
                        yield layer.layer, neuron.idx, side, standing


def verified_poles(model_name: str, wiki_dir: Path = DEFAULT_WIKI_DIR) -> dict[int, set]:
    """The neuron poles that stand VERIFIED, as ``{layer: {(neuron_idx, pole)}}``.

    Args:
        model_name: Hugging Face model ID to filter VERIFIED standings by.
        wiki_dir: Registry folder that holds experiment records and errata.

    Returns:
        The VERIFIED poles of each layer that has one.

    Examples:
        >>> verified_poles("m", getfixture("tmp_path"))
        {}
    """
    out: dict[int, set] = {}
    for layer, idx, side, _ in verified_standings(model_name, wiki_dir):
        out.setdefault(layer, set()).add((idx, side))
    return out


def windows(runner: NeuronHookRunner, texts: Sequence[str], count: int, tokens: int, seed: int):
    """Two disjoint sets of ``count`` windows of ``tokens`` tokens: one to fit, one to test.

    Each window is the start of one document long enough to fill it.

    Args:
        runner: Model hook runner whose tokenizer encodes ``texts``.
        texts: Corpus documents to draw token windows from.
        count: Number of windows in each of the fit and test splits.
        tokens: Exact token length taken from the start of each eligible document.
        seed: Random seed that shuffles eligible documents before splitting.

    Returns:
        The fit windows and the test windows, each as ``[count, tokens]`` token IDs.

    Raises:
        ValueError: Too few documents fill a window.

    Examples:
        >>> from types import SimpleNamespace
        >>> lengths = lambda text: {"input_ids": [len(word) for word in text.split()]}
        >>> runner = SimpleNamespace(tokenizer=lengths)
        >>> fit, test = windows(runner, ["a bb ccc", "dd e", "f"], count=1, tokens=2, seed=0)
        >>> sorted(fit.tolist() + test.tolist())
        [[1, 2], [2, 1]]
    """
    ids = [runner.tokenizer(t)["input_ids"] for t in texts]
    starts = [row[:tokens] for row in ids if len(row) >= tokens]
    random.Random(seed).shuffle(starts)
    if len(starts) < 2 * count:
        raise ValueError(f"only {len(starts)} documents have {tokens} tokens; need {2 * count}")
    fit, test = starts[:count], starts[count : 2 * count]
    return torch.tensor(fit), torch.tensor(test)


def pole_means(runner: NeuronHookRunner, ids: torch.Tensor, layer: int, batch: int):
    """The mean positive part and mean negative part of each neuron's activation.

    Args:
        runner: Model hook runner used to record MLP activations.
        ids: Fit token windows of shape ``[windows, tokens]``.
        layer: Zero-based MLP layer index to measure.
        batch: Number of windows per forward pass.

    Returns:
        ``(m_pos, m_neg)``, each a ``[width]`` tensor.

    Examples:
        >>> from types import SimpleNamespace
        >>> acts = torch.tensor([[[1.0, -2.0], [3.0, 0.0]]])
        >>> runner = SimpleNamespace(layer_activations=lambda ids, layers: {0: acts})
        >>> ids = torch.tensor([[5, 6]])
        >>> pos, neg = pole_means(runner, ids, layer=0, batch=1)
        >>> pos.tolist(), neg.tolist()
        ([2.0, 0.0], [0.0, -1.0])
    """
    pos = neg = None
    for chunk in ids.split(batch):
        act = runner.layer_activations(chunk, [layer])[layer].float().flatten(0, -2)
        p, n = act.clamp(min=0).sum(0), act.clamp(max=0).sum(0)
        pos, neg = (p, n) if pos is None else (pos + p, neg + n)
    total = ids.numel()
    return pos / total, neg / total


def keep_masks(keep: set, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two boolean masks over the neurons: the kept positive poles, and the kept negative poles.

    Args:
        keep: The kept poles, as ``{(neuron_idx, "positive" | "negative")}``.
        width: The number of neurons in the layer.

    Returns:
        ``(keep_pos, keep_neg)``, each a ``[width]`` boolean tensor.

    Examples:
        >>> pos, neg = keep_masks({(1, "positive"), (0, "negative")}, width=2)
        >>> pos.tolist(), neg.tolist()
        ([False, True], [True, False])
    """
    keep_pos = torch.zeros(width, dtype=torch.bool)
    keep_neg = torch.zeros(width, dtype=torch.bool)
    for idx, pole in keep:
        (keep_pos if pole == "positive" else keep_neg)[idx] = True
    return keep_pos, keep_neg


def keep_poles(means, keep: set, width: int):
    """An intervention that mean-ablates every pole outside ``keep``.

    Args:
        means: Pair ``(m_pos, m_neg)`` of per-neuron pole means from :func:`pole_means`.
        keep: Kept poles as ``{(neuron_idx, "positive" | "negative")}``.
        width: Number of MLP neurons in the layer.

    Returns:
        An intervention for ``NeuronHookRunner.run_with_interventions``.

    Examples:
        >>> means = torch.tensor([0.5, 0.5]), torch.tensor([0.0, 0.0])
        >>> keep_poles(means, {(0, "positive")}, width=2)(torch.tensor([[3.0, 3.0]])).tolist()
        [[3.0, 0.5]]
    """
    m_pos, m_neg = means
    keep_pos, keep_neg = keep_masks(keep, width)

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Replace every pole outside ``keep`` in ``act`` with its fit-set mean.

        Args:
            act: Layer activations with neurons on the last axis.
        """
        dev = act.device
        pos = torch.where(keep_pos.to(dev), act.clamp(min=0), m_pos.to(dev, act.dtype))
        neg = torch.where(keep_neg.to(dev), act.clamp(max=0), m_neg.to(dev, act.dtype))
        return pos + neg

    return intervene


def fit_rows(runner: NeuronHookRunner, ids: torch.Tensor, layer: int, batch: int):
    """Every token position's activation row of ``layer``, as ``[positions, width]`` on the CPU.

    Args:
        runner: The model's hook runner.
        ids: The fit windows, as ``[windows, tokens]`` token IDs.
        layer: The MLP layer to read.
        batch: The number of windows in one forward pass.

    Returns:
        A float32 tensor with one row for each token position of ``ids``.

    Examples:
        >>> from types import SimpleNamespace
        >>> acts = torch.tensor([[[1.0, -2.0], [3.0, 0.0]]])
        >>> runner = SimpleNamespace(layer_activations=lambda ids, layers: {0: acts})
        >>> ids = torch.tensor([[5, 6]])
        >>> fit_rows(runner, ids, layer=0, batch=1).tolist()
        [[1.0, -2.0], [3.0, 0.0]]
    """
    rows = [
        runner.layer_activations(chunk, [layer])[layer].float().flatten(0, -2).cpu()
        for chunk in ids.split(batch)
    ]
    return torch.cat(rows)


def resample_poles(rows: torch.Tensor, keep: set, width: int, seed: int):
    """An intervention that resample-ablates every pole outside ``keep``.

    Each token position takes the row ``rows[i]`` for a random ``i``. The draws come from a
    generator seeded with ``seed``, so two interventions with one seed draw the same rows.

    Args:
        rows: The fit rows of :func:`fit_rows`.
        keep: The kept poles, as ``{(neuron_idx, "positive" | "negative")}``.
        width: The number of neurons in the layer.
        seed: The seed of the draws.

    Returns:
        An intervention for ``NeuronHookRunner.run_with_interventions``.

    Examples:
        The kept pole has its own value. The other neuron takes the only fit row's value:

        >>> rows = torch.tensor([[7.0, 7.0]])
        >>> intervene = resample_poles(rows, {(0, "positive")}, width=2, seed=0)
        >>> intervene(torch.tensor([[3.0, 3.0]])).tolist()
        [[3.0, 7.0]]
    """
    keep_pos, keep_neg = keep_masks(keep, width)
    generator = torch.Generator().manual_seed(seed)

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Replace the poles outside ``keep`` in ``act`` with the poles of drawn rows.

        Args:
            act: The layer's activations, with the neurons on the last axis.
        """
        dev = act.device
        drawn = torch.randint(len(rows), (act.shape[:-1].numel(),), generator=generator)
        donor = rows[drawn].view(act.shape).to(dev, act.dtype)
        pos = torch.where(keep_pos.to(dev), act.clamp(min=0), donor.clamp(min=0))
        neg = torch.where(keep_neg.to(dev), act.clamp(max=0), donor.clamp(max=0))
        return pos + neg

    return intervene


@torch.no_grad()
def mean_loss(runner: NeuronHookRunner, ids: torch.Tensor, batch: int, interventions=None):
    """Mean next-token cross-entropy over ``ids``, with optional MLP interventions.

    Args:
        runner: Model hook runner used to compute next-token logits.
        ids: Token windows of shape ``[windows, tokens]``.
        batch: Number of windows per forward pass.
        interventions: Optional mapping from layer index to intervention callable.

    Returns:
        The mean loss per predicted token, in nats.

    Examples:
        Equal logits over 4 tokens give a loss of log 4:

        >>> from types import SimpleNamespace
        >>> uniform = lambda inputs, interventions: torch.zeros(1, 3, 4)
        >>> runner = SimpleNamespace(device="cpu", run_with_interventions=uniform)
        >>> round(mean_loss(runner, torch.tensor([[0, 1, 2]]), batch=1), 4)
        1.3863
    """
    total, count = 0.0, 0
    for chunk in ids.split(batch):
        chunk = chunk.to(runner.device)
        logits = runner.run_with_interventions({"input_ids": chunk}, interventions)
        flat = logits[:, :-1].flatten(0, 1)
        target = chunk[:, 1:].flatten()
        for lo in range(0, target.numel(), CE_CHUNK):
            part = flat[lo : lo + CE_CHUNK].float()
            total += torch.nn.functional.cross_entropy(
                part, target[lo : lo + CE_CHUNK], reduction="sum"
            ).item()
        count += target.numel()
    return total / count


def random_poles(verified: set, width: int, seed: int) -> set:
    """As many poles as ``verified``, drawn from the layer's other poles (or all of them).

    Args:
        verified: VERIFIED poles to exclude and match in count.
        width: Number of MLP neurons in the layer.
        seed: Random seed for sampling the baseline poles.

    Returns:
        The drawn poles, as ``{(neuron_idx, pole)}``.

    Examples:
        >>> random_poles({(0, "positive")}, width=1, seed=0)
        {(0, 'negative')}
    """
    others = [
        (i, p) for i in range(width) for p in ("positive", "negative") if (i, p) not in verified
    ]
    return set(random.Random(seed).sample(others, min(len(verified), len(others))))


def recovered(clean: float, ablated: float, kept: float) -> float | None:
    """The share of the ablation's loss rise that keeping the poles brings back.

    Args:
        clean: Unablated mean next-token loss.
        ablated: Mean next-token loss with every pole in the layer ablated.
        kept: Mean next-token loss with the selected poles kept.

    Returns:
        The share, or ``None`` when the ablation does not raise the loss.

    Examples:
        >>> recovered(clean=2.0, ablated=4.0, kept=3.0)
        0.5
        >>> recovered(clean=2.0, ablated=1.0, kept=1.0) is None
        True
    """
    rise = ablated - clean
    return None if rise <= 0 else (ablated - kept) / rise


def layer_row(  # long-function: one row records the verified, random and simulated shares
    runner, fit, test, layer: int, verified: set, clean: float, batch: int, seed: int,
    draws: int = 5, ablation: str = "mean", simulated=None,
):  # fmt: skip
    """Measure one layer: ablated, kept-VERIFIED and kept-random losses, and shares.

    The random baseline is the mean over ``draws`` random sets of poles. ``ablation`` is
    ``"mean"`` or ``"resample"`` (module docstring). When ``simulated`` is given, the row also
    has the loss and share with each VERIFIED pole at its simulated value
    (``coverage_simulation.py``). ``simulated`` is a ``[windows, tokens, width]`` tensor over
    ``test``, or a mapping from an arm name to such a tensor. The arm ``"simulated"`` writes
    unsuffixed fields; other arm names add the suffix ``_<name>``.

    Args:
        runner: Model hook runner for activations and forward passes.
        fit: Fit-split token windows used to estimate ablation baselines.
        test: Test-split token windows used to evaluate next-token loss.
        layer: Zero-based MLP layer index to measure.
        verified: VERIFIED poles in ``layer`` as ``{(neuron_idx, pole)}``.
        clean: Unablated mean next-token loss over ``test``.
        batch: Number of windows per forward pass.
        seed: Base random seed for resample draws and random-pole baselines.
        draws: Number of random-pole baseline draws to average.
        ablation: Ablation method, ``"mean"`` or ``"resample"``.
        simulated: Optional ``[windows, tokens, width]`` simulated activations over ``test``,
            or a mapping from an arm name to such a tensor.

    Returns:
        The row: the losses and the recovered shares by name.

    Raises:
        ValueError: ``ablation`` is not a known method.
    """
    width = runner.mlp_width(layer)
    if ablation == "mean":
        means = pole_means(runner, fit, layer, batch)

        def ablate(keep: set):
            """Return a mean-ablation intervention that keeps ``keep``."""
            return keep_poles(means, keep, width)
    elif ablation == "resample":
        rows = fit_rows(runner, fit, layer, batch)

        def ablate(keep: set):
            """Return a resample-ablation intervention that keeps ``keep``."""
            return resample_poles(rows, keep, width, seed + layer)
    else:
        raise ValueError(f"unknown ablation {ablation!r}: use 'mean' or 'resample'")
    ablated = mean_loss(runner, test, batch, {layer: ablate(set())})
    row = {"layer": layer, "width": width, "verified_poles": len(verified),
           "ablation": ablation, "loss_clean": clean, "loss_ablated": ablated}  # fmt: skip
    if verified:
        kept = mean_loss(runner, test, batch, {layer: ablate(verified)})
        shares = []
        for d in range(draws):
            rand = random_poles(verified, width, seed + 1000 * layer + d)
            loss = mean_loss(runner, test, batch, {layer: ablate(rand)})
            shares.append(recovered(clean, ablated, loss))
        valid = [x for x in shares if x is not None]
        row |= {"loss_kept_verified": kept, "recovered": recovered(clean, ablated, kept),
                "recovered_random": sum(valid) / len(valid) if valid else None,
                "recovered_random_draws": shares}  # fmt: skip
        if simulated is not None:
            from openinterpretability.coverage_simulation import with_simulated

            arms = simulated if isinstance(simulated, dict) else {"simulated": simulated}
            for arm, tensor in arms.items():
                sim = mean_loss(runner, test, batch, {layer: with_simulated(
                    ablate(verified), tensor, verified, width)})  # fmt: skip
                suffix = "" if arm == "simulated" else f"_{arm}"
                row |= {f"loss_kept_simulated{suffix}": sim,
                        f"recovered_simulated{suffix}": recovered(clean, ablated, sim)}  # fmt: skip
    return row
