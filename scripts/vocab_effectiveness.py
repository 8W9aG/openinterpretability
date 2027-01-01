"""Rank a pole's output tokens by effectiveness and helpfulness, against the logit lens (#8927).

Each record's vocabulary lens lists a pole's top tokens by a raw direct weight. Here that
weight is ``w_j = W_U[j] · (γ ⊙ centre(w_out))``, centred over the vocabulary. Turner, Wu
and Batson (2026) show that the largest raw weight can be interference. They score a
weight to logit ``j`` in two ways:

* effectiveness: ``½ w_j² E[s² p_j (1 − p_j)]``. This is a second-order estimate of the KL
  change when the weight is removed.
* helpfulness: ``E[log(1 − p_j (1 − e^{−s w_j})) + s w_j 1{j = t}]``. This is the exact
  loss change when the weight is removed. ``t`` is the next token.

``s`` is the pole's strength. With a final norm, the direct path is linear only when the
norm's scale stays frozen, as in direct logit attribution. So ``s`` here is the strength
over the final norm's scale ``σ`` at the same position, from the clean pass.

One clean pass over a corpus sample gives the statistics of each sampled VERIFIED pole.
The references read the whole model. One ablates the pole on the corpus, where it is
active. The other clamps the pole to ``max_activation`` on the steering prompts. Each
reference is the mean change per token, in log-probability and in probability. Each
ranking is compared with each reference on the tokens that the pole promotes
(``w_j > 0``). The measures are top-10 overlap and Spearman's rho. The null shuffles the per-token
statistic of effectiveness across tokens. The frequency baseline ranks tokens by their
mean output probability on the corpus sample. It knows nothing of the pole.

    uv run python scripts/vocab_effectiveness.py --device cuda \\
        --out docs/analyses/vocab-effectiveness.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vocab_effectiveness_stats import (  # noqa: E402, F401  (a sibling script; re-exported for the tests)
    BOOT,
    DEPTHS,
    NULL_DRAWS,
    PER_MODEL,
    RANKINGS,
    REFERENCES,
    SEED,
    TOP,
    accumulate,
    bootstrap,
    changes,
    compare,
    depth_band,
    overlap,
    scores,
    spearman,
    summary_rows,
)

from openinterpretability.harness.hook_helpers import isolate_pole, pole_strength  # noqa: E402
from openinterpretability.harness.patching.steering import PROMPTS  # noqa: E402

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")


def direct_weights(runner, layer: int, neuron_idx: int, pole: str) -> torch.Tensor:
    """``[vocab]``: the pole's direct weight to each logit through the final norm's gain.

    The norm's centring (for LayerNorm) and gain apply. Its scale ``σ`` is left out here,
    because it changes with the position. The weights are centred over the vocabulary.
    Softmax ignores a shift common to every logit. On pythia-70m, such a shift puts almost
    every token on one side of zero. The lens's z-scores are centred the same way.

    Args:
        runner: The model runner.
        layer: The pole's layer.
        neuron_idx: The pole's neuron.
        pole: ``"positive"`` or ``"negative"``. A negative pole's weight has the opposite sign.
    """
    direction = runner.neuron_output_direction(layer, neuron_idx).float()
    if pole == "negative":
        direction = -direction
    norm = runner.final_norm()
    if isinstance(norm, nn.LayerNorm):
        direction = direction - direction.mean()
    gain = getattr(norm, "weight", None)
    if gain is not None:
        direction = direction * gain.detach().float()
    unembed = runner.model.get_output_embeddings().weight.detach().float()
    weights = unembed @ direction.to(unembed.device)
    return weights - weights.mean()


def norm_scale(norm: nn.Module | None, x: torch.Tensor) -> torch.Tensor:
    """``[..., ]``: the final norm's scale ``σ`` at each position of its input ``x``.

    Args:
        norm: The final norm: a LayerNorm (standard deviation), an RMS norm (root mean
            square), or ``None`` (scale 1).
        x: The norm's input ``[..., d]``.

    Examples:
        >>> x = torch.tensor([[3.0, 4.0]])
        >>> norm_scale(None, x).tolist()
        [1.0]
        >>> round(float(norm_scale(nn.LayerNorm(2, eps=0.0), x)), 4)
        0.5
    """
    x = x.float()
    if norm is None:
        return torch.ones(x.shape[:-1], device=x.device)
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-5)))
    if isinstance(norm, nn.LayerNorm):
        return (x.var(-1, unbiased=False) + eps).sqrt()
    return (x.pow(2).mean(-1) + eps).sqrt()


@torch.no_grad()
def clean_pass(
    runner, ids: torch.Tensor, layers: list[int]
) -> tuple[torch.Tensor, dict[int, torch.Tensor], torch.Tensor]:
    """Run ``ids`` once, and read the logits, the MLP activations and the final residual.

    Args:
        runner: The model runner.
        ids: Token ids ``[b, tokens]`` on the runner's device.
        layers: The layers whose MLP activations to keep.

    Returns:
        The logits, ``{layer: [b, tokens, width]}``, and the final norm's input ``[b, tokens, d]``.
    """
    cache: dict[int, torch.Tensor] = {}
    final: list[torch.Tensor] = []

    def recorder(layer: int):
        """A hook that keeps ``layer``'s activations in ``cache`` and changes nothing.

        Args:
            layer: The layer that the hook reads.
        """
        return lambda act: cache.__setitem__(layer, act.detach())

    module = runner.final_norm() or runner.model.get_output_embeddings()
    handle = module.register_forward_pre_hook(lambda _m, args: final.append(args[0].detach()))
    try:
        with runner.hooks({layer: recorder(layer) for layer in layers}):
            logits = runner.forward({"input_ids": ids})
    finally:
        # Remove the hook even when the pass fails, so that no later pass reads into ``final``.
        handle.remove()
    return logits, cache, final[-1]


@torch.no_grad()
def ablation_change(runner, ids: torch.Tensor, ident, logp: torch.Tensor, live: torch.Tensor):
    """``{"logp", "prob"}``: the summed change per token when the pole is ablated.

    Only the ``live`` positions count.

    Args:
        runner: The model runner.
        ids: The window's token ids ``[b, tokens]``.
        ident: The pole's identifier.
        logp: ``[n, vocab]`` the clean log-probabilities at the read positions.
        live: ``[n]`` the read positions where the pole is active.
    """

    def ablate(a, idx=ident.neuron_idx, pole=ident.pole):
        """A hook that removes the pole from neuron ``idx``.

        Args:
            a: The layer's MLP activations.
            idx: The neuron.
            pole: The pole that is removed.
        """
        a = a.clone()
        a[..., idx] = a[..., idx] - isolate_pole(a[..., idx], pole)
        return a

    with runner.hooks({ident.layer: ablate}):
        ablated = runner.forward({"input_ids": ids})[:, 1:-1].float().log_softmax(-1)
    return changes(logp[live], ablated.flatten(0, 1)[live])


@torch.no_grad()
def corpus_pass(runner, idents: list, weights: list[torch.Tensor], batches: list[torch.Tensor]):
    """Read the corpus sample once for every pole of one model.

    Args:
        runner: The model runner.
        idents: The poles' identifiers.
        weights: Each pole's direct weights.
        batches: Token-id windows ``[b, tokens]`` of the corpus sample.

    Returns:
        Each pole's :func:`accumulate` sums, its summed ablation changes, and its count of
        active positions; then each token's mean output probability.
    """
    layers = sorted({i.layer for i in idents})
    stats: list[dict] = [{} for _ in idents]
    ablation: list[dict[str, torch.Tensor]] = [{} for _ in idents]
    active = [0 for _ in idents]
    frequency, positions = torch.zeros(weights[0].shape, dtype=torch.float64), 0
    for batch in batches:
        ids = batch.to(runner.device)
        logits, cache, final = clean_pass(runner, ids, layers)
        # Each window's first token is left out, and the last has no next token.
        logp = logits[:, 1:-1].float().log_softmax(-1).flatten(0, 1)
        probs, targets = logp.exp(), ids[:, 2:].flatten()
        scale = norm_scale(runner.final_norm(), final[:, 1:-1]).flatten()
        frequency += probs.sum(0).double().cpu()
        positions += len(probs)
        for n, ident in enumerate(idents):
            act = cache[ident.layer][:, 1:-1, ident.neuron_idx].float().flatten()
            strength = pole_strength(act, ident.pole)
            accumulate(stats[n], strength, scale, probs, targets, weights[n])
            live = strength > 0
            if not live.any():
                continue
            for kind, change in ablation_change(runner, ids, ident, logp, live).items():
                ablation[n][kind] = ablation[n].get(kind, 0) + change
            active[n] += int(live.sum())
    return stats, ablation, active, frequency / max(positions, 1)


def pole_row(runner, ident, weights: torch.Tensor, stats: dict, refs: dict,
             frequency: torch.Tensor) -> dict:  # fmt: skip
    """One pole's row: each ranking compared with each reference, and the top-10 tokens.

    Args:
        runner: The model runner.
        ident: The pole's identifier.
        weights: The pole's direct weights.
        stats: The pole's :func:`accumulate` sums.
        refs: ``{reference: [vocab]}`` the mean change per token of each reference.
        frequency: Each token's mean output probability on the corpus sample.
    """
    tok = runner.tokenizer
    ranking = scores(weights, stats)
    ranking["fisher_mean"] = stats["fisher"].double() / max(stats["positions"], 1)
    ranking["frequency"] = frequency
    promoted = ranking["raw"] > 0

    def words(score: torch.Tensor, only_promoted: bool = True) -> list[str]:
        """The top tokens by ``score``, as text.

        Args:
            score: ``[vocab]`` a score per token.
            only_promoted: Whether only the tokens that the pole promotes count.
        """
        if only_promoted:
            score = torch.where(promoted, score, torch.tensor(-torch.inf, dtype=score.dtype))
        return [tok.decode([i]) for i in score.topk(TOP).indices.tolist()]

    eff = ranking["effectiveness"]
    raw_top = ranking["raw"].topk(TOP).indices
    return {
        "table": "pole", "slug": ident.slug, "model": ident.model_name,
        "layer": ident.layer, "pole": ident.pole,
        "depth": round(ident.layer / max(runner.n_layers - 1, 1), 4),
        "positions": stats["positions"], "compare": compare(ranking, refs),
        "top": {"raw": words(ranking["raw"]), "effectiveness": words(eff),
                "helpfulness": words(ranking["helpfulness"]),
                **{f"ref_{k}": words(v, only_promoted=False) for k, v in refs.items()}},
        # The post's " utions " case: a raw top-10 token whose effectiveness is
        # at least 1,000 times below the pole's most effective weight.
        "raw_top_ineffective": int((eff[raw_top] < eff.max() / 1000).sum()),
        "raw_top_harmful": int((ranking["helpfulness"][raw_top] < 0).sum()),
    }  # fmt: skip


@torch.no_grad()
def model_poles(runner, records: list, batches: list[torch.Tensor]) -> list[dict]:
    """Score and compare every sampled pole of one model.

    Args:
        runner: The model runner.
        records: The sampled VERIFIED records of this model.
        batches: Token-id windows ``[b, tokens]`` of the corpus sample.

    Returns:
        One row per pole.
    """
    idents = [r.submission.identifier for r in records]
    weights = [direct_weights(runner, i.layer, i.neuron_idx, i.pole) for i in idents]
    stats, ablation, active, frequency = corpus_pass(runner, idents, weights, batches)
    encoded = [runner.tokenizer.encode(p) for p in PROMPTS]
    rows = []
    for n, (record, ident) in enumerate(zip(records, idents, strict=True)):
        clamp = clamp_change(runner, encoded, ident, record.submission.max_activation)
        refs = {f"clamp_{kind}": change for kind, change in clamp.items()}
        # A pole that never fired on the corpus sample has no ablation references.
        if active[n]:
            refs |= {f"ablation_{kind}": v / active[n] for kind, v in ablation[n].items()}
        row = pole_row(runner, ident, weights[n], stats[n], refs, frequency)
        rows.append({**row, "active_positions": active[n]})
    return rows


@torch.no_grad()
def clamp_change(
    runner, encoded: list[list[int]], ident, max_activation: float
) -> dict[str, torch.Tensor]:
    """``{"logp", "prob"}``: the mean change per token when the pole is clamped at ×1.

    The clamp sets the neuron to its signed ``max_activation`` at every position of each
    steering prompt. The change is against the baseline, averaged over every position.

    Args:
        runner: The model runner.
        encoded: The steering prompts' token ids.
        ident: The pole's identifier.
        max_activation: The pole's top activation in its scan.
    """
    value = max_activation if ident.pole == "positive" else -max_activation
    total: dict[str, torch.Tensor] = {}
    count = 0
    for ids in encoded:
        x = {"input_ids": torch.tensor([ids], device=runner.device)}
        base = runner.forward(x)[0].float().log_softmax(-1)

        def clamp(a, idx=ident.neuron_idx):
            a = a.clone()
            a[..., idx] = value
            return a

        with runner.hooks({ident.layer: clamp}):
            steered = runner.forward(x)[0].float().log_softmax(-1)
        for kind, change in changes(steered, base).items():
            total[kind] = total.get(kind, 0) + change
        count += len(ids)
    return {kind: v / count for kind, v in total.items()}


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option(
    "--model",
    "models",
    multiple=True,
    help=f"A model to sample. Default: {', '.join(MODELS)}, or none with --rows.",
)
@click.option(
    "--rows",
    "earlier",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="An earlier output whose pole rows join the summaries.",
)
@click.option("--per-model", default=PER_MODEL, show_default=True)
@click.option("--memory", default="auto", show_default=True,
              type=click.Choice(["auto", "normal", "stream"]))  # fmt: skip
def main(
    wiki_dir: Path, out: Path, device: str, models: tuple[str, ...], earlier: tuple[Path, ...],
    per_model: int, memory: str,
) -> None:  # fmt: skip
    """Score a seeded sample of VERIFIED poles of each model, and write the rows.

    \f
    Args:
        wiki_dir: The registry.
        out: Where to write the rows.
        device: The torch device.
        models: The models to sample.
        earlier: Earlier outputs, so that a run can be split by model and device.
        per_model: The most poles sampled from each model.
        memory: The model loading mode, as ``--memory`` elsewhere.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.runtime import memory as memory_mode
    from openinterpretability.interference.keep import sample_windows, verified_records

    memory_mode.request(memory)
    models = models or (() if earlier else MODELS)
    poles = [row for path in earlier for line in path.read_text().splitlines()
             if (row := json.loads(line))["table"] == "pole"]  # fmt: skip
    for model in models:
        records = sorted(verified_records(wiki_dir, model),
                         key=lambda r: r.submission.identifier.slug)  # fmt: skip
        records = [r for r in records if r.submission.max_activation]
        sample = random.Random(SEED).sample(records, min(per_model, len(records)))
        runner = _load_runner(model, device, "float32", None)
        # One window per pass: a batch of Qwen2.5's 151,936-token logits fills the GPU.
        batches = [w[None] for b in sample_windows(runner.tokenizer) for w in b]
        poles += model_poles(runner, sample, batches)
        click.echo(f"{model}: {len(sample)} of {len(records)} VERIFIED poles", err=True)
        del runner
    for p in poles:
        p["band"] = depth_band(p["depth"])
    rows = summary_rows(poles, model="all", band="all")
    for model in dict.fromkeys(p["model"] for p in poles):
        mine = [p for p in poles if p["model"] == model]
        rows += summary_rows(mine, model=model, band="all")
    for *_, band in DEPTHS:
        rows += summary_rows([p for p in poles if p["band"] == band], model="all", band=band)
    out.write_text("".join(json.dumps(r) + "\n" for r in [*rows, *poles]))


if __name__ == "__main__":  # pragma: no cover
    main()
