---
name: activation-patching-practice
description: Design and interpret causal tests of a neuron pole with activation patching, resample ablation and attribution patching. Covers metric choice, corruption choice, self-repair and AtP failure modes. Use when computing or questioning sufficiency/necessity scores, when choosing a patching metric, or when using attribution patching to select neurons.
---

# Activation patching in practice

## Papers

- Meng, Bau, Andonian & Belinkov, 2022, *Locating and Editing Factual Associations in GPT* (ROME), arXiv:2202.05262. Causal tracing: corrupt the input, then restore single activations.
- Zhang & Nanda, 2023, *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*, arXiv:2309.16042. Prefer **logit difference** over probability, and **symmetric token replacement** (minimal pairs) over Gaussian-noise corruption.
- Heimersheim & Nanda, 2024, *How to use and interpret activation patching*, arXiv:2404.15255. Denoising (clean→corrupted) tests sufficiency and noising (corrupted→clean) tests necessity. They answer different questions.
- McGrath et al., 2023, *The Hydra Effect: Emergent Self-repair in Language Model Computations*, arXiv:2307.15771.
- Rushing & Nanda, 2024, *Explorations of Self-Repair in Language Models*, arXiv:2402.15390 (ICML 2024). Self-repair is partial and noisy per prompt. Mechanisms include final-LayerNorm rescaling and sparse "anti-erasure" neurons.
- Kadu, Kalyanasundaram & Krishnan, 2026, *What Can Activation Patching Actually Establish? Reachable-State Geometry and the Limits of Mechanistic Evidence*, arXiv:2611.39166. A single-unit patch gives the unit's effect with the other units as they are. It does not show that the effect stays the same when another unit changes. The four-point contrast T = Y(both) − Y(A) − Y(B) + Y(clean), in centred logits, does: it is zero when the two effects add. Check it against a floor from another batch composition.
- Syed, Rager & Conmy, 2023, *Attribution Patching Outperforms Automated Circuit Discovery*, arXiv:2310.10348.
- Kramár, Lieberum, Shah & Nanda, 2024, *AtP\*: An efficient and scalable method for localizing LLM behaviour to components*, arXiv:2403.00745. Documents attribution-patching failure modes (attention saturation, cancellation) and changes that solve them.

## openinterpretability primitives

```python
from openinterpretability.harness.patching.patcher import (
    ActivationPatcher,
    logit_diff_metric,
    token_logit_metric,
)
from openinterpretability.harness.patching.attribution import (
    attribution_patching,
    top_attributed_neurons,
)

p = ActivationPatcher(runner)
metric = logit_diff_metric(correct_id, incorrect_id)  # prefer this over a single logit
suff = p.denoise(clean, corrupted, ident, metric=metric, freeze_downstream=True).recovery
nec = p.noise(clean, corrupted, ident, metric=metric, freeze_downstream=True).recovery
```

## Choosing the metric (the current weak point)

Up to protocol 0.4 the causal metrics used the top-1 next-token logit. They divided by the whole clean/corrupted gap, so they read ≈ 0 for every neuron. Since 0.5, `causal_metrics` in `agents/reviewer.py` scores claimed tokens (lookahead claims) or next-token KL. It ranks the pole against same-layer neurons whose strength changes as much between the pair (`ActivationPatcher.patch_many`). Ranking against random neurons instead reads ≈ 1, because minimal pairs are built to change the audited neuron. Candidate targets, in order of preference:

1. **Logit difference between the claimed tokens** (for lookahead neurons, the `target_upcoming_tokens` against a plausible alternative).
2. **Projection of the residual stream onto the neuron's output direction at a downstream reader** (for retrospective neurons whose effect is indirect).
3. **Output entropy or KL to the unigram distribution** (entropy and token-frequency neurons, see `neuron-family-triage`).

Gating on a new metric is a protocol change: bump `PROTOCOL_VERSION` and update `docs/PROTOCOL.md`.

## Corruption

- Use **minimal pairs** (the submission's counterfactuals) of equal token length so `positions="all"` works. When lengths differ, `positions="last"` patches only the final position, which under-states effects at earlier positions.
- Avoid Gaussian-noise corruption: it pushes activations off-distribution (Zhang & Nanda).
- For resample ablation, average over several sources (`resample_ablation`) instead of zeroing. Zero is off-distribution for neurons with a non-zero baseline.

## Self-repair

`freeze_downstream=True` pins later *MLP outputs*, but attention heads and the final norm can still compensate (Rushing & Nanda). Report both frozen and unfrozen effects. A large gap is evidence that later MLPs couple to this neuron, not that they run a reactive self-repair. On a dose ladder out to λ = 2 (`docs/analyses/dose-ladder.md`), the frozen/unfrozen gap grows linearly with dose (held-out R² ≈ 1). It appears at the same relative size on matched null units, matching Ahmad et al.'s linear counterweight coupling.

## Sufficient but not necessary

A fact can be stored more than once. In Pearce and Batson (2026, `docs/literature/birthday-neurons.md`), one neuron restores the birth year of 54% of very famous people after nine layers of neurons are zeroed. But removing that neuron from the intact model changes the year for 1% of them. So report both scores, and don't read a low necessity as "this unit plays no part". Don't read a high sufficiency as "the answer is stored here" either. That score also depends on the ablation: with the other neurons patched in from a real person, the 54% falls to 1%.

## Two units together

`joint_ablation` stores the redundancy ratio, (KL both − KL partners) / KL alone. KL is about quadratic in a small logit change. So two effects that only add move the ratio away from 1 when they point the same way or opposite ways. Don't read a ratio above 1 as masking, or a ratio near 0 as a shared pathway. Measure the four-point contrast in logits (`scripts/joint_ablation_contrast.py`, `docs/analyses/joint-ablation-contrast.md`).

## Attribution patching for selection

`attribution_patching(runner, clean, corrupted, layers, metric=..., pole=...)` gives a first-order effect for every neuron in one backward pass. Use it to *select* candidates (`provenance.selection = "attribution"`), then check with exact patching. AtP\* (`docs/literature/atp-star.md`) advises four things. Check candidates with exact patching, in order of |estimate|, as far down the list as the use needs. Take the absolute value of each prompt pair's estimate before averaging over pairs (its Equation 5). Then effects of opposite sign on different pairs don't cancel. Use GradDrop for single prompt pairs. For neurons on a distribution, use plain AtP. Bound the missed effects with its subsampling diagnostic when false negatives matter. The repo's own rule, not the paper's: distrust neurons whose attribution sign flips between pole-split and unsplit runs. The repo sums signed scores over prompts before it ranks (`harness/patching/circuit_measures.py`, `attribution`), so check a ranking against the per-pair absolute one (`docs/analyses/sva-circuit.md`). `tests/test_patcher.py` checks that the two agree exactly at the final layer.

A ranking that uses the answer can pick units that only happen to push the right way. In the same post, 9 neurons ranked by their push on the right year recover half of the obscure people. But 15 of a stranger's neurons, ranked the same way, do it too. Random units don't show this, because nothing selected them on the answer. So give a set chosen by attribution a control with the same selection. Use another prompt's activations, or a wrong answer as the target (#15133).
