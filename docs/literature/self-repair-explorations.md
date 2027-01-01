# Explorations of Self-Repair in Language Models

**Citation.** Cody Rushing (University of Texas at Austin) and Neel Nanda (no affiliation given). "Explorations of Self-Repair in Language Models". [arXiv:2402.15390](https://arxiv.org/abs/2402.15390), version 1 of 23 February 2024, revised as version 2 on 26 May 2024. The arXiv comment says "ICML 2024". Code is at [github.com/starship006/backup_research](https://github.com/starship006/backup_research). Parts of the work were supported by the MATS program and the Long Term Future Fund, with compute from the Center for AI Safety.

**Mismatch.** Figure 5's caption names head L11H0 of Pythia-160M, while the text that cites it names L11H10.

**Status.** Used. The `activation-patching-practice` skill cites it: freezing later MLPs leaves attention heads and the final norm free to compensate. The causal harness freezes later MLP outputs (`freeze_downstream` in `harness/patching/patcher.py` and `harness/patching/causal.py`).

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 2. It downloaded both and converted them to plain text. It read the abstract and Sections 1 to 7 in the source's own words. It read the appendices only by their headings. The figures are images and were not seen, so no value here comes from a plot.

## Summary

**Claim.** When one attention head is ablated, later components change their direct effects to make up for it, across the whole pretraining distribution. This self-repair is imperfect on average and noisy from token to token. Two of its mechanisms are the final LayerNorm's scale and a sparse set of MLP neurons that stop erasing.

**Method.**

- **Models and data.** Pythia (160M, 410M, 1B), GPT-2 Small and Medium, and Llama-7B, on The Pile. Experiments use 1 million tokens for Pythia and GPT-2, and fewer for the others.
- **Ablation.** Resample ablation of one head, with its output from other Pile tokens. Zero and mean ablation are compared for one head.
- **Direct effect.** A component's output dotted with the answer token's unembedding, with the final norm held at its clean scale and logits centred.
- **Self-repair.** Δlogit − ΔDE(head): the change in the answer token's logit minus the change in the head's own direct effect.
- **Token filter.** Most results keep each head's top 2% of tokens by direct effect.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Many heads, several model families (Sections 2.2, 2.3) | Later-layer heads are self-repaired, but not in full, and the amount "varies significantly across different prompts", sometimes overcorrecting |
| Pythia-1B, last layer (Section 2.2) | Heads of the last layer are self-repaired too, with no attention or MLP after them |
| Final LayerNorm, across layers (Section 3.2) | Explains "around 30% of the direct effect of a head on average", with each token's share capped to 0–100% |
| Pythia-160M L11H2, top 2% of tokens (Section 3.2) | The clean scale is larger than the ablated scale on 90.66% of tokens for resample ablation, 98.75% for mean and 100% for zero |
| Zero ablation (Section 3.2) | Can raise the logit even when the ablated head's direct effect is positive |
| Llama-7B L30H8 (Section 4.2) | The top self-repairing neuron repairs 10% of the head's direct effect in over 40% of instances |
| Pythia-160M L10H11, last MLP (Section 4.2.2) | No neuron is among the top 10 repairing neurons on more than 16% of tokens |
| Last MLP layer, same heads (Section 4.2.1) | The authors "suspect" that about 60% of neurons change negligibly and about 40% change in small amounts that cancel |

## Where the claims go beyond the evidence

- **Direct effects only.** The authors call this "a strong limitation": self-repair of other roles of a head is not measured.
- **A filter chosen on the measure.** The top 2% of tokens are chosen by the head's own direct effect. That fits the question, but the averages describe those tokens, not the distribution.
- **Hand-picked examples.** Several heads are "handpicked" or "selected as it shows our point well". The 30% LayerNorm share is a capped average that the authors call "directional", not precise.
- **No intervals.** No result has an interval, a seed count or a test.
- **The authors flag the speculation.** The iterative inference hypothesis is offered as "speculative", and the authors also list evidence against it.

## Use in this repo

- **Frozen later MLPs block the erasure part, not the rest.** `freeze_downstream=True` pins every later MLP's output when the harness patches a unit (`harness/patching/patcher.py`). That stops the anti-erasure neurons of Section 4. It doesn't stop later attention heads, and it doesn't hold the final norm's scale. Section 3 puts about 30% of a head's direct effect on that scale. Our reading: a patched pole's effect still contains norm-driven repair. #5654 already rewords what the freeze blocks. This page adds the final norm to that list on the issue.
- **The paper studies heads, and the registry mostly studies neurons.** The ablated units are heads, so the shares don't transfer to a pole as they stand. The norm argument does carry over: any patch that lowers the residual norm along the answer raises the remaining logits. The causal targets use a centred logit or the next-token KL (`harness/patching/causal.py`), and neither holds the final norm's scale at its clean value.
- **Anti-erasure neurons are registry-sized units.** Section 4 finds sparse last-layer neurons whose erasure weakens when a head upstream is ablated. Which neurons do it changes from token to token. Our reading: a late suppression-like pole could show this context-dependent repair. [`universal-neurons.md`](universal-neurons.md) and the `neuron-family-triage` skill describe the suppression family.
- **Zero ablation is the worst case here.** The paper's norm effect is largest for zero ablation. The repo's causal metrics patch a realised value from the minimal pair, and pole effects use mean ablation (`pole_effects.py`). Neither uses zero.
- **No new issue.** #5654 holds the work.
- **Related pages.** [`hydra-effect.md`](hydra-effect.md) reviews the layer-level study this paper extends. [`copy-suppression-head.md`](copy-suppression-head.md) reviews a head that does a similar erasure.
