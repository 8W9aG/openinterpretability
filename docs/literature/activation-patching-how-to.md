# How to use and interpret activation patching

**Citation.** Stefan Heimersheim and Neel Nanda. "How to use and interpret activation patching". [arXiv:2404.15255](https://arxiv.org/abs/2404.15255), version 1 of 23 April 2024, the only version. The arXiv comment says "A tutorial on activation patching. 13 pages, 2 figures". Preprint, no venue given. The text gives no affiliations, code, data or funding.

**Mismatch.** Section 2.4 has a slip in its OR-gate case. The noising bullet ends "only denoising C restores the output" and "Denoising found only one of the circuit components". The argument needs "noising" in both places. The paper's own summary gets the point right.

**Status.** Used. The `activation-patching-practice` skill cites it for the rule that denoising tests sufficiency and noising tests necessity. `openinterpretability/harness/patching/patcher.py` and `harness/patching/causal.py` measure the two directions under those names.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 1. It downloaded both and converted them to plain text, so the whole text was read in the source's own words. That covers Sections 1 to 5, the tables and the references. The two figures are images and were not seen, so no value on this page is read off a plot.

## Summary

**Claim.** Activation patching has two directions that answer different questions. Denoising (clean → corrupted) shows what is sufficient to restore a behaviour, and noising (corrupted → clean) shows what is necessary. The choice of corrupted prompt and of metric can change what a result means.

**Method.** A tutorial from the authors' experience, with no experiments of its own. It works through hypothetical AND and OR circuits, a made-up "Nobel Peace Prize" circuit, and a table of corruptions for the IOI sentence. One figure compares metrics on GPT-2 medium.

**Findings, as the source reports them.** The paper reports advice, not measurements.

| Setting | What the source says |
| --- | --- |
| AND circuit, C = A AND B (Section 2.4) | Denoising A or B alone does nothing, so denoising finds only C. Noising finds all three. |
| OR circuit, C = A OR B (Section 2.4) | Denoising finds all three. Noising A or B alone does nothing. |
| Denoising a later component (Section 3.1) | A patch at layer N has seen clean inputs from layers 0 to N−1, so earlier parts of the circuit can stay hidden |
| Backup components (Section 3.2) | Backup is "lossy". The Hydra effect paper found compensation of 0.7×X for an effect of X, so "even 0.3*X" usually stays visible. |
| Negative components (Section 3.2) | They make a partial circuit look complete. The authors call this "an unsolved problem". |
| Metrics (Section 4) | Where metrics disagree, "we personally trust logit difference (or equivalently logprob difference) the most" |
| Probability (Section 4.2) | A +2 change in a logit "can create a 1 or 40 percentage point probability increase", by the baseline |
| Logit difference (Section 4.2) | A false positive is possible: damage that pushes the corrupted run towards uniform lowers the wrong answer and raises the difference |
| Gaussian-noise corruption (Section 2.5) | "has not been used much recently", because the corruption "can sometimes be ineffective" |

## Where the claims go beyond the evidence

- **No experiments.** Each rule comes from hypothetical circuits or from the authors' practice. The paper doesn't measure how often AND or OR structure misleads a sweep in a real model.
- **One figure for the metrics.** The comparison of logit difference, log-probability, probability and rank rests on one patching sweep on GPT-2 medium. The text doesn't name its task or prompt count.
- **Logit difference is a preference.** The authors say "we personally trust" it. They list its own false positive, and give no test that it misleads less often than log-probability.
- **The authors name the limits.** They say patching "does not make statements for model behaviour outside these specific distributions". They also say that negative components are unsolved.

## Use in this repo

- **The harness uses the paper's names, in the paper's directions.** `ActivationPatcher.denoise` patches clean into corrupted and calls its recovery sufficiency. `noise` patches corrupted into clean and calls its recovery necessity (`harness/patching/patcher.py`). `causal_metrics` in `harness/patching/causal.py` runs both on each minimal pair. `docs/PROTOCOL.md` (*Causal metrics*) states the same mapping.
- **The AND case explains low single-neuron sufficiency.** Denoising one neuron of an AND circuit restores nothing, though the neuron is needed. Our reading: a pole's sufficiency score can be low for that reason alone. The scores rank the pole against same-layer neurons that change as much between the pair (`causal.py`), and that comparison doesn't remove the AND effect. The scores are recorded, not gated, so no verdict depends on them.
- **The OR case explains low necessity under backup.** Noising one of two redundant neurons does little. The [Hydra effect](hydra-effect.md) and [self-repair](self-repair-explorations.md) pages review where such backup comes from. `freeze_downstream=True` freezes later MLP outputs, which blocks only part of it (#5654).
- **The repo's targets differ from the paper's favourite.** The causal metrics score the claimed tokens' mean logit minus the vocabulary mean, or the next-token KL (`causal.py`). They don't score a two-answer logit difference, because a neuron claim seldom names a wrong answer. The paper's notes support both choices. A logit with mean zero "can help" against components that raise every logit. KL "is a good metric" when the whole output matters.
- **The circuit rule uses the paper's preferred metric.** Circuit experiments score logit(clean target) − logit(corrupted target) (`docs/PROTOCOL.md` §4, *Circuits*). The paper's false positive applies: damage that flattens the output can raise the difference. The rule compares the members with random member sets, which carry the same risk, so the null absorbs part of it.
- **No follow-up issue.** The skill's summary matches the paper.
- **Related pages.** [`activation-patching-best-practices.md`](activation-patching-best-practices.md) has the experiments behind the metric advice. [`ioi-circuit.md`](ioi-circuit.md) reviews the IOI circuit, the paper's running example.
