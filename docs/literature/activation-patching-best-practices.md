# Towards Best Practices of Activation Patching in Language Models: Metrics and Methods

**Citation.** Fred Zhang (UC Berkeley, "Work done while interning at Google") and Neel Nanda (independent). "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods". [arXiv:2309.16042](https://arxiv.org/abs/2309.16042), version 1 of 27 September 2023, revised as version 2 on 17 January 2024. The arXiv comment says "27 pages. ICLR 2024". The paper links no code of its own and states no funding.

**Mismatch.** None in the citation. Section 3.1 says "In footnote 2, we plot the patching effects", where the plots are in Figure 2. The footnote is about the first three layers.

**Status.** Used. The `activation-patching-practice` skill cites it for two rules: prefer logit difference to probability, and prefer symmetric token replacement to Gaussian noise. The causal metrics patch between minimal pairs, which is that replacement.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 2. It downloaded both and converted them to plain text. It read the abstract, Sections 1 to 6 and Section 8 in the source's own words. It read Section 7 and the appendices only by their headings. The figures are images and were not seen, so no value here comes from a plot.

## Summary

**Claim.** The details of activation patching change its results. Gaussian-noise corruption (GN) and symmetric token replacement (STR) find different components. So do probability and logit difference. The authors recommend STR and logit difference.

**Method.**

- **Models and tasks.** Factual recall in GPT-2 XL, on PairedFacts, 145 prompt pairs from the dataset of Meng et al. (2022). IOI circuit discovery in GPT-2 small, over 500 prompts. Appendices add arithmetic in GPT-J, Python docstrings and greater-than.
- **Corruptions.** GN adds noise with 3 times the standard deviation of the token embeddings to the key tokens. STR swaps them for similar tokens, keeping the sequence length.
- **Metrics.** Probability of the answer, logit difference between the two answers normalised by the clean–corrupted gap, and KL divergence from the clean output.
- **Units.** For factual recall, MLPs at the last subject token, in windows of 5 adjacent layers. For IOI, each attention head's output at all positions. A head is "detected" if its effect is 2 standard deviations from the mean effect.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| GPT-2 XL factual recall, peak MLP effect (Section 3.1) | GN's peak is "2×–5× higher than STR" across window sizes. GN doesn't always give sharper peaks: STR does on some GPT-J arithmetic. |
| IOI heads, any fixed metric (Table 1) | STR and GN detect different sets of heads. Every detection is in the circuit of Wang et al., but the sets are "far from complete". |
| IOI under GN (Section 3.2) | Head 0.10, which helps the task, is detected as harmful. STR shows no such effect. |
| Name Mover attention to IO (Section 3.2) | 0.58 on 500 clean prompts. Under GN it splits between IO and S1, 0.26 and 0.21. |
| Restoring S-Inhibition values (Section 3.2) | Logit difference 1.04 under STR, 0.49 under GN |
| Last against middle subject tokens (Section 4.1) | Under STR, 4.33× with probability against 1.22× with logit difference. Under GN, 1.74× against 0.77×. |
| Negative Name Mover 11.10 with probability (Section 4.2) | Missed: mean 0.003, SD 0.015, and 11.10 scores −0.022. The IO probability after corruption is 0.03, which caps how negative an effect can be. |
| Three random names as corruption (Section 4.2) | IO probability falls to 5e−4. Probability then finds neither Negative Name Mover, and logit difference finds both. |
| Sliding window against summed single layers (Section 5) | The window "typically provides at least 20% more peak effect" than the sum |
| Corrupting S1 and IO, not S2 (Section 6) | Almost all methods find the 3 Name Mover heads, which corrupting S2 mostly misses |

## Where the claims go beyond the evidence

- **The off-distribution account is tentative.** The authors call their evidence that GN breaks the model "tentative", and they ask for more tests. It rests on two IOI observations.
- **The 2-SD rule is the authors' own.** Every head count in Table 1 depends on that threshold. The paper doesn't show the counts at other thresholds.
- **No intervals or seeds.** The tables give point counts and ratios, with no intervals across prompt samples.
- **Few models.** The authors state the limit: decoder-only models up to 6B.
- **One direction.** The authors note that they test only clean → corrupted patching. The other direction "has also been used for circuit discovery".
- **No recommended metric is tested for ground truth.** The paper shows that the metrics disagree. It argues for logit difference, but it has no known circuit in which to score which metric is right.

## Use in this repo

- **The causal metrics use STR-like pairs.** `causal_metrics` patches between a submission's minimal pairs, the base and counterfactual prompts (`harness/patching/causal.py`). Those are written to change little but the feature, which is STR's aim. The repo uses no Gaussian-noise corruption.
- **Unequal lengths weaken the match.** STR keeps the sequence length. When a pair's lengths differ, `causal.py` patches only the final position, which the skill already flags. The paper's advice applies: prefer pairs of equal token length.
- **The causal scores keep negative effects.** The paper's failure with probability is a floor at zero. `causal.py` ranks each pole's |effect| against matched neurons, so a pole that harms the target still ranks high. The claimed-token target is a centred logit, not a probability.
- **The circuit rule uses logit difference.** Circuit experiments score logit(clean target) − logit(corrupted target) (`docs/PROTOCOL.md` §4, *Circuits*), as the paper recommends.
- **Which tokens to corrupt matters.** Section 6 finds different heads when different IOI tokens are corrupted. Our reading: the same holds for minimal pairs. A pair that changes one token tests the pole's link to that token only. The reviewer's pairs vary, but no record says which token a pair changes.
- **No follow-up issue.** The skill's summary matches the paper, and the harness already follows both recommendations.
- **Related pages.** [`activation-patching-how-to.md`](activation-patching-how-to.md) is the same group's tutorial. [`locating-editing-factual-associations.md`](locating-editing-factual-associations.md) reviews the Gaussian-noise causal tracing that this paper tests.
