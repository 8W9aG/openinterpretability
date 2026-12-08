# Neuron Populations Exhibit Divergent Selectivity with Scale (Rosetta Neurons)

**Citation.** Amil Dravid, Yasaman Bahri and Alexei A. Efros (UC Berkeley), and Yossi Gandelsman (Reve). "Neuron Populations Exhibit Divergent Selectivity with Scale". [arXiv:2606.03990](https://arxiv.org/abs/2606.03990), v1 2 June 2026, v2 2 December 2026, licence CC BY 4.0. The [project page](https://avdravid.github.io/rosetta-neuron-scaling/) gives the venue as NeurIPS 2026. [Code](https://github.com/avdravid/rosetta-neuron-scaling). Funding is from a DOE fellowship, an ONR MURI grant, the NSF and Google-BAIR Commons, and Bahri is in a Simons Collaboration.

This page also covers the first author's blog post about the paper. It is Amil Dravid, ["Scaling Laws for Rosetta Neurons: Universality, Superposition, and Specialization"](https://avdravid.github.io/rosetta-neuron-scaling-blog/), 5 December 2026. The text below says when a claim comes from the post.

**Mismatch.** The arXiv page lists no venue. We did not open the OpenReview page that the project page links, so the venue isn't checked here.

**Status.** Planned. #9931 would match every pole of our model pairs, as this paper does, and add the rotated reference that it lacks. #3578 would use the result. No code, skill or protocol depends on the paper.

**Read.** On 2026-12-09 `web-fetch` subagents read the abstract page, the HTML of v2, the post, the project page and the code repository. This page's author, a model (Claude Opus 5.5), then checked the quotes and numbers below in the downloaded text of v2 and the post. We saw four of the paper's plots as images (Figures 3, 4, 6a and 30), two of them cut off at the right. The table says which numbers come from a plot. We did not see the other figures, v1 or the PDF, and we did not run the code.

## Summary

**Claim.** Some MLP neurons match across independently trained models. Their number grows with model size as a sublinear power law, so they are a shrinking share of larger models. These Rosetta Neurons become more selective with scale, and the other neurons do not. The authors call this the "Neuron Polarization Effect".

**Method.**

- **Matching.** Two neurons match when each is the other's nearest neighbour by Pearson correlation of their activations on the same inputs. The correlation keeps its sign, all MLP layers count, and no threshold applies.
- **Language models.** Pythia, GPT-2, OPT and Qwen2.5, from about 100M to 30B parameters. The inputs are about 10 million tokens of The Pile. Different tokenizers align at shared byte boundaries, with the mean activation over each span.
- **Vision models.** OpenCLIP, DINOv2 and Pixio, each against diffusion transformers, on 50,000 generated images.
- **Fit.** A straight line in log-log space for each combination of families. The size is the mean neuron count of the models.
- **Controls.** Permuted inputs (three permutations) and untrained networks (three seeds).
- **Selectivity in language models.** The excess kurtosis of the cosine similarities between a neuron's output weights and each token's unembedding. A second measure is the excess kurtosis of the pre-activations.
- **Selectivity in vision models.** GPT-5.4 judges the top 20 images of a neuron.
- **Theory.** A model of capacity allocation, in which features have power-law importance with exponent β. It assumes superposition, and predicts a count that grows as N to the power 1/β.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Growth of the matched count, all combinations | Exponents "between approximately 0.5−0.7", with R² "around 0.99" |
| Two seeds of Pythia at 143K steps (Table 4) | 517 of 3,072 neurons at 14M, 1,535 of 12,288 at 70M and 5,178 of 98,304 at 410M. The exponent is 0.68. By our arithmetic, the shares are 16.8%, 12.5% and 5.3% |
| The same pairs at step 0 (Table 4) | 51 to 143 matches, exponent 0.14, R² 0.26 |
| Permuted inputs | The count "collapses to roughly 20–100 matches" |
| Untrained networks (Figure 4, read from the plot) | Means of about 22 to 33 matches in language and under 5 in vision, with no trend |
| Output kurtosis in Pythia (Figure 6a, read from the plot) | Rosetta mean from about 3 in the smallest model to 22 in the largest. Other neurons from about 3 to 1 |
| Zero ablation of 2,672 of Pythia-160M's 36,864 neurons (Figure 30, read from the plot) | Perplexity 12.47 before, about 104 without the Rosetta Neurons, and 15.75 ± 0.12 without as many others from the same layers |
| One Pythia-6.9B neuron as a filter for JavaScript (Table 1) | F1 0.98 for a Rosetta Neuron, 0.09 for another neuron and 0.06 for random data. Perplexity after training is 3.02, 3.23 and 3.59, against 3.01 for the true labels |
| Top contexts (Section 5.2) | In Pythia and Qwen2.5, they move towards code and mathematics with scale |

**The post.** It draws a wider conclusion than the paper: "neural nets are not already clean, and they won't get cleaner with scale". It says that "as models grow, more of their neurons may be mixing more features together". It also says that the trends "don't directly demonstrate that each one encodes a single feature". A footnote says that *Neural Networks Are Already Clean* puts the superposition assumption in question.

## Where the claims go beyond the evidence

- **No control tests the neuron basis.** Permuted inputs rule out matches from chance and from the size of the pool. Untrained networks rule out matches from the architecture. Neither asks whether a random rotation of a trained layer would match as often. Gurnee et al. ([`universal-neurons.md`](universal-neurons.md)) used that baseline.
- **A match can be weak.** Mutual nearest neighbours need no minimum correlation. The count is thus a count of reciprocal ranks, not of strongly shared neurons.
- **Kurtosis is not monosemanticity.** The output measure says that a neuron writes to few tokens. A neuron can do that and still fire for several reasons. A neuron with one clear trigger can also write to many tokens. The authors say that their measures "rely on proxies, and should be viewed as relative population-level trends".
- **Unshared does not mean mixed.** The paper shows that most neurons have no mutual match and a low mean kurtosis. Neither result shows that such a neuron carries several features. Such a neuron could have one job that the other model splits or lacks. The direct evidence is a few random Pythia-6.9B neurons, whose top five contexts "appear polysemantic" (Figure 20). Nobody scores them. The post's "not already clean" rests on this step.
- **Means can hide a tail.** Figure 6a compares population means. A few neurons with very high kurtosis can raise a mean.
- **The ablation is one small model.** It matches the control sets by layer, but not by activation size or frequency. Setting 7% of the neurons to zero also takes the model far from its usual activations. The authors limit the claim to "this scale".
- **The filter test has one neuron for each arm.** It shows that one Rosetta Neuron is a good JavaScript detector, not that the population is.
- **The fits have few points and no intervals.** A language curve has three to six sizes. The post says that other forms "didn't fit the trends as well", and gives no numbers.
- **The theory is not tested apart from the fit.** No real model gives an estimate of β. The observed exponents would need a β of about 1.4 to 2, by our arithmetic.
- **One family doesn't fit.** The authors report that DINOv3 shows no clear scaling (Appendix I.1).

## Use in this repo

- **The sister search asks the same question with a different unit.** [`sister-neurons.md`](../analyses/sister-neurons.md) also correlates activations across models and wants a mutual best match. Three things differ:
  - It matches each pole apart, against a rotated reference.
  - It starts only from VERIFIED poles, on a much smaller corpus (500 documents).
  - It reads the last token of a shared span, not the span's mean.
- **The counts can't be compared directly.** In the run of 2026-11-01, 53 of 259 VERIFIED poles of Qwen2.5-0.5B (20%) have a sister in Qwen2.5-1.5B. Only 10 (4%) have one in GPT-2. Those are shares of a selected set, above a reference. The paper's shares are of all neurons, with no reference.
- **Signed matching can miss matches in gated models.** In that run, 24 of the 53 sisters pair a positive pole with a negative one, because the sign of a gated neuron is arbitrary. The paper's signed correlation would not find such a match in Qwen2.5. A constant loss would lower the count more than it changes the exponent. That is our inference, not a result. In GELU and ReLU models, the whole neuron is close to its positive pole, so the two units nearly agree.
- **Our data don't support its selectivity proxy as a sign of clarity.** [`weight-kurtosis.md`](../analyses/weight-kurtosis.md) tested nearly the same output kurtosis against our verdicts. It does not predict VERIFIED: the AUC is 0.51 (0.45 to 0.57) on 518 test units. This does not contradict the paper's trend with scale. It does mean that a higher kurtosis is weak evidence for one job per neuron.
- **It does not settle "already clean".** [`already-clean.md`](already-clean.md) audits poles one at a time and reports one main job for about 90% of them. This paper shows top contexts for a few language neurons, but audits none. It measures which neurons match across models, and how concentrated their output is. Both results can hold: a pole can be clean and have no counterpart. So the `native-neuron-audit` skill does not change. [`not-already-clean.md`](not-already-clean.md) has the direct criticism.
- **It supports the first prediction of #3578.** That issue predicts that conserved poles have larger effects on the loss. The ablation agrees for a whole set of neurons in one model. Our test is on single poles, and it must also control for activation size and active share.
- **A follow-up: match every pole.** The sister rows cover VERIFIED poles only, so they can't show whether conserved poles are VERIFIED more often. #9931 would match all poles, count signed and per-pole matches, and add the rotated reference.
- **No question for the maintainer.**
- **Related pages.** [`platonic-representation-hypothesis.md`](platonic-representation-hypothesis.md) is about convergence of whole representations, and [`polypythias.md`](polypythias.md) has seeds of Pythia for the same-family case. [`rotate.md`](rotate.md) is the paper's source for kurtosis as a sign of monosemanticity.
