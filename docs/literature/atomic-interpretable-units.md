# Rethinking SAE evaluation: atomic interpretable units

**Citation.** Riteng Zhang and Xiaoqian Wang, both at Purdue University. "Rethinking SAE Evaluation: An Atomic Interpretable Unit Framework Reveals Hidden Polysemanticity and Redundancy". [arXiv:2610.30474](https://arxiv.org/abs/2610.30474), v1 of 21 October 2026 and v2 of 23 October 2026, 92 pages. The arXiv comment says "Accepted to NeurIPS 2026 (Evaluations and Datasets Track)". It is a [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/139009). The poster page names no track. Code: [ritengzhang/SAE-AIU](https://github.com/ritengzhang/SAE-AIU). Checkpoints: [ritengzhang/SAE-AIU on Hugging Face](https://huggingface.co/ritengzhang/SAE-AIU). The work names NSF grants IIS #2146091 and IIS #2345235 and NIH NIA grant #R01AG081951, and the authors declare no competing interests. The explainer and the judge are Mistral-7B-Instruct-v0.2, run locally. A hosted OpenAI model is an extra explainer and judge for one robustness check. The issue (#5172) left the authors and the arXiv ID open, and this page fills them in.

**Status.** Planned. The repo audits native neuron poles, and this paper evaluates SAE features only. But its main argument is about aggregation: a uniform mean over units can hide a deficit in the units that carry the most activation. The registry's VERIFIED share is such a uniform mean over random poles. #14134 asks whether that share changes with a pole's dominance, as the paper measures it.

**Read.** On 2026-12-17, a subagent (Claude Opus 5.5) read the arXiv abstract page and the arXiv HTML at five offsets. Its fetch tool returned only short exact quotes, each under about 125 characters, and paraphrases of the rest. So no section is in the source's own words in full. We have short quotes from the abstract, the introduction, Sections 2 to 5, Appendices B to D, and the acknowledgments. Appendices E to J came back as summaries with a few quotes. We did not see the figures, Appendix K or the end of Appendix J.11. We also did not see the Qwen3 and Gemma-2-9B results of Appendix J.10, the slides or the code. The table below uses only the numbers that came back as quotes.

## Summary

**Claim.** An evaluation of an SAE must say how it turns per-feature scores into one score. With a uniform mean, the paper says, a deficit stays hidden: "top-quartile (Q1) features have systematically lower monosemanticity than the rest of the dictionary (Q2–Q4)". The dominant features are also more redundant than the rest.

**Method.**

- **Units.** An *atomic interpretable unit* is "a basic coordinate to which attribution is assigned directly", here an SAE feature. The paper treats native neurons as a poor basis because of superposition, and tests no neurons.
- **Criteria.** Five properties of a dictionary: "non-redundancy, completeness, monosemanticity, no dead units, and per-input sparsity". Monosemanticity and non-redundancy are local, so the paper argues that they need "an explicit local-to-global aggregation principle".
- **Dominance.** A feature's share of the summed absolute activation on one input, averaged over inputs. The features of an SAE are split into four quartiles by this mean, Q1 the most dominant.
- **DAME, the monosemanticity score.** "We sample 20 features from each quantile = 80 total features per SAE." An explainer reads the top 20 sequences and writes one sentence of at most 15 words. A judge then sees three examples, one each from a low, medium and high activation bin, and ranks them from the explanation alone. The score is "the fraction of validation questions for which the LLM predicts the exact activation order".
- **Redundancy.** Two features are redundant when their decoder directions have a cosine of at least 0.7. A sweep covers 0.6 to 0.9. An enrichment statistic divides each quartile's share of redundant pairs by its share of active features, so 1× is the null.
- **SAEs.** Over 600 SAEs of seven architectures: BatchTopK, Gated, JumpReLU, Matryoshka, PAnneal, standard ReLU and TopK. Some are public releases, on Pythia-160M and Gemma-2-2B among others. The authors trained 162 more at the MLP output of GPT-2 small, TinyStories-1L-21M and OPT-125M. A synthetic benchmark with known concepts checks the method.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Over 600 SAEs, Q1 against Q2–Q4, per SAE | "Wilcoxon signed-rank test: p=6.76×10^-8, Cohen's d=-0.278" |
| The same, share of SAEs | "65.2% of SAEs individually show a Q1 deficit" |
| The same, mean DAME | "Q1 features achieve 61.8% perfect ranking accuracy", against "64.1% for Q2–Q4" |
| By architecture | the deficit "is significant in 5 of 7" architectures |
| Synthetic SAEs, widths 128 to 1,024 | a Q1 deficit "in 71 of 105 SAEs", "Across 210 synthetic SAEs" |
| Redundancy, decoder cosine 0.7 | "the median Q1 enrichment is 1.64×" |
| Standard ReLU SAEs | "26.1% of top-10 features participate in Q1 redundant pairs" |
| Encoder similarity of Q1 features | "the lowest encoder similarity (mean: 0.056)" |
| Imbalance of use | "The median SAE requires 3.3% of features to account for 50% of total magnitude." |

The subagent also reported a per-architecture table, a bootstrap interval for the enrichment and a case of *functional sharding* on Pythia-160M. Those came back only as summaries, so this page does not give their numbers. Sharding means that two features write in nearly the same decoder direction but fire on different inputs, through dissimilar encoders.

## Where the claims go beyond the evidence

- **The effect is small.** A gap of 2.3 points in mean DAME and a Cohen's d of −0.278 are significant over many SAEs. But a third of the SAEs show no Q1 deficit, and two architectures show none.
- **The paper states no chance level.** We found no random baseline for DAME. If a judge guessed the order of three examples, it would be right 1 time in 6. That figure is our calculation, not the paper's. We found no random-explanation or shuffled-feature null either.
- **No correction across architectures.** The seven per-architecture tests have no correction for multiple tests that we could find. The authors give the result for each architecture, and say that tuned hyperparameters "would likely sharpen and possibly reverse some of the architecture-specific patterns".
- **One judge carries the main score.** A 7B model writes and judges the explanations. The authors cross two explainers with two judges on six SAEs only. They write that "the judge can itself produce noisy or polysemantic explanations".
- **The units' sample is small per SAE.** Twenty features per quartile give a noisy mean for each SAE. The test across SAEs makes up for some of that.
- **The paper cites the case against neurons and does not test it.** The paper rejects native neurons because of superposition. It runs no neuron arm, so it says nothing new on whether neurons are a good basis.
- **The authors state the scope.** They write that the contribution "is the framework itself", and that "broader scaling behavior remains open". They also say that ground truth for a real model "requires assumptions we have not yet verified".

## Use in this repo

- **The registry reports a uniform mean.** The VERIFIED share is the share of random poles that pass review (`docs/analyses/registry-stats.md`). That is the kind of mean that the paper calls fragile, because each pole counts once, however much it fires.
- **In the repo, stronger poles pass more often.** `papers/what-predicts-verification/` splits 4,498 attempts by the quartile of the pole's max activation rank within its model. The share that passed rises from 0.126 in the lowest quartile to 0.380 in the highest. That runs against the paper's SAE result. The two measures differ, though. Max activation is a peak, and dominance is a mean share of activation over all inputs, so it also counts how often a unit fires.
- **The repo already weights by output.** `papers/native-vs-learned/` measures the share of MLP output variance that the passing units explain. At 40 audits per arm on GPT-2 small, 21 passing poles explain 0.055% and 36 passing latents explain 0.0052%. That is a weighted aggregate, as the paper asks for. It weights by output variance, not by activation share.
- **Redundancy in the repo is causal, not geometric.** The repo reads overlap between a pole and its co-activating partners by joint ablation (`docs/analyses/joint-ablation-contrast.md`). The paper reads it from decoder cosine. Its sharding case, with near-equal writes from units that fire apart, could also hold for neuron poles with near-equal output weights. No repo analysis checks this.
- **DAME is close to the repo's scoring.** Ranking examples from three activation bins resembles the repo's fuzzing and detection scores (`open-interpretability score`). The repo's adversarial review is stricter: a second agent writes hard negatives to break the explanation.
- **The follow-up.** #14134 computes each positive pole's mean dominance over the scan corpus, on Qwen2.5-0.5B, and gives the VERIFIED share per dominance quartile. It also checks whether dominance adds to the max activation rank. A Q1 deficit would mean that the uniform share overstates how well the registry explains the poles that carry most of a layer's activation.
