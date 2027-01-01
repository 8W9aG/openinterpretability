# J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses

**Citation.** Kola Ayonrinde and Jack Lindsey. The byline names Anthropic, and the text gives no other affiliation for Ayonrinde. "J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses". LessWrong, 8 October 2026. [Post](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace). Code: [safety-research/jpp_lens](https://github.com/safety-research/jpp_lens). Lenses: [koayon/jpp-lenses](https://huggingface.co/koayon/jpp-lenses) on Hugging Face. A demo on Qwen3.6-27B is on [Neuronpedia](https://www.neuronpedia.org/qwen3.6-27b/jlens?shareId=cmuyz763o0001182xcprl8ar8). It is a blog post, with no arXiv version and no venue. Anthropic gave the compute. The URL slug says "J-lens", but the title says "J++ Lens", and this page uses the title.

**Status.** Planned. The repo reads a pole's `w_out` with one averaged Jacobian (`harness/readouts/jlens.py`). The post's main change routes an activation to one of several Jacobians, and a weight vector has no activation to route by. #13234 pilots a routed readout of `w_out` on pythia-70m, at low priority.

**Read.** On 2026-12-13, for this page's author, a model (Claude Opus 5.5) read the post through a `web-fetch` subagent. The LessWrong page gave only its title and navigation, so the subagent read the GreaterWrong mirror. The summary at the top, the introduction and the background came back in the source's own text. So did the method, the setup and the results. The case study, the discussion, the limitations and appendices B to F also came back in full. Appendix G came back in part, up to the rank of the averaged Jacobian. The rest of appendix A and appendix G's null results came back only as a summary. So did appendix H (ablations), appendix I (hyperparameters) and the footnotes. We did not see the figures, the equations or the row labels of Tables 1 and 3. We did not open the code, the lenses, the demo or the comments.

## Summary

**Claim.** A *workspace lens* reads only the representations that a model can put into words. The J++ Lens reads them better than the J-Lens, the R-Lens and the logit lens. Its main change, *Jacobian Filtering*, fits one Jacobian per region of activation space instead of one for all.

**Method.**

- **The J-Lens.** It reads an activation through an averaged Jacobian from the layer to the output, then through the unembedding. The average is over many sequences and later positions. The logit lens is the case with the identity in place of the Jacobian.
- **Jacobian Filtering.** k-means splits each layer's activations into clusters, with one averaged Jacobian per cluster ("Expert Jacobians"). A weighted average combines them. A small dev set of extraction problems sets the weights. In the authors' words, "the weights mainly decide which experts are given zero (or negative) weight."
- **LRP backward pass.** After the R-Lens, the Jacobians use rules of Layer-wise Relevance Propagation. These are an LN rule for the residual norm, identity and half rules for gated MLPs, and the plain gradient elsewhere.
- **Readout Filtering.** Non-semantic tokens are removed from the readout after the fact. Table 1 applies this filter to every lens.
- **Data.** Each lens is fit on 64 sequences of 128 tokens from WikiText-103. The first 16 positions are skipped, because of attention-sink gradients.
- **Models.** Qwen3.6-27B by default. Also Qwen3.5-9B, Gemma 4 31B, Olmo 3 32B, Qwen3.5-122B-A10B and DeepSeek-V4-Flash.
- **Evaluation.** Five tasks with a known intermediate token: multihop, multilingual, typo, association and poetry. The score is recall@10 over seven layers, macro-averaged. A swap test checks whether the lens vectors are causal.
- **Cost.** The post calls it "a drop-in replacement for the J-Lens with no extra inference cost." The fitting cost came only in the summary, so it is not here.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Recall@10, Qwen3.6-27B, five tasks | J++ 55.2%, J-Lens 35.7%, R-Lens 37.7% |
| Median relative gain, six models (Table 1) | 63.5% over the J-Lens, 42.2% over the R-Lens |
| DeepSeek-V4-Flash (Table 1) | 61.4% against 30.5% for the J-Lens (+101%) |
| Ablation, Qwen3.6-27B (Table 2) | "Removing Jacobian Filtering costs 11.7pp, 60% of the J++ Lens' 19.5pp gain over the J-Lens" |
| Intermediate swap, 67 trials | J++ 59.7%, J-Lens 49.3%, R-Lens 50.7% |
| Recall@1, Qwen3.6-27B (Table 3) | J++ 32.4, a 76% gain over the R-Lens and 78% over the J-Lens |
| Ablation of a concept's lens vector (Appendix E) | J++ raises the probability by 2.8pp beyond the control. The J-Lens's 0.36pp is "not statistically significant" |
| Effective rank of the averaged Jacobian (Appendix G) | 1,746 at layer 8, 4,765 at layer 56 |
| Poetry task | At most 5% for every lens |

## Where the claims go beyond the evidence

**Large models only.** The smallest model is Qwen3.5-9B. The post shows nothing on a model of the size that this repo audits.

**The weights are tuned on the task family.** The expert weights come from a dev set of extraction problems, and the test set is the same kind of problem. The summary mentions a leave-one-out fit, but we did not see it in the source's own text. So we can't say how much of the gain is fit to the test tasks.

**No intervals and no seeds.** The text gives no interval or fit-to-fit variance on recall. Only the ablation in appendix E has a significance statement. The swap test has 67 trials, and its 10-point gap has no interval.

**The routing baselines came only in the summary.** The summary names a random-routing and a pooled-Jacobian ablation. We did not see their numbers in the source's own text, so this page leaves them out.

**One token per readout.** The authors say it: "The J++ Lens reads out only single vocabulary tokens." They also say that the ceiling of the score is unclear, because a model can shortcut a task. They could not run an arithmetic task on Qwen, which splits numbers into digits.

**Readout Filtering is a hand step.** Every lens in Table 1 drops non-semantic tokens. That makes the comparison fair, but the absolute recall depends on the filter.

## Use in this repo

**Our lens is the J-Lens, for a weight vector.** `harness/readouts/jlens.py` estimates J·w for a pole's `w_out` from one perturbed pass per sign. It never builds the full Jacobian. The `vocab-projection-lookahead` skill reads that output. `verbalizable-global-workspace.md` reviews the source of the J-Lens.

**Jacobian Filtering needs an activation to route.** The post picks the expert Jacobians by the cluster of the activation that it reads. A pole's `w_out` is a fixed direction with no activation. One choice is to route by the residual at the pole's top firings. The post does not test that, so #13234 pilots it on the VERIFIED poles of pythia-70m.

**A routed J·w is cheap to compute.** `jlens.py` adds ε·w at every position. A routed version adds it only at the positions of one cluster. So the cost grows by the number of clusters, not by the size of the vocabulary. #8214 already cut the lenses stage on Qwen2.5-1.5B, so the stage can take a few times more work.

**Our fit uses the same number of tokens.** The post fits each lens on 64 × 128 = 8,192 tokens. `evidence_lenses.py` uses `LENS_PROMPTS` = 32 documents of `LENS_MAX_TOKENS` = 256, the same total. Gurnee et al. average over 1,000 prompts. So the post supports a small fit, but it does not measure stability. #8875 measures it on our models.

**The LRP rules are RelP's.** The post's second change is close to the R-Lens that `neuron-lens.md` reviews. #3582 tries RelP for attribution, not for a lens. The post's ablation table came only in the summary, so this page can't say how much LRP adds alone.

**The early-layer gain may not carry over.** The post finds the averaged Jacobian's rank lowest at early layers. Many of our VERIFIED poles sit at layer 0 or 1 of six-layer or twelve-layer models. Whether one Jacobian is too coarse there is the question that #13234 answers.

**Readout Filtering adds nothing new here.** The proposer reads the top tokens and their kurtosis. The registry keeps every token, and no verdict depends on the lens.

**The lens stays reported, not gated.** A better readout changes what the proposer reads, not a stored verdict (`docs/PROTOCOL.md` §4, *Vocabulary lens*). A change to the stored lens would be a Question for the maintainer first.
