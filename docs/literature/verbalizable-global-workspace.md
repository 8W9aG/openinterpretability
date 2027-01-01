# Verbalizable Representations Form a Global Workspace in Language Models

**Citation.** Sixteen authors, all of Anthropic: Wes Gurnee, Nicholas Sofroniew, Adam Pearce, Mateusz Piotrowski, Isaac Kauvar, Runjin Chen, Anna Soligo and Paul Bogdan. Then Euan Ong, Rowan Wang, Ben Thompson, David Abrahams, Subhash Kantamneni, Emmanuel Ameisen, Joshua Batson and Jack Lindsey. Gurnee, Sofroniew and Lindsey are core contributors, and Lindsey is the corresponding author. "Verbalizable Representations Form a Global Workspace in Language Models". arXiv:2607.15495, version v1, 16 July 2026. [Paper](https://arxiv.org/abs/2607.15495). The paper asks to be cited as *Transformer Circuits Thread*, 2026 ([web version](https://transformer-circuits.pub/2026/workspace/index.html)), an Anthropic web publication without peer review. Code: [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens), with the prompt data for its method comparisons. Readouts on open models: [Neuronpedia](https://www.neuronpedia.org/jlens). It states no funding. The models it studies are Anthropic's own closed models.

**Status.** Used. `openinterpretability/harness/readouts/jlens.py` implements the paper's Jacobian lens for a pole's output direction. Each record's vocabulary lens stores its readout (`docs/PROTOCOL.md` §4, *Vocabulary lens*). The `vocab-projection-lookahead` skill and the proposer's prompt rest mechanism claims on it.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). We downloaded the arXiv HTML and read it as text. We read these parts in the source's own text: the abstract and sections 1, 2 (the method), 4.1 to 4.2 and 9.1 (limitations). We also read appendices A.2, A.6, A.7 and A.24.3. From section 3 we read only the swap results quoted below. We skimmed sections 5 to 8 by their headings. We did not see the figures, so numbers that only a figure shows are not on this page.

On 2026-12-04, for #8897, a model (Claude Opus 5.5) read appendix A.9 through a subagent that reads web pages. A.9 holds the template lens (A.9.1) and the oracle lens (A.9.2). The subagent read A.9 in full on the web version. Its rules let it quote only short passages, so the method details below are its paraphrase of the text. The numbers in the A.9 table come from its quotes and figure captions. We did not see Figures 61 to 64.

## Summary

**Claim.** Language models hold a small set of representations that they can put into words. The paper calls this set the *J-space*. Its contents can be reported, summoned on request, used for silent reasoning steps and passed to many downstream computations. Routine processing such as parsing runs without them. The authors compare these properties with the global workspace of theories of conscious access, and take no position on subjective experience.

**Method.**

- **The Jacobian lens.** For layer ℓ, J_ℓ = E[∂h_final,t′ / ∂h_ℓ,t], averaged over source positions t, every later position t′ ≥ t, and "one thousand prompts sampled from a pretraining-like distribution". The readout is softmax(W_U · norm(J_ℓ h_ℓ)). The rows of W_U J_ℓ are the J-lens vectors, one per vocabulary token. The logit lens is the case J_ℓ = I.
- **The J-space.** The points that a sparse non-negative combination of at most k J-lens vectors can reach, with k usually no more than 25. Gradient pursuit finds the combination.
- **Interventions.** Steering along a J-lens vector, and ablation by projecting it out. A swap exchanges two concepts' lens coordinates and keeps the rest of the activation.
- **Models.** Claude Sonnet 4.5 by default, with key results on Haiku 4.5 and Opus 4.5, and some on Opus 4.6. Layers are 25 evenly spaced residual-stream layers, renumbered 0 to 100.
- **Method comparison (§A.6).** Six prompt sets with a known single-token intermediate: multihop (50), multilingual (54), order of operations (55), poetry (52), typo (96) and association (50). The lenses compared are the J-lens, the logit lens and the tuned lens.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| J-lens against the logit lens | They "agree closely in the model's last several layers and diverge earlier". The J-lens recovers content "at depths where the logit lens does not" |
| Recovering intermediates, six prompt sets | The J-lens outperforms the other lenses on every set. Its margin over the logit lens is "modest" on multihop and association |
| Ablating a lens direction, multihop | The J-lens direction induces "roughly twice" the output KL of the logit- or tuned-lens direction |
| Predicting the next token | The tuned lens is best. The J-lens is worst, with higher KL than the logit lens "through most of the network" |
| Workspace layers | From about L38 to about L92. In about the first third of the model, readouts are "noisy and largely uninterpretable" |
| Occupancy | Near zero in the first third, then a plateau of about 25 J-lens vectors (median) |
| Variance in the J-space | Above a random control, "never exceeding 10%" |
| Swap of an intermediate, 50 two-hop prompts | The answer follows the swap in 54% of trials on Haiku 4.5, 70% on Sonnet 4.5 and 70% on Opus 4.5 |
| Swap along a probe's components, 90 two-hop prompts | J-space component 61%. Raw J-lens vectors 60%. The rest of the probe 28% |
| Unrelated word lists | About six words read so far are present at any comma, and about one to two at a single layer |
| An SAE feature read as fake/fraud, blackmail prompt | Suppressing it cuts the model's statements that the scenario is a test from 28/50 to 10/50 |

The paper also applies the lens to weights. It reads "an MLP neuron's weights", SAE feature directions and transcoder encoder and decoder vectors in the same way as activations (§A.24.3).

### Appendix A.9: the template lens and the oracle lens

The J-lens has one vector per vocabulary token, so "it can only expose concepts that happen to be single tokens". Appendix A.9 gives two ways to build J-lens-like vectors for multi-token words and phrases.

**The template lens (A.9.1).** It derives "a vector corresponding to a verbalizable representation of any word".

- **Data.** About 12,700 common words. For each word, Claude writes short passages in which the word is the natural next word, without the word in the passage.
- **Fit.** The mean residual stream at the final position gives μ_w(ℓ) for each word and layer. The lens vector is t_w(ℓ) = (Σ_ℓ + λI)⁻¹(μ_w(ℓ) − μ(ℓ)). Here μ(ℓ) and Σ_ℓ are the mean and covariance over all passages, and λ is a small ridge term.
- **Readout.** Projection of an activation onto each template vector, with no unembedding. Steering and swaps work as with the J-lens.
- **Relation to the J-lens.** The authors call it "not a pure extension of the J-lens", with "some properties more similar to the tuned lens". A Stein's-lemma argument says it approximates the J-lens under Gaussian assumptions, which do not hold exactly.
- **Cost.** "A few hundred forward passes per word."

**The oracle lens (A.9.2).** The template lens needs its vocabulary in advance, "which is prohibitive to do for longer phrases". The oracle lens names arbitrary phrases. The authors built it on Haiku 4.5 in four stages:

1. A fine-tuned copy of the model, the reconstructor, maps a phrase of 1 to 32 tokens to the activation just before it.
2. A dictionary of about 3.4 million phrase vectors, from continuations of 2 to 32 tokens at about 1 million held-out positions.
3. Non-negative orthogonal matching pursuit labels 1 million held-out activations with up to 16 phrases each.
4. A second fine-tuned copy, the oracle, reads an injected activation and writes K phrases of N tokens. It learns from the labels, then from RL with the fraction of whitened variance explained (FVE) as reward.

At inference, the reconstructor maps the oracle's phrases to directions, and non-negative least squares refits their coefficients.

| Setting | Result |
| --- | --- |
| Template lens against the J-lens, swaps on 126 multi-hop prompts, 112 swap pairs (53 single-token, 59 multi-token), 95% Wilson intervals | The template lens holds its performance as the intermediate grows longer. The J-lens drops sharply on multi-token intermediates |
| Template lens against the J-lens, 50 single-token intermediates | The template lens is "modestly overperforming on readouts and underperforming on swaps" |
| Template lens, next word in post-training transcripts | The next sampled word is in the top ten in 67% of cases |
| Oracle lens, held-out on-policy transcripts, Assistant-turn positions, Haiku 4.5 | The RL-refined oracle "explains on average 31% of the whitened activation variance" |

The oracle lens's examples (Figure 64, layer L67, N = 4, K = 10) are single readouts, not a measure.

## Where the claims go beyond the evidence

**Closed models only.** Every quantitative result uses Anthropic's own models, which no reader can run. The released code and the Neuronpedia readouts cover open models, but the paper reports no numbers on them. The authors say that they "do not know" how the workspace "scales with model size".

**The workspace boundaries come from the lens itself.** The layer band rests on statistics of the J-lens. The authors say that "it is possible that these layer-wise effects are artifacts of the J-lens methodology". They also call the late boundary "somewhat post-hoc".

**Many results are shown, not counted.** The method comparison reports areas and rates in figures, with few numbers in the text. Several experiments give Wilson intervals, but many case studies are single prompts.

**Single-token concepts only.** The lens names only concepts that have a one-token name. The authors say that this explains some failed swaps, and they extend the lens to multi-token words in §A.9.

**The definition differs between sections.** §2.1 defines J_ℓ from the final layer. §A.7 says that the default lens on Sonnet 4.5 takes the derivative at the penultimate layer. The reason it gives: the last layer "can sometimes increase the number of noisy artifacts". A reader who follows §2.1 builds a different lens from the one the paper used.

**The template lens needs a hand filter.** Some words show up in readouts where they have no relevance. The authors remove them by hand and call this "not a principled approach". Early-layer readouts can also "skip to the answer", the failure mode of the tuned lens.

**The oracle lens has no null and no code.** It explains 31% of the whitened variance, with no random-phrase or shuffled-activation baseline beside it. The authors "suspect" that it confabulates less than natural language autoencoders, but they do not measure it. The code release names only the J-lens, so neither A.9 lens can be reproduced from it.

**Workspace language goes beyond the measures.** The paper's data are readouts, swaps and ablations. The comparison with conscious access is the authors' reading. They state its limits: no separate input processors, no recurrence, and unclear "ignition".

## Use in this repo

**`jlens.py` matches the paper's §2.1.** It estimates J_ℓ · w for a pole's output direction w, not the whole matrix. It adds ε·w at every position and takes central differences at the final residual stream, then divides by the number of (t, t′) pairs. That is the paper's average over t′ ≥ t. It then applies the final norm and W_U, as the paper's readout does. The repo takes the target from §2.1, not the penultimate layer of §A.7. #8875 tests whether that choice changes the readings.

**The repo averages over far fewer prompts.** The paper averages over 1,000 prompts. The repo uses 32 documents cut at 256 tokens (`LENS_PROMPTS` and `LENS_MAX_TOKENS` in `openinterpretability/evidence_lenses.py`). More prompts would cost more. On Qwen2.5-1.5B, the lenses stage took a median of 677.2 s per experiment (`docs/analyses/experiment-throughput.md`). Nobody measured how stable a reading is at 32 prompts. #8875 asks for that measure.

**Reading a neuron's weights is in the paper's scope.** §A.24.3 reads "an MLP neuron's weights" through the J-lens, as `vocabulary_lens` does with a pole's signed `w_out`. So the repo uses the lens as the authors use it on components. A sharply peaked readout is informative. A flat one, with kurtosis near 3, says that the pole's effect is not about specific tokens.

**The early-layer warning applies, and is stronger here.** The paper finds readouts "noisy and largely uninterpretable" in the first third of its large models. Our models are far smaller: pythia-70m has 6 layers and GPT-2 has 12. Many VERIFIED poles sit at layer 0. The skill already tells agents to weight the behavioural check more in early layers. The paper adds that the lens may fail there, not only the logit lens. `docs/PROTOCOL.md` says that mechanism claims "should rest on the Jacobian lens". For early-layer poles, that advice deserves a caveat. That is a wording question for the maintainer, so this page opens no issue for it.

**The repo's own measures agree with the paper's ordering.** `docs/PROTOCOL.md` reports that on Qwen2.5-0.5B "the lenses disagree completely up to the middle layers and converge near the output". The paper reports the same pattern on its models.

**The lens is reported, not gated.** No verdict depends on it. So the gap in prompts and the target layer can change what the proposer reads, but not any stored verdict.

**The template lens could name multi-token concepts that the J-lens can't.** Many explanations in the registry name a concept, not a token, and `jlens.py` reads only single tokens. A template vector is a direction in the residual stream, so a pole's `w_out` could be read against it by a dot product. A.9 applies the template lens to activations only, so this use goes beyond the paper. #8950 tests it on the VERIFIED poles of one small model, at low priority.

**The template lens's cost is high for this repo.** It needs about 12,700 words, each with passages from an outside model and "a few hundred forward passes". On a small model that is millions of short passes, on top of the lenses stage that `docs/analyses/experiment-throughput.md` already measures as slow. A pilot with a few hundred words would show whether the readings add anything before that cost.

**The oracle lens is not applicable here.** It needs two fine-tuned copies of the subject model and an RL stage. Its output is a dictionary decomposition of an activation, not a readout of a unit's weights. The repo explains single poles, and its proposer and reviewer already write phrase-level hypotheses that the probes test.

**The A.9 limits support #8875's caution.** The template lens shares the tuned lens's early-layer failure, and the authors filter its odd words by hand. Any lens readout in a record stays reported, not gated, as `docs/PROTOCOL.md` §4 has it.
