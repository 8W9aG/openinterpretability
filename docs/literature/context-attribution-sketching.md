# Sketching Language Models for Context Attribution

**Citation.** The authors are Christopher Liaw, Aranyak Mehta and Grigoris Velegkas (Google Research), and Felix Zhou (Yale University). Zhou did part of the work during an internship at Google Research. The title is "Sketching Language Models for Context Attribution". [arXiv:2611.17313](https://arxiv.org/abs/2611.17313), version 1 of 12 November 2026, the only version. The primary subject is cs.DS. Preprint, no venue given. The paper links no code or data, and states no funding. Its AI-use statement names Gemini 4 and ChatGPT 5.6 Pro / Astra. The authors used them "to brainstorm technical approaches, carry out calculations, and help write code for the experiments". The page layout puts the affiliations under the names in pairs, so the match of authors to affiliations is our reading.

**Status.** Not applicable. The method saves model calls only when a prompt has many more tokens than about √log(1/ε)/ε. The prompts that `explain` explains have 5 to 22 words. So an exact leave-one-out costs at most a few tens of forward passes, and no estimate is necessary (*Use in this repo*).

**Read.** On 2026-12-18 a model (Claude Opus 5.5) read the source. First a subagent read the abstract page and the HTML of version 1 with a web-fetch tool, which returned only short quotes. Then the model downloaded the HTML and converted it to plain text, with the equations as LaTeX. From that text it read the abstract and Section 1, with Theorem 1.1 and the stability definition, in the source's own words. It also read Section 6 (the experiments, with the full prompt), the acknowledgements, the AI-use statement and Appendix B. Sections 2 to 5, Appendix A and Appendix C, with the proofs, were only skimmed. The figures are images and were not seen, so no value here comes from a plot.

## Summary

**Claim.** Under a stability assumption, an algorithm estimates every leave-one-out (LOO) value of an n-token prompt to error O(ε) with O(min{n, √log(1/ε)/ε}) evaluation calls. A matching lower bound shows that no algorithm can do this with fewer calls, in an oracle model.

**Method.**

- **Problem.** A measurement function φ maps a downweight w_i ∈ [0, 1] for each token to a scalar. w = 0 is the full prompt, and w = e_i removes token i. The goal is φ(e_1), …, φ(e_n), which direct evaluation computes with n model calls.
- **Removal.** Appendix B implements the downweights "as a continuous attention mask" in every head of every layer. At w = e_i, the hidden states agree with a run on the prompt without token i, "keeping the positions of the other tokens fixed".
- **Stability.** φ is α-stable if each degree-r Taylor tensor at the origin has a Frobenius norm of at most α(B)/B^r, for every B > 0. "Stable" means α(B) = O(1), independent of n and r. The idea comes from Gunn (2026), for training-data attribution.
- **Sketch.** Gaussian sketches with complex projections estimate the Taylor coefficients degree by degree, and a trimmed mean combines them. The new step applies forward differentiation to the gradient circuit from backpropagation, not to φ itself. The authors say this lowers the variance, and costs only a constant factor. A direct adaptation of Gunn's forward sketch "would require Õ(log(n)/ε²) evaluation calls".
- **Experiment.** One model, Llama-3.2-1B-Instruct at 64-bit precision. One retrieval prompt with 12 short documents, where the answer is in the 7th. Attribution is per chunk, not per token. φ is the summed log-probability of a fixed greedy completion. The baseline is the forward-only sketch (Appendix A), and exact LOO values are the reference.

**Findings, as the source reports them.** The paper reports no table of numbers. Its results are curves in three figures, which this page did not see.

| Setting | Result |
| --- | --- |
| Theory (Theorem 1.1) | O(min{n, √log(1/ε)/ε}) calls, error O(ε) with probability 0.99 for stable φ. A matching Ω bound |
| Llama-3.2-1B, 12 chunks, exact LOO (Figure 1a) | "removing chunk 7 causes the largest decrease in the completion's log-probability" |
| Same, Taylor norms with chunk 7 kept (Figure 1b) | Norms of degrees 1 to 4, from 1,024 Gaussian directions, decrease from degree 1 to degree 4. 90% bootstrap interval from 1,000 resamples |
| Same, 128 trials of m = 8 sketches (Figure 2) | "At the same sketch budget, backward–forward sketches have smaller standard deviations compared to forward-only sketches" |
| Same, error proxy (Figure 3) | The proxy "stays above the empirical standard deviation and tracks its growth" as the deletion weight increases |

## Where the claims go beyond the evidence

- **The experiment can't show the saving.** The authors say so: the experiments are "extremely minimal, and intended as a proof of concept". At n = 12, "it may be faster to just evaluate all LOO values exactly with brute force". So no result shows fewer calls than exact LOO on a real task.
- **One model, one prompt, chunks only.** The test uses one hand-built prompt on one 1B model, with 12 chunk units, not tokens. The abstract's claim is about tokens.
- **Stability is assumed, not shown.** Figure 1 shows four Taylor degrees that decrease on one restricted function. That is consistent with stability, but it does not prove it. The authors warn that "not all implementations will satisfy the stability property that we require".
- **The top chunk is taken out first.** The setup ranks chunks by gradient size and evaluates the largest, chunk 7, exactly. It then sketches only the other eleven. The sketch is never tested on the unit that has the largest effect.
- **No accuracy against other methods.** The paper cites surrogate methods (ContextCite), gradient saliency and fast LOO estimates, but compares only with its own forward-only baseline.
- **No code.** The paper gives no code link, so no one can reproduce the curves.
- **The authors state the sources of error.** They say that "Taylor truncation and bias from trimming are separate sources of prediction error", beyond the variance that the proxy tracks.

## Use in this repo

- **The repo's prompts are short, so exact LOO is cheap.** The prompts in `data/tracked-prompts.json` and `data/explanation-prompts.jsonl` have 5 to 22 words. The bound only drops below n when n is larger than about √log(1/ε)/ε. At ε = 0.1 that is about 15, before constants. So for these prompts the sketch costs as much as exact LOO, or more.
- **Answer claims name their sources, and the review tests them causally.** An `AnswerClaim` in `openinterpretability/core/records/answer_records.py` lists `sources`, the prompt tokens that the route reads, and a `corrupted` prompt that changes them. `openinterpretability/answer_review.py` patches the route from that prompt and from the reviewer's corrupted prompts. An LOO estimate would rank tokens, but it would not test the route.
- **The neuron path already does exact one-token removal.** `openinterpretability/harness/patching/input_attribution.py` uses integrated gradients, then replaces one token at a time with a reference token and measures again. Its windows end at the peak token, so they are short too.
- **The paper's removal keeps positions, ours replaces tokens.** Appendix B masks a token in attention and keeps the other tokens' positions. The repo's checks replace a token with another of the same length, so the prompt keeps its token count. Both avoid a shift of positions. The masking needs a change to every attention layer, which the repo's runners don't have.
- **No follow-up.** Nothing in the repo computes LOO over long contexts. If `explain` later takes long prompts, such as retrieval prompts with many documents, this bound tells how many calls an estimate needs. Until then, exact LOO is the right tool.
- **Related pages.** [`attribution-patching.md`](attribution-patching.md) reviews gradient estimates of patching effects inside the model. [`antipode-binary-attribution.md`](antipode-binary-attribution.md) reviews a learned ranking of units.
