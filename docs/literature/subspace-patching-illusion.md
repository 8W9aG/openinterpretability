# Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching

**Citation.** Aleksandar Makelov and Georg Lange (SERI MATS, equal contribution) and Neel Nanda (no affiliation given). "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching". [arXiv:2311.17030](https://arxiv.org/abs/2311.17030), version 1 of 28 November 2023, revised as version 2 on 6 December 2023. The arXiv comment says "NeurIPS 2023 Workshop on Attributing Model Behavior at Scale". Code is at [github.com/amakelov/activation-patching-illusion](https://github.com/amakelov/activation-patching-illusion). Makelov and Lange did the work in the SERI MATS program, "with support from AI Safety Support". The IOI experiments used TransformerLens.

**Mismatch.** None found.

**Status.** Used. The `interpretability-illusions-review` skill lists it among the illusions that a reviewer checks for. Open issue #3229 plans a learned one-dimensional direction as a ceiling for a pole, which is the method this paper tests.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 2. It downloaded both and converted them to plain text. It read these parts in the source's own words: the abstract, Section 1, Sections 3.4 to 4.4 with Table 1, and Sections 8 to 10. It also read the start of Sections 5 and 6. It read Sections 2, 3.1 to 3.3, 5.1 to 5.2, 6.2 to 7 and the appendices only by their headings. The figures are images and were not seen.

## Summary

**Claim.** Patching a learned subspace can change a model's output as if a feature had changed, without the model using that subspace. The patch can switch on a dormant pathway through a direction that is causally disconnected from the output. In MLP hidden activations this is likely wherever a feature passes through on its way between two components.

**Method.**

- **Mechanism.** Split a patched direction v in an MLP's hidden activations into v_null, in the kernel of the down-projection W_out, and v_row, the rest. v_null varies with the feature but can't affect the output. v_row affects the output but is dormant on real inputs. Patching along v sets v_row to values that real inputs don't give it.
- **IOI in GPT-2 small.** DAS learns one direction in the layer-8 MLP activations (v_MLP) and one in the layer-8 residual stream (v_resid), both at the last token. v_grad is the residual gradient of the Name Movers' attention difference. Patches swap the order of the two names.
- **Metric.** The fractional logit difference decrease (FLDD), with the logit difference of IO over S. Interchange accuracy is the share of patches that flip the answer.
- **Factual recall.** DAS directions in GPT-2 XL MLP layers, compared with rank-1 ROME edits.
- **Test for the illusion.** Patch v_row alone, and compare how the examples spread along v_row and v_null.

**Findings, as the source reports them.**

| Setting (Table 1, IOI, GPT-2 small) | FLDD | Interchange accuracy |
| --- | --- | --- |
| Full layer-8 MLP | −8% | 0.0% |
| v_MLP | 46.7% | 4.2% |
| v_MLP, row space only | 13.5% | 0.2% |
| v_MLP, null space only | 0% | 0.0% |
| Full residual stream | 123.6% | 54.8% |
| v_resid | 140.7% | 74.8% |
| v_resid, row space only | 127.5% | 63.1% |
| v_grad | 111.5% | 45.1% |

The clean logit difference is about 3.5 on average, and above 0 on more than 99% of examples (Section 4.3). For factual recall, DAS patches change the object (Section 6.1). The effect "disappears" with a patch of only the row-space part, or of the whole MLP activation.

## Where the claims go beyond the evidence

- **"Prevalent" rests on an argument.** The claim that every MLP layer on a feature's path holds an illusory subspace comes from a simple linear model and Section 7's evidence. It is not a count over many tasks or models.
- **What counts as illusory is a judgement.** The authors admit that a ground-truth explanation is "conceptually challenging" to define. In a rotated basis, the illusory direction can look meaningful (Appendix A.3).
- **Two models, two tasks.** The tests use GPT-2 small on IOI and GPT-2 XL on factual recall.
- **No intervals.** Table 1 gives point values, with no seeds or intervals over DAS runs.
- **Credit for the counterexample.** The authors show a faithful direction too, v_resid, and they advise against reading the paper as ruling out subspace patching.

## Use in this repo

- **A pole patch isn't the patch this paper warns about.** The illusion needs a direction chosen by optimising the patch's effect, with a large part in the kernel of W_out. A registry pole is one coordinate of the MLP activation, chosen before any patch. `causal.py` sets it to a value that the pole takes on the pair's other prompt. Our reading: the dormant-pathway route doesn't apply, though a pole's coordinate still has a part in that kernel.
- **#3229's DAS ceiling would meet the illusion.** That issue compares a pole's interchange accuracy with a learned one-dimensional DAS direction "for the same variable". If the direction is learned in the same MLP's activations, Table 1 shows how far it can overstate. v_MLP reaches 46.7% FLDD where the whole MLP gets −8%. The paper's advice fits: learn the direction in the residual stream, and patch its row-space part as a check. This page adds that to #3229 as a comment.
- **The illusions skill's summary is right in spirit.** It says patching "can activate a dormant pathway". The paper's case is a subspace inside a component. Patching the whole MLP showed no such effect.
- **The same link explains editing results.** Section 6 ties illusory patches to rank-1 ROME edits that work in layers where the fact isn't stored. [`does-localization-inform-editing.md`](does-localization-inform-editing.md) reviews that observation, and [`locating-editing-factual-associations.md`](locating-editing-factual-associations.md) reviews ROME.
- **Related pages.** [`parasite-features.md`](parasite-features.md) reviews a later illusion of learned alignment maps. [`pretty-linear-liars.md`](pretty-linear-liars.md) compares probes with DAS.
