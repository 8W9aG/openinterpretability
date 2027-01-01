# What Can Activation Patching Actually Establish? Reachable-State Geometry and the Limits of Mechanistic Evidence

**Citation.** Ankush Kadu, Ananth Kalyanasundaram and Aswanth Krishnan (QpiAI, India). "What Can Activation Patching Actually Establish? Reachable-State Geometry and the Limits of Mechanistic Evidence". [arXiv:2611.39166](https://arxiv.org/abs/2611.39166), version 1 of 28 November 2026. The arXiv comment says "Accepted as a poster at the NeurIPS 2026 Workshop TAE (Trust-AI-Eval)". The paper links its code and captures at [github.com/Ankush-kadu/activation-patching-reachable-state-geometry](https://github.com/Ankush-kadu/activation-patching-reachable-state-geometry). We found no funding statement. Appendix N says that language models "assisted with code, protocol drafting, algebraic checking, adversarial review, writing and literature search".

**Mismatch.** The main text names the model Qwen3.5-9B, and Appendix D names Qwen3.5-9B-Base.

**Status.** Used. #9978 measured the paper's four-point contrast at the corners that `joint_ablation` runs already ([`joint-ablation-contrast.md`](../analyses/joint-ablation-contrast.md)). On 32 of 60 sampled records with a redundancy ratio far from 1, the contrast was under 10% of the pole's effect. So `docs/PROTOCOL.md` no longer reads the ratio as masking.

**Read.** On 2026-12-08 a subagent read the whole HTML of version 1, with its appendices, and reported on it. This page's author, a model (Claude Opus 5.5), then downloaded the same HTML and converted it to plain text. It read these parts in the source's own words: the abstract, Section 1, Sections 3 to 7, and Appendices D, I, M and N. It read the starts of Section 2 and of Appendices A and G. Every number in the table below comes from that text. Nobody read the PDF or the code. The figures are images and were not seen.

## Summary

**Claim.** Patching one site at a time reaches only some of a model's internal states. It can't in general show whether a site's effect stays the same after another site changes. Two more interventions for each tested state measure that directly.

**Method.**

- **Reachable states.** For an edge A → B, patching A lets B recompute, and patching B leaves A clean. The states lie on two curves, or "arms". A term that is zero on both arms changes no single-site result.
- **Theory.** For idealised edges, the paper proves the lowest degree at which a polynomial interaction can hide. It is 2 for an affine edge and 5 for RMSNorm and LayerNorm. For softmax and gated edges, no polynomial hides.
- **Trained models.** 185 captures from GPT-2 small, Qwen3-8B and Qwen3.5-9B, on five tasks. A capture is one pair of attention-block outputs and one seed. Each site is one number: its projection on the difference of the two answer tokens' unembeddings. The hypotheses are cubic polynomials in the two numbers.
- **Visibility.** The energy of an interaction is its mean square over the states that a design reaches. The paper compares joint patching (256 states) with single-site patching (448 states). It estimates the interaction from the states, without readouts, on half of the rows, and scores it on the other half.
- **Four-point transport contrast.** Y(u, v) is the logit difference with A's output set to u and B's forced to v. A 0 stands for the clean output. T_C(u, v) = Y(u, v) − Y(u, 0) − Y(0, v) + Y(0, 0). It is zero at every tested state exactly when B's effect carries over.
- **IOI test.** T_C on 12 published pairs of heads in GPT-2 small, four S-Inhibition heads with three Name Movers. Controls are four early heads with the same Name Movers. A preregistered replication uses 24 new prompts from 8 templates.
- **Baselines.** 200 random directions for each capture, and two halves of the single-site design against each other. A re-run with another batch size gives the numerical floor.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Affine edges, cubic class (Section 3) | Single-site patching misses 30.0% of the dimensions with two sites and 71.4% with five |
| 185 captures (Section 4) | Single-site patching has full numerical rank in every capture, so it is never exactly blind |
| Interaction predicted from the edge (Section 4) | Over 10 times more energy under joint patching in 171 of 185 captures |
| The classical interaction, which ignores the edge (Section 4) | Over 10 times in 144 of 185 |
| Against random directions (Section 4) | Above the 95th percentile of 200 in 180 of 185. The cell medians of that percentile are 7.02 to 11.4. |
| IOI, exploratory, 31 captures (Section 5) | Median RMS of T_C 0.00709 logits. That is 2.62% of the Name Mover's typical effect and 0.427% of its swing, the range of its effect. |
| Largest \|T_C\| in a capture (Section 5) | Median 17.4% of the typical effect |
| IOI replication (Section 5) | RMS below 0.10 logits and below 1% of the swing in 8 of 8 templates |
| IOI replication, above 10 times the numerical floor (Section 5) | 281 of 281 published captures, and 111 of 268 control captures. The comparison is "unresolved". |
| Cubic model fitted on single-site data (Section 5) | RMS error in T_C of 7.45 logits, against 0.010 for a prediction of zero |
| Joint design with unmatched ranges (Section 6) | 105 of 185 captures seem to favour single-site patching somewhere. With matched ranges, 9 do. |

Section 7 gives a checklist. It asks authors to record the states and to match the ranges of two designs. It also asks them to run the contrast before they claim that an effect carries over.

## Where the claims go beyond the evidence

- **"More visible" is not "present".** The 171 of 185 is about how well a design could see an interaction, not about its size. The authors say that these results "do not say whether the network departs from additivity". Where they measured the departure, it was small.
- **The one measured edge supports reuse of single-site effects.** On the IOI pairs, the effect carries over closely in a typical capture. The paper has no trained model in which single-site patching led to a wrong circuit claim.
- **The threshold of 10 is close to chance for a random direction.** In some cells, the 95th percentile of random directions is above 10. The count of 180 of 185 is the stronger result.
- **The IOI test leaves out the edge's main route.** It forces the Name Mover's output. The published mechanism is that S-Inhibition heads change what the Name Mover attends to. The authors say that the design does not test this.
- **The abstract leaves out the open control.** It says that the replication met both size criteria. It does not say that the comparison with control heads was unresolved. The introduction and Section 5 call the whole result exploratory for that reason.
- **The replication does not test the 2.62%.** Its criteria use logits and the swing, not the typical effect. The authors say that the margin of 1% of the swing is looser in units of the typical effect. They set both margins after the exploratory analysis.
- **The main analysis is post hoc.** The authors collected and inspected the captures before they chose the analysis. The captures share prompts and tasks, and a screen on the readout chose them. The authors state each of these limits, and make no population claim.
- **One coordinate stands for a whole attention block.** An interaction outside that projection is not seen. The authors state this too. The contrast T_C has no such limit.
- **No MLP, no neuron and no untrained model.** Every site is an attention block or a head.

## Use in this repo

- **What a single-unit patch in a record can support.** `causal_metrics` (`harness/patching/causal.py`) patches one unit between the two prompts of a minimal pair. It ranks the |effect| against units of the same layer that change as much. That supports one claim: with the other units as they are on this prompt, this unit moves the output more than its peers. It does not support a claim that the effect stays the same after another unit changes. It also does not support adding the effects of several units. `docs/PROTOCOL.md` §4 makes neither claim, and it does not gate the scores.
- **The frozen patch is partly a clamped one.** The causal metrics pin the output of every later MLP to its value in the unpatched run. In the paper's terms, those MLPs are clamped and attention recomputes. So the score is neither the total effect nor the direct effect. The paper's point holds for both designs: each one misses interactions.
- **Our verdicts on poles rest on other evidence.** The decision rule for a neuron pole tests when it fires, on the reviewer's probes. Patching is recorded only, so this paper puts no VERIFIED pole in doubt.
- **Circuits and answers intervene on sets.** The circuit rule ablates all members at once. The answer rule ablates and patches the whole route at once. Those are joint interventions, so a verdict on the set does not assume that its units' effects add. Neither rule tests how two members interact. A story about single members that uses their single effects still needs that assumption.
- **Growing a circuit does assume it.** `circuits propose` ranks units by attribution patching, a first-order estimate for one unit at a time. It can miss a unit that matters only together with another. The gates then test the set that it found, not the units that it missed.
- **Does it hold for MLP neurons?** The paper has no data on them. The definition of T_C is the same for any two sites, so the argument carries over. The sizes do not. Two neurons of one layer have no edge between them: neither recomputes when the other changes. Their writes to the residual stream add exactly. An interaction can come only from what follows, such as later layers and the final norm.
- **Joint ablation runs the four corners already.** `joint_ablation` (`harness/readouts/covariance.py`) runs each prompt clean, without the pole, without up to 3 partners, and without both. The partners are in the pole's layer, so these are the four points of T_C. The contrast would need no extra forward pass there. For a new pair of units, it needs two more readouts for each state, as the paper says. That is cheap enough to run here.
- **But the stored numbers are KLs, and a KL doesn't add.** The redundancy ratio is (KL together − KL partners) / KL alone. For small changes, a KL grows with the square of the logit change. Two changes that only add, in the same direction, thus give a ratio above 1 with no interaction. `docs/PROTOCOL.md` reads a ratio above 1 as partners that mask the pole. That reading needs the contrast in logits as well. This is our argument, not the paper's.
- **What the stored ratios look like.** On 2026-12-08, 5,690 verdicts on 3,523 poles had a ratio. The median is 1.01, and the middle half is 0.89 to 1.16. In 2,410 of them (42%) the ratio is within 0.1 of 1. It is above 2 in 255 (4%) and below 0.5 in 423 (7%). So most poles add about as much KL with their partners gone as alone. The tails are where #9978 matters. #3535 uses this ratio as its causal target, so it has the same problem.
- **The numerical floor is a good habit to copy.** Most of the paper's control contrasts were not clearly above float32 noise. A pole's effect is often small too, and a difference of four readouts is noisier than one. #9978 asks for a re-run with another batch composition.
- **The skill.** `activation-patching-practice` covers metrics, corruption and self-repair, but not whether an effect carries over. #9978 adds that point.
- **No question for the maintainer.** The decision rule does not change.
- **Related pages.** [`activation-patching-how-to.md`](activation-patching-how-to.md) shows how AND and OR structure hides parts from one direction of patching, which is a case of the same problem. [`activation-patching-best-practices.md`](activation-patching-best-practices.md) covers metrics and corruptions. [`subspace-patching-illusion.md`](subspace-patching-illusion.md) is about patches that reach states the model does not use. [`hydra-effect.md`](hydra-effect.md) and [`self-repair-explorations.md`](self-repair-explorations.md) review the recomputation that the frozen patch blocks in part.
