# Towards Automated Circuit Discovery for Mechanistic Interpretability (ACDC)

**Citation.** Arthur Conmy (independent, work partly at Redwood Research), Augustine N. Mavor-Parker (UCL), Aengus Lynch (UCL), Stefan Heimersheim (University of Cambridge) and Adrià Garriga-Alonso (FAR AI). "Towards Automated Circuit Discovery for Mechanistic Interpretability". [arXiv:2304.14997](https://arxiv.org/abs/2304.14997), version 1 of 28 April 2023, revised to version 4 on 28 October 2023. The arXiv comment says "NeurIPS 2023 Spotlight". Code is at [github.com/ArthurConmy/Automatic-Circuit-Discovery](https://github.com/ArthurConmy/Automatic-Circuit-Discovery). The work was supported by Redwood Research's REMIX program, with compute from Hofvarpnir Studios, FAR AI and Conjecture.

**Mismatch.** None in the citation.

**Status.** Not applicable. The repo grows circuits by attribution patching over nodes, and runs no edge-pruning search like ACDC (`harness/patching/circuit_measures.py`). The `attention-head-audit` skill lists the paper as background only.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 4. It downloaded both and converted them to plain text. It read the abstract and Sections 1 to 7 in the source's own words, and Appendices D and E in part. The AUC values of Tables 2 and 3 didn't come through in the HTML, so this page gives none. The figures are images and were not seen.

## Summary

**Claim.** Circuit research follows a common workflow, and its patching step can be automated. ACDC prunes a model's computational graph edge by edge, and recovers most of several circuits found by hand.

**Method.**

- **ACDC.** Visit nodes from the output back to the input. For each edge into a node, patch it with its activation on a corrupted input. Remove it for good if the KL divergence to the full model rises by less than a threshold τ.
- **Baselines.** Subnetwork Probing (SP) and Head Importance Score for Pruning (HISP), both changed to use corrupted activations.
- **Tasks.** IOI, Greater-Than and Python docstrings in transformer language models (GPT-2 Small for the first two). Two tracr-compiled programs, and induction in a small transformer.
- **Evaluation.** ROC curves of edges against circuits found by earlier work. For induction, KL divergence on held-out data against the number of edges. As a null, a "reset network" with its weights re-initialised.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Greater-Than, GPT-2 Small (abstract) | ACDC finds 5 of the 5 component types. It keeps 68 of the 32,000 edges, all found by earlier work by hand. |
| ROC across tasks (Section 4.1) | ACDC's AUC beats SP and HISP on IOI, Greater-Than and tracr-reverse. The authors say that ACDC "fails at some settings". |
| tracr tasks (Section 4.1) | Poor with corrupted activations, but the circuit is "perfectly recovered" with zero activations at any τ > 0 |
| IOI with logit difference (Section 4.1) | Negative heads are not recovered. With KL, they appear only at very small thresholds. |
| Size of a reference circuit (Section 4.1) | The IOI circuit has 1041 edges, and the full model "more than an order of magnitude more" |
| Induction (Section 4.2) | Above 20 edges, every point on the Pareto front of KL against edges comes from ACDC |
| Reset networks (Section 4.2) | All methods reach a lower KL on the trained network. HISP and SP can also fit the reset network. |
| Parent order (Section 3) | In one case the order in which ACDC visits parents changed the result |

## Where the claims go beyond the evidence

- **The ground truth is itself uncertain.** The authors say the reference circuits "are likely to have included extraneous edges and miss more important edges". So the ROC curves are only as good as the earlier manual work.
- **Results depend on the settings.** The authors report that the methods are "very sensitive" to the corrupted distribution, the metric and the threshold. A single method or setting doesn't win everywhere.
- **Thresholds are swept on the reference.** The ROC sweeps τ over its range. A user without a reference circuit has no way to choose τ, and the paper gives none.
- **No intervals.** The AUCs and KL curves come from single runs, with no seeds or intervals.
- **Credit for the null.** The reset-network test is a random-weight baseline that most circuit papers lack.

## Use in this repo

- **The repo's circuits come from a different search.** A circuit's members are a wiring cluster grown by attribution patching on the task (`grow` in `harness/patching/circuit_measures.py`), not by pruning edges. Syed, Rager and Conmy (2023) found that edge attribution patching beats ACDC's AUC when averaged over three of these tasks, though not on docstrings ([`attribution-patching.md`](attribution-patching.md)). Our reading: that result, not ACDC, is what the repo builds on.
- **The repo's units are nodes, not edges.** The circuit rule ablates member neurons and heads to their mean over the task's prompts (`docs/PROTOCOL.md` §4, *Circuits*). Edges appear only in each unit's wiring. ACDC's graph of edges between heads and MLP layers doesn't match.
- **Its warnings apply to the circuit rule.** Methods that optimise one metric miss negative components. The repo's circuit metric is a logit difference, as in ACDC's IOI runs that missed the negative heads. Growth ranks by |attribution|, so a harmful unit can join. The gates score only the members' summed effect, so a negative member lowers necessity.
- **The reset network matches a repo null.** ACDC's random-weight network asks whether a method finds structure that isn't there. [`random-transformers-autointerp.md`](random-transformers-autointerp.md) and #5758 ask the same of explanation scores. The circuit rule's null is random member sets in the trained model, which is a different question.
- **No follow-up issue.** No open plan would use ACDC.
- **Related pages.** [`ioi-circuit.md`](ioi-circuit.md) reviews the IOI circuit that ACDC tries to recover. [`activation-patching-how-to.md`](activation-patching-how-to.md) reviews the patching directions.
