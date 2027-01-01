# Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small

**Citation.** Kevin Wang, Alexandre Variengien, Arthur Conmy and Buck Shlegeris (Redwood Research), and Jacob Steinhardt (UC Berkeley). "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small". [arXiv:2211.00593](https://arxiv.org/abs/2211.00593), version 1 of 1 November 2022, the only version. The arXiv page gives no venue, so: preprint, no venue given. Code is at [github.com/redwoodresearch/Easy-Transformer](https://github.com/redwoodresearch/Easy-Transformer). The text states no funding.

**Mismatch.** Later papers in this batch cite it as "Wang et al. (2023)". That suggests a 2023 venue, which the arXiv page doesn't name. Within the paper, Section 4.3 gives the naive circuit "a faithfulness score of 0.1, comparable to the full circuit". Section 4 gives the full circuit's gap as 0.46.

**Status.** Used. `docs/circuits-and-hubs.md` cites it for the circuit review. The `attention-head-audit` skill takes its head classes as the model for head audits. `scripts/circuit_study.py` uses name copying, the IOI task, as a hard negative for circuits.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 1. It downloaded both and converted them to plain text. It read the abstract and Sections 1 to 5 in the source's own words. It read the appendices only by their headings. The figures are images and were not seen, so no value here comes from a plot.

## Summary

**Claim.** GPT-2 small solves indirect object identification with a circuit of 26 attention heads in 7 classes. Duplicate Token, Induction and Previous Token heads mark the repeated name. S-Inhibition heads pass that on, and Name Mover heads copy the remaining name. Three criteria, faithfulness, completeness and minimality, support the account but show gaps.

**Method.**

- **Task.** Sentences like "When Mary and John went to the store, John gave a drink to", from 15 templates with single-token names (p_IOI). The answer is the indirect object (IO), not the subject (S).
- **Metric.** The logit difference between IO and S, and the IO probability.
- **Knockouts.** Mean ablation over p_ABC, the same templates with three unrelated names, averaged per template. A circuit's function is the model with every other node knocked out.
- **Path patching.** Patch one head's paths to chosen receivers with its p_ABC activation, and recompute the rest. Trace back from the logits to the Name Movers' queries, then to the S-Inhibition values.
- **Checks.** Attention patterns, OV copy scores, and tests on repeated random tokens for induction and duplicate-token behaviour.
- **Validation.** Faithfulness |F(M) − F(C)|. Completeness: for subsets K of the circuit, |F(C∖K) − F(M∖K)|, with K random, a whole class or chosen greedily. Minimality: each node must matter after some set K is knocked out. A naive circuit is the baseline.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| GPT-2 small on p_IOI, 100,000 examples (Section 2) | Mean logit difference 3.56, IO over S 99.3% of the time, mean IO probability 49% |
| Circuit size (Section 1) | 26 heads, 1.1% of the (head, token position) pairs |
| Name Movers 9.6, 9.9, 10.0 (Section 3.1) | Attention to IO averages 0.59. Copy scores above 95%, against under 20% for an average head. |
| Negative Name Movers 10.7, 11.10 (Section 3.1) | Negative copy score 98%, against 12% for an average head |
| Position against token signal (Section 3.3) | Patching Induction and Duplicate Token outputs with changed positions gives at least 88% of the S-Inhibition drop. Changed tokens at the same positions give less than 8%. |
| All Name Movers knocked out (Section 3.4) | Only a 5% drop in logit difference. Eight Backup Name Movers take over. |
| Faithfulness (Section 4) | |F(M) − F(C)| = 0.46, so the circuit keeps 87% of 3.56 |
| Completeness, greedy K (Section 4.1) | Incompleteness up to 3.09, 87% of the logit difference. Random and class-wise K looked complete. |
| Minimality (Section 4.2) | Every node has at least 1% of the logit difference, with a chosen K |
| Adversarial IO repeat (Section 4.4) | Logit difference 1.23, S preferred 23.4% of the time. The control with S repeated: 3.64 and 0.4%. |

## Where the claims go beyond the evidence

- **The circuit fails its own hardest test.** Greedy sets reach 87% incompleteness, and the authors say the circuit "fails to pass the most challenging tests". The title's "a circuit" is faithful but not complete.
- **MLPs are left out.** No experiment intervenes on MLPs, layer norms or embeddings. Knocking out all MLPs after the first breaks the task (Appendix J, by its heading). So the circuit of heads isn't the whole computation.
- **One model, one template family.** The tests are on GPT-2 small, with 15 templates. A first look at GPT-2 medium found "more complex behavior".
- **Ablation choices shape the circuit.** Mean ablation over p_ABC, per template, decides what "knocked out" means. The paper doesn't compare it with resample ablation.
- **No intervals.** Most numbers are averages without intervals or tests. One plot reports a correlation with N = 500.
- **Missing checks are stated.** The authors list the weight-level checks of Duplicate Token and Induction heads that they skipped "due to time constraints". The dropout explanation of backup heads is a hypothesis.

## Use in this repo

- **The head audit borrows its head classes.** The `attention-head-audit` skill names the Name Mover, S-Inhibition and Duplicate Token heads. Head scans record previous-token, duplicate-token and induction scores on repeated random tokens (`docs/PROTOCOL.md` §3, `harness/heads.py`). The paper's own checks of Duplicate Token and Induction heads use the same kind of sequences.
- **The OV lens has a copy score of its own.** The paper counts how often a name lands in the top 5 logits after the OV map, with "less than 20%" for an average head. `HeadProfile.ov_lens` gives a copying score and own-token shares in the top and bottom 10 (`harness/readouts/ov_lens.py`, the `attention-head-audit` skill). The two are not the same number, so the paper's thresholds don't carry over.
- **The circuits doc misdescribes the review.** `docs/circuits-and-hubs.md` says the review uses "path patching (Wang et al., 2022)" and resample ablation. `harness/patching/circuit_measures.py` and `docs/PROTOCOL.md` §4 mean-ablate units to their mean over the task's prompts. That matches this paper's knockouts, not its path patching. Follow-up #8879 fixes the text.
- **The circuit rule has faithfulness and necessity, but not completeness.** The rule gates necessity against random member sets and specificity on other tasks. It records faithfulness without a gate. It has no completeness test, and Section 3.4 shows why that matters: backups take over when members are knocked out. Our reading: a member set with strong backups outside it can pass the gates.
- **Question for the maintainer, recorded on this page only.** Should circuit experiments report an incompleteness score, |F(C∖K) − F(M∖K)| over class-wise or random K? Gating on it would change the circuit rule and need a `CIRCUIT_PROTOCOL_VERSION` bump.
- **Name copying is a hard negative.** `scripts/circuit_study.py` builds IOI-style pairs as a task that a circuit shouldn't carry. The circuit pilot's clean metric on it is 6.10 for GPT-2 (`docs/analyses/circuit-pilot.md`). The paper's 3.56 is over its own templates, so the two aren't comparable.
- **Related pages.** [`acdc.md`](acdc.md) reviews automatic recovery of this circuit. [`copy-suppression-head.md`](copy-suppression-head.md) reviews L10H7, which the paper calls a Negative Name Mover. [`causally-grounded-explanations.md`](causally-grounded-explanations.md) reviews a thesis on six of its heads.
