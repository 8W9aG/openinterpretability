# Scalable Binary Attribution via Dual-Shell Optimization and Trajectory Readout

**Citation.** The authors are Zihan Gu (Institute of Information Engineering, Chinese Academy of Sciences, and University of Chinese Academy of Sciences) and five others. They are Jiangcan Jia (East China Normal University) and Junchi Zhang (Fudan University). Then come Lulu Zhao and Wenbo Su (Alibaba Group), and Hua Zhang (IIE CAS and UCAS). The title is "Scalable Binary Attribution via Dual-Shell Optimization and Trajectory Readout". [arXiv:2612.21602](https://arxiv.org/abs/2612.21602), version 1 of 14 December 2026, the only version. Preprint, no venue given. The paper uses the ICML template, but it claims no acceptance. It links no code or data, and states no funding. Its AI-use statement says that the authors used large language models "solely for translation, language polishing, and text or code refactoring".

**Status.** Not applicable. The method trains a ranking of units with many gradient steps on a GPU, and the authors release no code. The repo ranks units with one attribution-patching pass, and it checks that ranking against exact effects. The paper gives no reason to replace that pass for our uses (*Use in this repo*).

**Read.** On 2026-12-16 a model (Claude Opus 5.5) downloaded the HTML of version 1 and converted it to plain text, with the equations as LaTeX. It read these parts in the source's own text: the abstract, Sections 1 to 5, the limitations, and the AI-use and impact statements. It also read Appendix B.2 to B.5 and Tables 1 to 5, 7 to 9 and 11. This page's author then checked the quotes and Table 1's row values against that text. Appendix A (the proofs), Appendix B.1 and Tables 10 and 12 to 16 were only skimmed. The figures are images and were not seen, so no value here comes from a plot. Bold type in the tables was lost, so "best" in a table is our reading.

## Summary

**Claim.** Attribution should search strictly binary masks: it keeps or patches each unit, and never scales one by a fraction. Antipode learns one ranking of the units from gradients at two binary masks. It "ranks first on ten of twelve benchmarks, achieving 98.5% of the best score on average".

**Method.**

- **Intervention.** "m_i=1 retains unit i's clean activation and m_i=0 substitutes its cached counterfactual activation". For parameter tasks, a unit is a slice of weights that switches between the base and the fine-tuned values.
- **Dual-shell step.** One noise draw perturbs the ranking scores in opposite directions. That gives a sparse top-k mask and a denser mask. The motivation: when two units interact through a product, one unit's gradient "vanishes whenever the other is off". The denser mask turns the missing unit on. Gradients at both masks update the shared scores.
- **Trajectory readout.** Up to five candidate rankings come from the optimisation: the final one, an average, and three others. Forward passes on "disjoint D_val" choose one, which then serves for every test sparsity.
- **Units and models.** IOI on GPT-2 small, as nodes (156 or 157) and as edges (about 32,000). Subject–verb agreement over all MLP neurons of Llama-3.1-8B (2,752,512) and Qwen3.5-9B (1,966,080). A toy two-layer ReLU network (16,384). Weight slices of Llama-1B and Qwen-9B fine-tunes, for supervised fine-tuning (SFT) recovery. Weight slices of RL fine-tunes, to remove trained identity and refusal habits.
- **Metrics.** CPR (IOI), faithfulness (agreement), precision at 0.9 (toy), test cross-entropy (SFT), reward and StrongREJECT (RL). Each is an area over a log grid of sparsities. Controls include CMD, the distance from the full model's behaviour, and units needed for 50% accuracy (k50).
- **Baselines.** Ten methods in the main table, among them Random, Magnitude, integrated gradients, L0 pruning, DBM and MAttr (Arora et al., 2026), a learned mask ranking. The IOI appendix adds 21 node baselines, among them AtP, AtP\*, EAP-IG and RelP. The paper cites ACDC but doesn't run it.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| All 12 benchmarks (abstract, Section 4.2) | First on 10 of 12. 98.5% of the best score on average, 8.4 points above MAttr |
| Benchmarks it loses (Section 4.2) | EG is higher on identity RL (Llama-1B). DBM is higher on refusal RL (Qwen-9B) |
| IOI nodes, GPT-2 small, CPR (Table 1) | 1.8432 against MAttr 1.8365 and Random 0.2943 |
| IOI edges, 0.1% of edges kept (Section 4) | Accuracy 58.1 points above MAttr (29 edges). 92.1 points at 0.2% (61 edges) |
| Agreement, Llama-3.1-8B neurons (Section 1) | 50% accuracy "with 91 neurons versus 631 for MAttr" |
| Agreement faithfulness (Section 4) | 7.8% above MAttr on Llama-3.1-8B, 47.9% on Qwen3.5-9B |
| Toy interference network, precision at 0.9 (Table 1) | 0.8182 against MAttr 0.7159 |
| Cost, all twelve benchmarks (Section 4.4) | 4.89 h against 5.28 h for MAttr |

## Where the claims go beyond the evidence

- **Single runs.** The authors say so: "Main tables report single runs". The paper gives no seeds, intervals or significance tests. On IOI nodes the lead over MAttr is under 0.4%, which one run can't separate from noise.
- **High CPR with a large overshoot.** The authors warn that "unbounded ratios (CPR, Faith) must be read with accuracy and capability controls". Our reading of the IOI appendix tables: Antipode's CMD is about 0.98 on nodes and about 9 on edges. AtP\* has a CMD of 0.1994 on nodes. So the circuits that Antipode finds push the metric far past the full model's value, not to it.
- **The 91 against 631 contrast picks its comparator.** In our reading of the appendix, several gradient baselines, RelP among them, reach 50% accuracy with 155 to 174 neurons. The text compares Antipode only with MAttr's 631.
- **Small validation sets.** The readout chooses on 16 to 64 examples outside IOI. It chose a ranking other than the final one at 30 of 48 checkpoints, so this choice carries much of the result.
- **Baselines tuned less clearly.** Antipode's settings are "fixed per-track presets set prior to held-out evaluation". The paper doesn't say how the authors tuned the baselines. L0 pruning "reports its strongest sparsity", a choice made on the results.
- **No code.** The paper gives no code or data link, so no one can reproduce a number.
- **A located edit is not a safe edit.** The authors say "locating a compact edit does not imply deploying the modified model is safe". They report GSM8K, MMLU and IFEval as capability controls.

## Use in this repo

- **The repo ranks units with one gradient pass, and checks it.** `attribution` in `openinterpretability/harness/patching/circuit_measures.py` scores each neuron and head with attribution patching, and `grow` adds the highest absolute scores. [`docs/analyses/pole-effects.md`](../analyses/pole-effects.md) checks the estimate on 60 poles per model. Its Spearman correlation with the exact effect is 0.97 on GPT-2 small and 0.85 on Qwen2.5-0.5B. The paper doesn't show that a learned mask ranks single poles better than that.
- **The paper's own controls favour AtP\* on CMD.** On IOI nodes, AtP\* has the best CMD in our reading, and Antipode's circuits overshoot. Circuit growth here aims at a circuit that behaves as the full model does, so CMD is the measure that matters to us. [`atp-star.md`](atp-star.md) reviews AtP\*.
- **The interaction argument applies, but the repo already measures it.** A unit whose effect needs a partner unit gets a small gradient while the partner is off. The repo verifies circuit members and VERIFIED claims by exact patching, not by gradients alone. So a gradient false negative costs a missed unit, not a wrong claim.
- **The registry's draws must stay random.** The registry statistics need random draws of units, not draws from a trained ranking (`docs/analyses/pole-effects.md`, *Use*). A better ranking would only help choose units for circuits and fixes.
- **The fix planner doesn't rank units.** The planner in `openinterpretability/fix/plan.py` fits whole sites: the fact layers' MLPs, every MLP, random head sets and a new layer. It controls each with random units of the same size. The paper's parameter track keeps or drops slices of a fine-tuning's weight change. That is a way to shrink a fit after training, which the planner doesn't do. Its own warning, that a located edit is not shown safe, matches why the planner measures interference on ordinary text (#4784, #5220).
- **No follow-up.** #3582 already compares a different attribution method (RelP) with the repo's one in circuit growth. Antipode needs many optimisation steps on a GPU for each task, and it has no released code. If code appears, a test on circuit growth would need CMD as well as CPR, and seeds.
- **Related pages.** [`attribution-patching.md`](attribution-patching.md) reviews edge attribution patching, [`acdc.md`](acdc.md) reviews ACDC, and [`neuron-basis-circuits.md`](neuron-basis-circuits.md) reviews RelP and the MIB benchmark.
