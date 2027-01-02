# Spectral Unforgetting

**Citation.** Aarash Abro (Zeta Labs) and Muhammad Tahir (Lahore University of Management Sciences). "Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining". [arXiv:2605.20296](https://arxiv.org/abs/2605.20296) [cs.LG, cs.AI], version 1 of 19 May 2026 and version 2 of 22 December 2026. The summary below is of version 1, and *Version 2* gives what changed. Preprint, no venue given. The licence is CC BY 4.0. Code is at [BrickleRex/dghard](https://github.com/BrickleRex/dghard), which we didn't read. The datasets are named by their Hugging Face identifiers in Appendix D. We found no funding statement and no disclosure of tool use. GPT-4o and GPT-4o-mini judge the safety benchmarks.

**Status.** Used. `papers/spectral-cut-keep/` (#7491) applied DG-Hard to all 197 in-scope matrices of Qwen2.5-1.5B's base-to-instruct update. It tested all 120 standing explanations beside the weight average, the dropped bulk, and random cuts. DG-Hard kept 12.7% of singular directions and 78.4% of the Frobenius norm. Its corpus KL divergence from instruct was 0.0059 nats, against 0.0129 for the weight average. Yet DG-Hard still broke 8 of 120 explanations, against 11 for instruct (3 recovered, 0 new, McNemar p = 0.25). The dropped bulk alone broke only 2 (p = 0.012 against instruct). The fix campaign (#5220) could still consider the method, but the maintainer designs the campaign, so this page reports evidence only. No code, skill or protocol here depends on the paper. `papers/spectral-cut-narrow/` (#16312) repeated the test on three narrow fine-tunes of Qwen2.5-0.5B, the setting of this paper. DG-Hard recovered 5 of 91 broken explanations, because it kept 96% of the change's norm. A threshold 16 times higher recovered 70.

**Read.** On 2026-11-29 a `web-fetch` subagent read the abstract page and the HTML of version 1 for this page's author, a model (Claude Opus 5.5). It read the source's own text for the abstract, Sections 1 to 5 and the references. It also read Appendices A to H and I.1 to I.2, and Tables 1 to 19. The end of Appendix I.3, with Tables 20 and 21, came back only as a summary. We didn't see the figures, only their captions, or the PDF. Quotes were capped at 125 characters.

## Summary

**Claim.** A full fine-tune's weight change is a low-rank signal plus noise that looks like random matrix noise. The method keeps only the singular values of each matrix's change above a closed-form threshold, and drops the rest. That undoes most of the damage that the fine-tune does to held-out skills. It also keeps most of the fine-tune's gains. It needs only the two checkpoints, no data and no retraining.

**Method.**

- **The cut (DG-Hard).** For each weight matrix with at least 1,024 entries, the change is $\Delta = W_{\text{ft}} - W_{\text{base}}$. The method takes its SVD and estimates the noise level from the median singular value. It keeps the singular values above Gavish and Donoho's optimal hard threshold for the matrix's aspect ratio $\beta$. For a square matrix that is about 2.858 times the median singular value. The new weights are $W_{\text{base}} + \Delta^*$, where $\Delta^*$ is the kept part. Biases and norm scales keep their fine-tuned values. The paper says that the method has "no tuning knobs and uses no calibration data".
- **Models and fine-tunes.** Qwen3.5-4B, in thinking mode, and Llama-3.2-3B-Instruct. Each is fine-tuned in full on one of seven tasks: RTE, StrategyQA, ReClor, BoolQ, MedQA, WikiQA and Winogrande. The fine-tunes run for 3 epochs at a learning rate of $1 \times 10^{-5}$. That makes 14 fine-tunes, each with one seed.
- **Held-out skills.** Nine benchmarks in two groups. Knowledge is MMLU, TriviaQA and TruthfulQA. Cognition is ARC-Challenge, GSM8K, HellaSwag, IFEval, Math-500 and MNLI. Safety is HarmBench, XSTest and StrongREJECT, scored by GPT-4o-family judges.
- **The scores.** Each (model, task, benchmark) triple is *damaged* if the fine-tune lost 3 points or more, *improved* if it gained 3 or more, and *unchanged* otherwise. Of the 126 triples, 30 are damaged, 55 improved and 41 unchanged.
  - *Clean-up* is the harmonic mean of the share of the damage healed and of the unchanged triples kept within 3 points of the base model.
  - *Retention* is the harmonic mean of the share of the gains kept and of the on-task accuracy kept.
  - *Combined*, the ranking score, is the harmonic mean of the two. The authors define these scores.
- **Baselines.** Training-time: L1 regularisation, LoRA (rank 16), CoFi-Tune and V-SoftMask, the authors' reproduction of DAS. Post-hoc: WiSE-FT at $\alpha$ = 0.5 and FAPM. TIES, DARE and task arithmetic appear only in Appendix I.3, on two fine-tunes.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Combined | All 126 triples (Table 1) | DG-Hard 83.3, WiSE-FT 76.4, L1 66.7, CoFi-Tune 41.7, V-SoftMask 39.7, LoRA 16.3, FAPM 0.0 |
| Damage healed | Same | DG-Hard 80.9%, WiSE-FT 76.3%, FAPM 86.9% |
| Gains kept | Same | DG-Hard 73.1%, WiSE-FT 55.8%, FAPM −6.2% |
| On-task accuracy kept | Same | DG-Hard 97.3%, WiSE-FT 97.5% |
| Combined, Cognition and Knowledge | Table 13 | Cognition: DG-Hard 82.1, WiSE-FT 66.8. Knowledge: 84.8 against 83.7 |
| Damage healed, by size of the damage | Table 3 | DG-Hard leads only for 3–10 points of damage (74.6% against 65.1%, n = 19). WiSE-FT is higher on the three larger buckets (n = 7, 3 and 1) |
| Best method per fine-tune | Table 10 | DG-Hard 7, WiSE-FT 4, ties 3, of 14 |
| One matrix | Llama-3.2-3B, layer 14 `up_proj` (Figure 4) | 30 of 3,072 singular values kept |
| Layer classes alone | Qwen + Winogrande (Table 18) | Combined: all matrices 72.6, MLP only 73.7, attention only 0.0 |
| Safety | 6 fine-tunes (Table 4) | HarmBench refusal moves back toward the base model in 4 of 6. For Qwen + MedQA it falls to 91.5, against 95.0 at the base and 99.5 after the fine-tune |

**Where the claims go beyond the evidence.**

- **One seed, and no test between methods.** Every fine-tune has one seed. The ± values in the tables aren't defined in the text that we read, and no test compares DG-Hard with WiSE-FT. The 3-point cut is set against a drift floor of about 1 point, and the paper doesn't say how that floor was measured.
- **The same benchmarks sort and score.** A triple is called damaged or improved from the benchmarks that then score the method. So regression to the mean favours any method that moves the model back toward its base.
- **The lead rests on gains kept.** DG-Hard heals about as much damage as WiSE-FT, and less at large damage (Table 3). Its Combined lead comes from keeping more of the gains, 73.1% against 55.8%. WiSE-FT was run at one $\alpha$ only.
- **The noise model is checked on one matrix.** The text says that the signal-and-noise split was checked "layer-locally", but Appendix A shows one matrix. No control replaces the dropped part with a random matrix of the same spectrum, and none drops a random set of singular directions.
- **"No tuning knobs" holds only for the main runs.** Appendix I uses a "scale = 1.0" setting and a matched point at $r$ = 0.5.
- **Inconsistencies.**
  - Section 3.4 prints "22 models × 77 tasks × 99 benchmarks" for 2 × 7 × 9.
  - Section 4.2's per-cell counts are garbled, and Table 10 gives 7, 4 and 3.
  - Tables 14–15 give Combined scores that differ from Tables 18–21 for the same fine-tunes: 0.7592 against 72.6 for Qwen + Winogrande.
  - The abstract says that the method "restores" safety on three axes, but Table 4 has cells that move away from the base model.
- **Small models and narrow fine-tunes.** The models have 3–4B parameters, and each fine-tune is one task. The authors state one limit themselves: components with little spectral energy are dropped "regardless of semantic importance".

## Version 2

Version 2 of 22 December 2026 reruns the comparison with new scores and adds spectral controls. A model (Claude Opus 5.6) read the HTML of version 2 on 2027-01-02. It read Section 4.4, Tables 1, 2, 6 and 13, Appendices A and D.5, and the limitations. It did not read the other parts again.

| Result | Setting | Value |
| --- | --- | --- |
| Damage healed | All 14 fine-tunes (Table 1) | DG-Hard 85.4%, WiSE-FT 84.8% |
| Gains kept | Same | DG-Hard 78.5%, WiSE-FT 59.4% |
| What DG-Hard keeps | Mean over the matrices of each fine-tune (Table 6) | About 3% of the rank and 15.5% of the energy, with a range of 10.3% to 21.9% |
| Smooth shrinkage ("DG-soft") | Table 2 | Heals 88.8%, keeps 65.6% of the gains. Combined 83.4, against 86.1 for DG-Hard |
| Fixed share of the energy | 15% and 90% (Table 2) | Combined 87.9 and 43.1. The 90% cut heals only 16.1% |
| The dropped bulk alone | Table 2 | Heals 84.7%, and keeps 35.5% of the gains |

- **Two of the gaps above are now filled.** Version 2 reports what the cut keeps for every fine-tune, and it runs the dropped part alone. It still has one seed for each fine-tune, one WiSE-FT step and no random set of directions.
- **Healing follows the size of the cut.** The authors write that "healing follows from removing a large part of the update, whichever part". So a cut that keeps most of the energy is not expected to heal.
- **The closed-form threshold is not clearly the best rule.** The authors call DG-Hard and the best fixed-rank and fixed-energy cuts "statistically level".

## Use in this repo

- **The repo measures the same kind of damage at the grain of units.** The paper counts benchmark points. `papers/sequential-tuning/` counts explanations. A narrow fine-tune of Qwen2.5-0.5B on SST-2 alone breaks 66 of 362 VERIFIED explanations, about as many as the instruction tune breaks (62). After three narrow stages, 74% keep. So the paper's question has a unit-level form here: does the cut bring back the explanations that a fine-tune breaks?
- **The weight average didn't bring them back.** `papers/weight-average-keep/` moved Qwen2.5-1.5B along the line from base to instruct. The full change breaks 11 of 80 explanations, and the average at $\alpha$ = 0.5, which is WiSE-FT, still breaks 7. It brings back only 5 of the 11 (paired $p$ = 0.22). The paper reports that WiSE-FT heals about as much benchmark damage as DG-Hard. So that result alone doesn't predict that the cut will do better on explanations. The cut differs in kind, because it keeps the change's large directions in full and drops the rest. #7491 runs it in the same harness.
- **A random change of the same size breaks about as much.** `papers/random-change-keep/` added a Gaussian change with the instruct change's norm to every matrix of Qwen2.5-0.5B. It kept 296 to 301 of 361 explanations, against 298 for the instruct change. The same poles flip. That fits the paper's noise model: if most of a change's norm is noise-like, its damage to explanations may track its size, not its content. On Qwen2.5-1.5B, though, random changes barely move the activations, so the instruct change is not noise there. The step from benchmark damage to explanation damage is ours, not the paper's.
- **Related methods.** `task-singular-vectors.md` also cuts each layer's task change to its top singular vectors, to reduce interference when merging. `wise-ft.md` is the average that the paper compares with. `lora-low-rank-adaptation.md` constrains the change to low rank before training. This paper applies the rank cut after training.
- **No units in the source.** The paper reads no neuron, feature or probe. It can't say what the dropped part of the change did inside the model.
