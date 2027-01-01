# Conformal Language Modeling

**Citation.** Victor Quach, Adam Fisch, Tal Schuster, Adam Yala, Jae Ho Sohn, Tommi Jaakkola and Regina Barzilay. Affiliations: CSAIL, MIT (Quach, Fisch, Jaakkola, Barzilay), Google Research (Schuster), UC Berkeley (Yala) and UCSF (Yala, Sohn). Quach and Fisch share equal contribution, and Fisch is now at Google DeepMind. "Conformal Language Modeling". Published as a conference paper at ICLR 2024. arXiv:2306.10193, version v2, 1 June 2024 (v1, 16 June 2023). [Paper](https://arxiv.org/abs/2306.10193). Code: [Varal7/conformal-language-modeling](https://github.com/Varal7/conformal-language-modeling). The paper includes no acknowledgements section and states no funding disclosures. Appendix F reports compute on 8 RTX A6000 GPUs and 64 TPUv4 chips with HuggingFace Transformers.

**Mismatch.** The arXiv abstract writes "Tommi S. Jaakkola", while the PDF, HTML and LaTeX omit the middle initial. The arXiv HTML drops the ICLR 2024 header shown on every PDF page. Appendix F still writes that the code will release after review, though the Reproducibility Statement links the live GitHub repository. Figure G.2 (top row) labels its x-axis ε instead of α, and Appendix H mentions ε where Table H.2 uses α. Appendix F.4 calls Tables F.2 and F.3 "Figure F.2" and "Figure F.3". Appendix F.3 calls the NLI premise the "source summary" rather than the source article.

**Status.** Not applicable. The paper builds sets of free-text generations using token log-likelihoods and i.i.d. labelled prompts. Giving our LLM simulators a predicted-activation range needs split conformal regression on scalar errors rather than rejection sampling, and our external judges expose no logits.

**Read.** On 2026-12-28, through a `web-fetch` subagent (Gemini Flash). We read the arXiv abstract page, the full LaTeX source, all 28 PDF pages and all 15 plot images of v2 verbatim. We also checked the arXiv HTML headings and the live GitHub URL. We read the abstract, Sections 1 to 7, Algorithms 1 and 2, Reproducibility Statement and Appendices A to H in the source's own text. We did not read individual source files inside the GitHub repository or the `.bib` files.

## Summary

**Claim.** Conformal Language Modeling wraps any language model that samples outputs and returns sequence likelihoods in a set-valued generator with finite-sample risk control. On i.i.d. calibration data, Algorithm 1 stops sampling once the set contains an acceptable output with probability at least 1 − ε. Algorithm 2 filters sentence components so every kept component is acceptable with probability at least 1 − α, each at calibration confidence 1 − δ.

**Method.**

- **Setup (§4.1, Appendix A).** Fix an input prompt x, a model p_θ(y | x) and a binary admission rule A: Y → {0, 1} marking acceptable outputs. Calibration takes n i.i.d. pairs (X_i, A_i). Background Theorem 3.1 notes exchangeability for split conformal prediction, but the paper's own theorems (Assumption 1, Lemma 4.1, Theorem 4.2, Proposition 4.4) require i.i.d. data.
- **Conformal sampling with rejection (§4.2, Algorithm 1).** Draw up to k_max samples y_k ~ p_θ(y | x). Skip y_k if its quality score Q(x, y_k) falls below λ_2, or if its maximum ROUGE-L similarity S(y_k, y_j) to kept outputs exceeds λ_1. Stop once set confidence F(C_λ) reaches λ_3. Quality Q uses length-normalized sequence likelihood. The authors compare four set scorers: `First-K` (no rejection), `First-K+reject`, `Max` and `Sum`.
- **Calibration with Learn Then Test and Pareto Testing (§4.3, Lemma 4.1, Theorem 4.2, Appendix E).** Define set loss L_i(λ) = 1{no y in C_λ(X_i) has A_i(y) = 1}. Test each grid point λ ∈ Λ for H_λ: E[L_test(λ)] > ε using exact binomial tail p-values p_λ^BT = P(Binom(n, ε) ≤ n R̂_n(λ)). Pareto Testing finds the loss-versus-cost Pareto frontier on a 10% split (D_opt) and sorts it by p-value. It then runs Fixed Sequence Testing at level δ on a 20% split (D_cal). Equation 7 picks λ̂ from the valid set to minimize a 50/50 sum of set size and relative excess samples over an oracle. If no setting passes, the algorithm abstains (`null`).
- **Conformal component selection (§4.4, Algorithm 2, Proposition 4.4).** Split each output in C_λ(x) into sentences and keep every component e with score F^c(e) ≥ γ. Calibration replaces C_λ(X_i) with all k_max samples as a conservative upper bound, applies LTT at level (α, δ), and maximizes mean kept components (Eq. 10). By a union bound, both guarantees hold together with probability at least 1 − 2δ. Experiments compare `Classifier`, `Span-logits` and a `Random` baseline.
- **Conservative proxy (Corollary A.1).** Calibrating with a proxy admission rule Ā keeps the guarantee for true quality A whenever Ā(y) ≤ A(y) for every y.

**Findings, as the source reports them.**

All experiments fix k_max = 20, δ = 0.05, ρ_1 = ρ_2 = 0.5 and 100 random trials. Each trial splits the calibration-test pool into 10% D_opt, 20% D_cal and 70% test. Numbers below are verbatim normalized AUCs from Figure 2 and Figures G.1 and G.2.

| Task, model and admission rule | Pool size, ε range | Metric (AUC) | First-K | First-K+reject | Max | Sum | Diagonal |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radiology reports, MIMIC-CXR, ViT + GPT-2 small, CheXbert 14-label exact match | 15,658, ε ∈ [0.56, 0.85] | Set loss | 0.63 | 0.64 | 0.64 | 0.64 | 0.66 |
| Same | Same | Excess samples | 0.18 | 0.18 | 0.12 | 0.12 | — |
| Same | Same | Set size / k_max | 0.30 | 0.27 | 0.33 | 0.32 | — |
| News summarization, CNN/DM, T5 1.1 XL, ROUGE-L ≥ 0.35 | 7,490, ε ∈ [0.22, 0.43] | Set loss | 0.27 | 0.28 | 0.28 | 0.27 | 0.30 |
| Same | Same | Excess samples | 0.41 | 0.41 | 0.27 | 0.36 | — |
| Same | Same | Set size / k_max | 0.22 | 0.21 | 0.30 | 0.20 | — |
| Closed-book QA, TriviaQA, LLaMA-13B (32-shot), normalized exact match | 14,669, ε ∈ [0.14, 0.38] | Set loss | 0.21 | 0.23 | 0.23 | 0.22 | 0.24 |
| Same | Same | Excess samples | 0.44 | 0.44 | 0.08 | 0.12 | — |
| Same | Same | Set size / k_max | 0.21 | 0.07 | 0.08 | 0.08 | — |

| Task and component admission (α ∈ (0, 1)) | Metric (AUC) | Classifier | Span-logits | Random | Diagonal |
| --- | --- | ---: | ---: | ---: | ---: |
| MIMIC-CXR, sentence ROUGE-L ≥ 0.4 | Component loss | 0.48 | 0.46 | 0.44 | 0.50 |
| Same | Kept components | 7.01 | 3.57 | 2.64 | — |
| Same | Component recall | 0.25 | 0.17 | 0.08 | — |
| CNN/DM, sentence ROUGE-L ≥ 0.4 (`t5_xxl_true_nli_mixture` classifier) | Component loss | 0.48 | 0.47 | 0.47 | 0.50 |
| Same | Kept components | 5.75 | 1.96 | 2.13 | — |
| Same | Component recall | 0.21 | 0.15 | 0.10 | — |

## Where the claims go beyond the evidence

**Requires i.i.d. data, not even weak dependence.** Assumption 1 assumes i.i.d. prompts and admission rules, and explicitly excludes multi-turn dialogue and distribution shift. The exact binomial tail p-values (Lemma 4.1) depend on independent Bernoulli losses, stronger than plain exchangeability.

**Needs token log-likelihoods for efficient rules.** Section 1 describes a "potentially black-box" model, yet `First-K+reject`, `Max`, `Sum` and `Span-logits` all need sequence likelihoods. Without logits, only `First-K` runs. On CNN/DM component selection, `Span-logits` keeps fewer components than `Random` (AUC 1.96 vs. 2.13).

**High risk floors under finite budgets.** With k_max = 20, MIMIC-CXR achieves no risk level below ε = 0.56. Strict safety targets such as ε = 0.05 cause the procedure to abstain (`null`).

**Proxy admission rules admit real errors.** Appendix H notes that CheXbert misses laterality. Table H.1 marks a report `True` even though it places apical scarring in the right lung instead of the left. On CNN/DM, ROUGE-L thresholds (0.35 and 0.4) check surface overlap, not factual accuracy.

**Missing classifier and search details.** Appendix F never specifies which `Classifier` scores MIMIC-CXR components in Figures G.1 and G.2. The text also omits the grid Λ, spacing κ and the random seeds for the 100 trials.

**The authors state their main limits.** Appendix B flags the i.i.d. assumption, marginal rather than input-conditional coverage, admission-rule quality, sampling cost and `null` abstention when k_max is too small.

## Use in this repo

**Conformal sampling does not fit scalar activation intervals.** The registry's judges and simulators (`explanation-simulation-scoring`, `openinterpretability/coverage_simulation.py`, `openinterpretability/harness/scoring/explanation_scores.py`) output binary window marks or 0–10 integer activations per token, not open-ended free text. Giving a simulator a range of predicted activations that holds the true activation at a stated rate is scalar prediction-interval calibration. Standard split conformal regression (`docs/literature/conformal-prediction-gentle-intro.md`) builds that interval from one simulator pass and held-out residuals, without Algorithm 1's rejection-sampling loop.

**Our external judges and simulators expose no token logits.** The `explanation-judge` subagents (`claude-haiku-5-5`, `deepseek-flash` and `muse-spark-1.3` in `docs/analyses/null-explanation-control.md` and `docs/analyses/registry-coverage.md`) return JSON without token log-probabilities. Quach et al.'s `Max`, `Sum`, `First-K+reject` and `Span-logits` rules cannot run on them. Open issue #9131 already tests averaging several simulator answers per pole without logits.

**Component selection reduces to 1D calibration here.** Keeping a simulator's predicted active tokens above a score cutoff mirrors Algorithm 2, but needs no multi-sample text loop. Calibrating a single cutoff on the simulator's 1–10 scale is plain 1D Learn Then Test (`docs/literature/learn-then-test.md`) or conformal risk control (`docs/literature/conformal-risk-control.md`). That still requires an i.i.d. calibration set per unit and judge, and guarantees only marginal coverage across documents.

**The i.i.d. assumption breaks on adversarial probes and corpus windows.** Quach et al.'s guarantees assume i.i.d. calibration and test pairs (Appendix A, Assumption 1) and explicitly exclude distribution shift and dependent multi-turn prompts. Here the reviewer writes hard negatives to break an explanation, so probes are neither exchangeable nor i.i.d. with the scan corpus. `papers/conformal-line/` measures this gap at the α = 0.05 corpus line. Quiet probes fire at 16.7% in Qwen2.5-0.5B and 26.2% in Qwen2.5-1.5B, against 3.1% in Pythia-70m and 6.2% in GPT-2. Even inside `corpus.jsonl`, windows from one document depend on each other. Splitting by document instead of window raises poles below the exchangeable band from 21 to 95 of 784 at α = 0.05. Iterative proposer revisions also condition on earlier failures, breaking Assumption 1.

**Probe-gate calibration already hits the same labelled-data bottleneck.** `ReviewPolicy` (`openinterpretability/core/schemas.py`) fixes the firing line at 0.25 of maximum activation and VERIFIED at `min_specificity = 0.80` and `min_sensitivity = 0.60`. Quach et al.'s calibration engine is Learn Then Test with exact binomial tail p-values plus Pareto Testing, a 10%/20% split that mirrors Split FST in `docs/literature/learn-then-test.md`. `papers/conformal-line/` already shows that certifying both probe gates with LTT at α = 0.05 and δ = 0.10 requires 45 to 387 i.i.d. labelled wrong explanations. By Corollary A.1, substituting a proxy admission rule keeps validity only when Ā ≤ A everywhere (no false positives relative to true correctness). Neither swapped-unit nulls (`docs/analyses/null-calibration.md`) nor noisy LLM judges meet that strict one-sided condition.

**No neuron, explanation or probe findings.** The paper never mentions single neurons, mechanistic interpretability, activation prediction or representation probes. It includes a `Random` baseline for component selection and `First-K` for sampling.

**Changing the firing line or probe gates needs a maintainer decision.** Replacing the fixed 0.25 firing line or the 0.80 and 0.60 probe gates with calibrated thresholds changes the decision rule. So does collecting the labelled wrong explanations that LTT needs to choose those gates. That decision belongs to the maintainer and needs a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).
