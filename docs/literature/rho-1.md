# Rho-1: Not All Tokens Are What You Need

**Citation.** Zhenghao Lin, Zhibin Gou, Yeyun Gong, Xiao Liu, Yelong Shen, Ruochen Xu, Chen Lin, Yujiu Yang, Jian Jiao, Nan Duan and Weizhu Chen. Affiliations: Microsoft, Xiamen University, Tsinghua University and Shanghai AI Laboratory. "Rho-1: Not All Tokens Are What You Need". [arXiv:2404.07965](https://arxiv.org/abs/2404.07965) [cs.CL], version 4 of 8 January 2025 (version 1 of 11 April 2024). Preprint, no venue stated. License: arXiv perpetual non-exclusive license. Project page: `https://aka.ms/rho`. Funding: National Key R&D Program of China (2022ZD0160501), NSFC (62372390, 62432011), Shenzhen Science and Technology Program (JCYJ20220818101001004) and Ping An Technology. No AI-tool writing disclosure appears in the text.

**Status.** Planned. Open issues #16472, #16473, #16475 and #5632 examine token-level loss dynamics and selective token weighting. Rho-1 is a primary candidate arm in #16475. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 4. It read Sections 1 through 4, Acknowledgments, Appendices A through I, Tables 1 through 5 and all 14 figure captions verbatim. It did not inspect the PDF or visual plots. The 8 plot SVGs contain vector paths with no text elements, so per-task numbers from Figure 5 and plotted curves remain unread.

## Summary

**Claim.** Selective Language Modeling (SLM) applies cross-entropy only to tokens with high excess loss over a reference model. It improves math and general continual pretraining using 30%–40% fewer selected tokens.

**Method.**

- **Token loss dynamics.** The authors track 320,000 validation tokens of OpenWebMath (OWM) across 1B-token checkpoints of TinyLlama-1.1B. They fit linear loss slopes and sort tokens into four groups: H→L (26%), L→L (51%), H→H (11%) and L→H (12%).
- **Selective Language Modeling.** A reference model (RM) starts from the base model and trains for 3 epochs on curated data (0.5B math or 1.9B general tokens). Each batch ranks tokens by excess loss $\mathcal{L}_\Delta(x_i) = \mathcal{L}_\theta(x_i) - \mathcal{L}_{\text{RM}}(x_i)$ and keeps the top $k\%$ (60% for 1.1B, 70% for 7B).
- **Self-reference and weak-to-strong variants.** A self-reference RM trains on OWM and selects tokens by low reference loss $\mathcal{L}_{\text{RM}}$, low entropy $\mathcal{H}_{\text{RM}}$, or their intersection. A weak-to-strong test uses TinyLlama-1.1B as the RM for Llama-2-7B.
- **Models and data.** Continual pretraining runs on TinyLlama-1.1B and Mistral-7B over 15B OWM tokens (14B unique), multi-epoch 30B OWM, and 52B Proof-Pile-2. General pretraining uses 80B tokens (SlimPajama, StarCoderData and OWM at 6:3:1), and SFT uses the 69k ToRA corpus.
- **Baselines and benchmarks.** Uniform continual pretraining (`-CT`) on the same data, evaluated across 9 math benchmarks (few-shot CoT), 7 tool-integrated math benchmarks, and 15 general NLP/code tasks.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| 9-task math average: 38.1% (Rho-1, 9B selected) vs. 21.6% (CT, 15B) | TinyLlama-1.1B continual pretraining on 15B OWM tokens (Table 1) |
| 9-task math average: 66.2% (Rho-1, 10.5B selected) vs. 55.8% (CT, 15B) | Mistral-7B continual pretraining on 15B OWM tokens (Table 1) |
| SFT MATH accuracy: 40.6% (1B vs. 38.4% CT) and 51.8% (7B vs. 48.4% CT) | Tool-integrated SFT on ToRA-69k (Table 2) |
| General domain average gain: +6.8% across 15 tasks (>10% on code and math) | TinyLlama-1.1B on 80B general tokens (Section 3.3, prose only) |
| Self-reference 6-task math average: 24.8% (9B selected) vs. 21.5% (15B CT) | TinyLlama-1.1B on OWM using $\mathcal{L}_{\text{RM}} \cap \mathcal{H}_{\text{RM}}$ (Table 3) |
| Weak-to-strong 9-task math average: 44.4% (10.5B) vs. 43.5% (15B CT) | Llama-2-7B on OWM scored by 1.1B RM (Table 5) |

## Where the claims go beyond the evidence

- **No random token-masking baseline.** The paper never compares SLM against dropping 30%–40% of tokens at random. It cannot separate excess-loss selection from effective batch-size or gradient-noise effects.
- **No seeds, error bars or significance tests.** The text reports zero random seeds, standard deviations, confidence intervals or p-values. Only SAT (32 questions) averages over the last three checkpoints.
- **Forward-pass and reference-model compute stay uncounted.** Table 1 counts selected loss tokens (9B vs. 15B), yet SLM still runs all 15B tokens through the forward pass. It also omits the compute of training and running the reference model.
- **Continual pretraining only, with curated reference data.** No model trains from scratch. The main math RM trains on 0.5B curated and GPT-synthetic tokens, which injects target-domain supervision. Without curated data (self-reference), the gain shrinks from +16.5 points to +3.3 points.
- **Unselected-token loss rises sharply.** Appendix C notes a large rise in loss on unselected tokens, creating an overfitting risk unless mixed with standard loss.
- **Zero neuron or interpretability analysis.** The paper never mentions single neurons, circuits or mechanistic interpretability.

The authors note the unselected-token loss rise, the 7B/100B scale limit and the reference-model dependency in Appendix C.

## Use in this repo

- **Directly motivates the tail-loss test in #16473.** Only 26% of OWM tokens drop in loss while 62% stay flat and 12% rise. That gives a baseline for Hypothesis 1 in #16473: checking whether Pythia-70m's post-16k pole drift concentrates on a similar minority of tokens.
- **Sets exact controls for the Rho-1 arm in #16475.** Rho-1 lacks a random-mask baseline and omits forward-pass and RM compute. So #16475 must add a random-token-mask arm at equal total FLOPs.
- **Tests from-scratch pretraining and unselected-token retention.** Rho-1 only tests continual pretraining and lets unselected-token loss climb. In #16475, our testbed must track overall held-out loss and unrelated-task selectivity so selective weighting cannot hide damage.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
