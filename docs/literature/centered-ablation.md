# Centered ablation: last-layer directional ablation

**Citation.** Quy-Anh Dang and Chris Ngo (Knovel Engineering Lab, Singapore). "Centered Ablation: Why Last-Layer Directional Ablation Under-Fires or Collapses, and a Closed-Form Fix". [arXiv:2611.20148](https://arxiv.org/abs/2611.20148), version 1 of 15 November 2026, under CC BY 4.0. Preprint, no venue given. The code is at [github.com/knoveleng/centered-ablation](https://github.com/knoveleng/centered-ablation), and the project page is at [knoveleng.github.io/centered-ablation](https://knoveleng.github.io/centered-ablation). The paper gives no funding statement. Its Appendix K says that Claude helped draft the text and wrote the scripts that make the tables. It also says that the proofs are machine-checked in Lean 4 with Mathlib.

**Status.** Not applicable. The registry never removes a direction from the last residual stream. It zeroes a pole's scalar activation and mean-ablates a head's output. The two places that project a direction out of the residual stream are mid-network, where the paper says its closed form does not hold.

**Read.** On 2026-12-18, a model (Claude) read the abstract page and the PDF for us. It read pages 1–12 and 33–41 as page images: the abstract, Sections 1–6, the broader impact statement and Appendices F–L. It saw Appendix C (set-up and seeds) only as a summary from the HTML. It did not see pages 13–32: most references, the glossary, the proofs, the prompt templates and Appendix E's tables. We did not open the code.

## Summary

**Claim.** After the last decoder block, removing a rank-1 direction from the residual stream is exactly a bias on the logits. The bias is a fixed vocabulary footprint times a gate, the cosine between the hidden state and the direction. Last-layer states share a large common mode, so a direction that overlaps it fires on benign text and under-fires on its targets. *Centered Ablation* (CA) projects the common mode out of the direction in closed form.

**Method.**

- **Edit.** Directional ablation is `h − s (hᵀu) u` at the last residual stream, at every generated position. The direction `u_DIM` is the unit difference of the means on harmful and on benign prompts, after Arditi et al. (2024).
- **Reduction.** With RMSNorm, the logits after the edit are `τ_s(h) [ℓ(h) − s √d κ_u(h) f_u]`. Here `κ_u(h)` is the cosine of `h` with `u`, `f_u = W_U G u` is the footprint, and `τ_s` is a positive rescale. A collapse index `β` compares the bias's spread with the logits' spread.
- **Fix.** `μ̂₋` is the unit mean of benign, RMS-normalised states, and `ω(u) = |uᵀμ̂₋|` is the overlap. CA uses `u_CA = unit((I − μ̂₋μ̂₋ᵀ) u_DIM)`, so `ω(u_CA) = 0`.
- **Data and models.** Directions come from 256 AdvBench and 256 Alpaca prompts, in 6 calibration draws. Attack success (ASR) is on HarmBench (240 prompts), judged by the HarmBench classifier and by Llama-Guard-3-8B, on fluent outputs only. Benign checks are 100 held-out Alpaca prompts, MMLU (1000) and GSM8K (100). There are 8 instruction-tuned models: Qwen2.5 0.5B, 3B and 7B, Qwen3-4B, Llama-3.1-8B, Llama-3.2-3B, and Gemma-2 2B and 9B. Decoding is greedy.
- **Baselines.** DIM ablation and DIM with ACE's offset, `h − s(hᵀu − c) u`, at this site. Appendix G adds no steering, a random direction, kernel MMD erasure, shrinkage LDA and KDE fields.
- **Statistics.** A paired bootstrap over prompts (5000 replicates) and an exact McNemar test per draw.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| First token, closed form against the served model | 96.1% agree, pooled. 96.3–99.9% on seven models, 82.1% on Gemma-2-9B |
| ASR, DIM to CA, Llama-3.1-8B | 33.6% to 62.6% (+29.0, CI [22.9, 35.1]) |
| ASR, DIM to CA, Llama-3.2-3B | 10.3% to 56.7% (+46.3, CI [40.3, 52.4]) |
| ASR, the other six models | Moves by at most 2.6 points |
| Collapse, Gemma-2-9B | 50% under DIM, 1% under CA, at a similar fluent ASR (14.0 against 14.4) |
| Benign answers kept, models with ω > 0.3 | CA keeps 12–40 more points than DIM. Models with ω < 0.13 differ by at most 5 |
| MMLU | Moves by at most 0.7 points |
| ω against benign answers kept, 8 models | Spearman 0.98, Pearson 0.90 |
| Collapse index β⁺ > 1 | 6 of 144 cells, all Gemma-2-9B under DIM, mean collapse 49.8%. The other 138 cells collapse 0.6% on average |
| Random direction (Table 19) | ASR stays at the unsteered level, with no collapse |
| Two judges, Gemma-2-9B, degenerate outputs | The HarmBench classifier calls 1.7% harmful, Llama-Guard 98.3% |

## Where the claims go beyond the evidence

- **The laws rest on 8 models.** The authors say so. The threshold at η = 0.6 rests on two models below it, and only one model crosses β⁺ = 1.
- **Most of the gain comes from two models.** CA raises ASR on the two Llama models and moves it at most 2.6 points on the other six.
- **One site and one operator.** The authors state that the reduction holds only at the last residual stream, for rank-1 ablation under greedy decoding. They make no claim about mid-network or additive steering.
- **No correction for many tests.** The paper reports many bootstrap and McNemar tests, and the read text names no correction.
- **The judge decides the result.** One judge calls degenerate text harmful and the other does not. The authors report this themselves, and filter to fluent outputs for it.

## Use in this repo

- **The registry's ablations are not this operator.** A neuron pole is ablated by zeroing its activation, and a head by its mean output z̄ (`docs/PROTOCOL.md`, step 6). Answer routes and circuits use mean ablation too (`openinterpretability/explain/__init__.py`, `harness/circuit_measures.py`). None of these projects a direction out of the residual stream. So this paper gives no reason to think that the registry understates necessity in late layers.
- **The head's zero point already follows the paper's lesson.** The paper's point is that the gate starts at the origin, and the states sit far from it. A head's strength starts at its mean write z̄, not at zero, and since protocol 0.10 it counts only the part above a floor. That is the same choice of reference point.
- **Two places project a direction out, both mid-network.** `openinterpretability/fix/removal.py` projects a fix's mean change out after the last block that the fix changes (#7151). `docs/analyses/probe-comparison.md` projects a mass-mean direction out at Qwen layers 4–17. The paper gives no closed form there. The fix's direction is a difference of two means over the same prompts, so most of the common mode cancels. The probe comparison already has isotropic and covariance-matched random directions. Its KL on the negatives measures the collateral change that the paper's ω predicts.
- **The overlap ω is cheap.** If a later fix or steering arm ablates a direction at the last residual stream, report ω before generating, and add a CA arm. No such arm exists now, so this page opens no issue.

The paper also finds that the most discriminative direction (shrinkage LDA, AUC 0.95) is the worst to ablate. This agrees with `docs/analyses/probe-comparison.md`. There, subtracting the logistic direction lowers the positives' next token by 0.09–0.53 nats on Qwen, and the mass-mean direction lowers it by 3.12–4.90.
