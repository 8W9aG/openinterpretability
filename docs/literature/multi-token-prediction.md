# Better & Faster Large Language Models via Multi-token Prediction

**Citation.** Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz and Gabriel Synnaeve (FAIR at Meta, CERMICS Ecole des Ponts ParisTech and LISN Université Paris-Saclay). "Better & Faster Large Language Models via Multi-token Prediction". [arXiv:2404.19737](https://arxiv.org/abs/2404.19737) [cs.CL], version 1 of 30 April 2024. Preprint (HTML keywords list ICML, no proceedings metadata on arXiv). License: CC BY 4.0. The text gives no code or model-weight links. Compute disclosure: about 500,000 A100/H100 GPU hours (~50 tCO2eq, offset by Meta). No AI-tool disclosure appears in the text.

**Status.** Planned. Open issues #16472 and #16475 evaluate multi-token prediction as an alternative pretraining loss on our small-LM testbed. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 1. It read Sections 1 through 7, Impact Statement, Acknowledgements, Appendices A through M, Tables 1 and S2 through S14, and all figure captions verbatim. It did not inspect the PDF or visual plots (Figures 1–9 and S10–S17), so plotted curves not repeated in tables remain unread.

## Summary

**Claim.** Predicting $n$ future tokens through parallel output heads sharing one trunk improves code generation at scale (3B–13B). It also accelerates small-model induction and algorithmic tasks and speeds self-speculative decoding up to 3×.

**Method.**

- **Architecture and loss.** A shared transformer trunk $f_s$ feeds $n$ parallel single-layer transformer heads $f_{h_1} \dots f_{h_n}$ and a shared unembedding matrix $f_u$. The loss sums cross-entropy across all $n$ heads: $\mathcal{L}_n = -\sum_t \sum_{i=1}^n \log P_\theta(x_{t+i} \mid x_{t:1})$. To match parameter count with $n = 1$, adding $n - 1$ head layers removes $n - 1$ trunk layers.
- **Memory-efficient backward.** Running forward and backward sequentially per head frees each head's $(B \cdot T, V)$ logits before the next head. Peak memory stays at $O(V + d)$ instead of $O(nV + d)$.
- **Models and corpora.** Code scaling runs from 0.3B to 13B (91B–210B tokens), with 7B code models at 200B and 1T tokens (4 epochs) plus byte-level 7B (313B bytes). Natural language models are 7B (200B and 500B tokens), beside Llama 2 code finetuning (200B tokens). Synthetic tests use induction models (1M–1B) and arithmetic models (30M, 100M).
- **Baselines and metrics.** Parameter-matched $n = 1$ models (plus pause tokens in Appendix K). Evaluated on MBPP, HumanEval, APPS/Intro, CodeContests, 6–8 NLP choice/QA tasks, 8 summarization datasets (ROUGE), GSM8K, synthetic induction and $\mathbb{F}_7[X]/(X^5)$ arithmetic.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| 0.3B MBPP pass@1: 1.8 ($n=1$) vs. 1.7 ($n=2$) and 1.0 ($n=4$) | Code scaling, 91B tokens, 1,000 samples (Table S7) |
| 1.3B MBPP pass@1: 6.8 ($n=1$) vs. 7.3 ($n=2$) and 7.4 ($n=4$) | Code scaling crossover, 91B tokens (Table S7) |
| 13B pass@1: MBPP 30.5 vs. 26.0 (+17% rel.), HumanEval 15.8 vs. 14.1 (+12% rel.) | Code scaling, 210B tokens, $n=4$ vs. $n=1$ (Table S7) |
| 7B byte-level MBPP pass@1: 32.3 ($n=8$) vs. 19.3 ($n=1$) | 313B bytes, oracle temperatures, 200 samples (Table 1) |
| 7B natural language summarization ROUGE-L F1: +0.51 ($n=2$), +0.46 ($n=4$) at 200B | Average across 8 datasets. Shrinks to +0.28 / +0.31 at 500B (Table S9) |
| Greedy self-speculative decoding: 3.05× on code (3.50 tok/fwd), 2.74× on Wikipedia | 7B 4-head model, batch size 42 (Table S2) |
| Relative FSDP training time: 1.02×–1.07× ($n=2$), 1.07×–1.22× ($n=4$) | 0.3B–13B models vs. $n=1$ baseline (Table S5) |

## Where the claims go beyond the evidence

- **Multi-token prediction hurts small realistic models.** On code pretraining (Table S7), $n = 4$ loses to $n = 1$ on every metric at 0.3B and 0.6B. Even at 7B natural language, $n = 4$ degrades standard NLP choice benchmarks and GSM8K, and $n = 2$'s GSM8K lead at 200B reverses at 500B.
- **Oracle test selection inflates code and induction numbers.** Table 1 and CodeContests pick oracle sampling temperatures on test scores per model, dataset and pass@k. The synthetic induction experiment uses test-metric early stopping.
- **Single runs and sparse statistics at scale.** Only synthetic tasks run two seeds. All 0.3B–13B runs appear single-seed, with no hypothesis tests and no error bars in Tables 1 or S2–S11.
- **Training FLOPs are not matched exactly.** Moving $n - 1$ layers from trunk to heads keeps parameter count equal. Yet it adds $n - 1$ unembedding projections and incurs 2%–22% FSDP wall-clock overhead (Table S5).
- **Finetuning from next-token weights fails.** Appendix D (Table S6) shows that adding $n = 4$ heads during Llama 2 code finetuning lowers HumanEval and APPS/Intro scores below $n = 1$.
- **Zero neuron or circuit dissection.** The paper never mentions individual neurons and performs no activation patching or head analysis. Its choice-point and inconsistency-spotting circuit claims rest on theory and behavioral tasks alone.

The authors explicitly state the small-model regression, the 500B GSM8K reversal, the finetuning failure and the inconclusive computation-sharing test.

## Use in this repo

- **Critical design warning for our small-LM testbed (#16474, #16475).** On our ~15M–30M testbed, MTP may hurt held-out corpus cross-entropy (as at 0.3B–0.6B code) while accelerating synthetic induction, SVA and arithmetic circuits. Study 3a (#16475) must separate those two outcomes rather than rejecting MTP on corpus perplexity alone.
- **Prefer $n = 2$ alongside $n = 4$ at small scale.** Across both 0.6B–1.3B code and 7B natural language, $n = 2$ is far safer than $n = 4$ when trunk capacity is tight. Removing 3 trunk layers for $n = 4$ in a shallow testbed model would confound depth with loss.
- **Directly tests our circuit-consolidation question.** Section 4.1 argues that MTP speeds induction-head formation before becoming a cost once those circuits exist. Tracking SVA $k_{50}$ and pole correlations in #16475 will test whether MTP compresses circuits earlier than $n = 1$. It can also test turning MTP off after warmup.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
