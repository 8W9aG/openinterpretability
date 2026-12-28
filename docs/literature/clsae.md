# Measuring and Improving Sparse Autoencoder Monosemanticity

## Citation

Yunhang Yao, Shijie Ren, Haoyang Zhou and Xiting Wang (Renmin University of China), Zongwei Wang (Chongqing University), Jialing Tao and Jiaqi Weng (Alibaba Group).
[Measuring and Improving Sparse Autoencoder Monosemanticity](https://arxiv.org/abs/2612.36745v1).
Preprint, version 1, 22 December 2026. The 2018 conference header contains template text. The paper gives no venue, funding details or writing tool disclosure.

The authors link [code](https://anonymous.4open.science/r/CLSAE-C621) and use [OpenWebText2](https://github.com/EleutherAI/openwebtext2) and [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval). We found no link to their samples.

## Status

**Not applicable.** Our comparison tests explanations on fresh examples. Neither arm trains a sparse autoencoder or uses context similarity to decide a verdict.

## Read

On 27 December 2026 two model agents read the [PDF](https://arxiv.org/pdf/2612.36745v1).
They extracted the original text of the abstract, sections 1–6, references and Appendix A.
They checked the abstract, methods, experiments, tables and appendix passages directly. No section came only as a summary.
They did not inspect the plot images or check the code.

## Summary

**Claim.** A feature that represents one concept should respond strongly to tokens with similar meanings in context.
The authors report that contrastive training increases this similarity and improves steering.

**Method.** The authors train sparse autoencoders (SAEs) on the residual stream at layer 11 of Llama-3.2-1B-Instruct, counting from zero.
They use about 300 million training tokens from OpenWebText2 in sequences of 512 tokens.
TopK keeps the K largest activations. CLSAE adds a loss that pulls two noisy copies of one token's latent vector together.
Other tokens in the batch supply negative examples.

For each feature, an encoder embeds the target token in each context where activation exceeds a threshold.
The score averages cosine similarity across distinct pairs of occurrences.
The authors compare thresholds of 10, 15 and 20 and choose 15 after checking feature counts.
For descriptions they keep two contexts per token at most. They exclude features with fewer than four contexts or more than 32 distinct active tokens.

The authors sample 1,000 units per method for similarity and 1,000 for GPT-4o ratings.
For steering they sample 100 features per method and draw instructions from a pool of 1,000.
They tune each feature's strength on five instructions and test on five others.
GPT-4o-mini scores concept presence, instruction following and fluency. The harmonic mean drops to zero if any score is zero.

**Findings, as the source reports them.** Each cell gives TopK followed by CLSAE. Table 1 gives similarity and Table 2 gives steering.

| Active units per token | BERT | RoBERTa | Steering |
| --- | --- | --- | --- |
| 60 | 0.4382 → 0.4455 | 0.8318 → 0.8351 | 0.2208 → 0.2648 |
| 80 | 0.4360 → 0.4418 | 0.8322 → 0.8345 | 0.2550 → 0.2566 |
| 100 | 0.4241 → 0.4405 | 0.8272 → 0.8331 | 0.2756 → 0.2866 |
| 120 | 0.4182 → 0.4403 | 0.8250 → 0.8321 | 0.2626 → 0.2938 |
| 140 | 0.4199 → 0.4306 | 0.8266 → 0.8305 | 0.2688 → 0.3116 |

Section 4.2 reports similar reconstruction losses for TopK and CLSAE. ReLU and Gated SAEs rarely clear the activation threshold, so only the reconstruction comparison includes them.
Section 4.5 reports mean GPT-4o ratings above 4 out of 5 for CLSAE at every setting. TopK falls below 3.9 at 100 and 120.

## Where the claims go beyond the evidence

**One common meaning can hide another.** Suppose nine occurrences share a sense and one has a second sense.
The first group supplies 36 of 45 pairs. Even perfect separation between senses can leave a mean of 0.8 if those 36 pairs score one.

**The cutoff selects the sample.** A change in activation scale can move a feature across 15 without changing which tokens rank highest.
The feature counts alone cannot separate a scale change from a gain in interpretability.

**Average gains leave individual features uncertain.** The tables do not show whether features with higher similarity steer better within a method.
The authors acknowledge the smaller steering sample and show how steering can impair a response.
They report one layer of one model, no training seed count, intervals, correction for multiple comparisons or random dictionary baseline.

## Use in this repo

**Check what an explanation rules out.** Our [protocol](../PROTOCOL.md) asks for 20 hard negatives and 10 positive holdouts.
A feature could respond to river banks and financial banks while only river banks clear the paper's high threshold.
A financial example can still refute a river-only explanation at the audit threshold.

**Keep the comparison on the same scale.** In [Native neurons against learned dictionaries](../../papers/native-vs-learned/README.md), 93% of live GPT-2 small transcoder latents pass against 50% of positive poles.
Those rates count successful explanations. The cosine scores cannot establish the same ordering for native units, which the authors never test.
[Issue #14134](https://github.com/8W9aG/openinterpretability/issues/14134) groups poles by their share of layer activity.
Similarity within a pole gives no measure of that share. We keep both the protocol and the scope of that issue unchanged.
