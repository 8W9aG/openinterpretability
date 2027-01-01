# Does effectiveness or helpfulness rank a pole's output tokens better than the logit lens?

Run on 2026-12-09 for issue #8927, with `scripts/vocab_effectiveness.py`. The summary rows and the per-pole rows are in `vocab-effectiveness.jsonl`. Each record's vocabulary lens lists a pole's top 10 tokens by the logit lens, `w_out · W_U` (`docs/PROTOCOL.md` §4, *Vocabulary lens*). That is a raw direct-path weight. Turner, Wu and Batson (2026) study a one-layer model ([literature page](../literature/interference-weights.md)). There, the largest raw weight to the logits can be interference: a weight that never helps the model predict. They rank weights by two closed forms instead, Fisher effectiveness and helpfulness. This page ranks the tokens that each of 120 VERIFIED poles promotes by the logit lens, by effectiveness and by helpfulness. It compares each ranking with the tokens that the pole moves in the whole model. One reference ablates the pole on a corpus. The other clamps the pole on the steering prompts.

**Answer.** Effectiveness ranks a pole's output tokens better than the logit lens. Helpfulness ranks them worse. The test is the change in each token's probability.

- **Effectiveness.** Over all promoted tokens, its Spearman correlation with the ablation reference is 0.36 [0.31, 0.41], and the logit lens's is 0.23 [0.20, 0.27]. The paired gain is +0.13 [0.09, 0.16]. With the clamp reference, the gain is also +0.13 [0.10, 0.16]. The gain is positive in each of the three models. It is positive in each depth third, except the early third with the ablation reference, where it is +0.03 [−0.00, 0.07]. Effectiveness also beats a frequency baseline that knows nothing of the pole (+0.13 [0.11, 0.15]), and a null that keeps `w_j²` and shuffles the data (0.14).
- **The top 10.** The logit lens's top 10 shares 2% of the ablation reference's top 10. Effectiveness's top 10 shares 37%. But the frequency baseline's top 10 shares 29%, and on the clamp reference it shares more than effectiveness's (29% against 17%). So much of effectiveness's top 10 is tokens that are probable anyway.
- **Most of the lens's top 10 is interference, in the post's sense.** Of the logit lens's top 10 tokens, a mean of 7.6 have an effectiveness under 1/1000 of the pole's largest. A mean of 9.0 have a negative helpfulness: the model would predict the corpus better without the weight.
- **Helpfulness.** Its Spearman correlation with the probability references is negative, −0.32 [−0.37, −0.28] with ablation. Helpfulness asks if a weight helps the model predict the next token. But a pole moves most of its probability to tokens that are not the next token. So it answers another question than the lens does (*Limits*).
- **The log-probability references.** Measured as the change in log-probability, the logit lens wins: Spearman 0.46 [0.41, 0.52] against effectiveness's 0.29 [0.25, 0.33]. This reading favours raw by construction at late layers. It also gives a token near zero probability the same weight as a token that the model writes.

So the logit lens lists the tokens whose log-odds the pole raises most. Those are mostly rare tokens. Effectiveness lists the tokens whose probability the pole changes most. No change to the record's lens is made here: #10623 holds that decision.

**An example.** GPT-2 layer 9, neuron 2545, positive pole. The logit lens's top 5 are " dense", "Stars", "pad", "Capital" and " juice". Effectiveness's top 5 are " out", " into", "ero", "versely" and " down". Ablating the pole on the corpus changes the probability of " out", " up" and " along" most. Its Spearman correlation with that reference is 0.69 for effectiveness.

## Method

- **Poles.** A seeded sample (seed 8927) of 40 standing VERIFIED neuron poles from each of pythia-70m, GPT-2 and Qwen2.5-0.5B. That makes 120 poles.
- **Corpus.** The first 20,000 tokens of `corpus.jsonl` in 512-token windows, as the interference report reads them. Each window's first token is left out.
- **Direct weights.** `w_j = W_U[j] · (γ ⊙ centre(w_out))`, with the pole's sign, centred over the vocabulary. Softmax ignores a shift common to every logit. On pythia-70m, such a shift puts almost every token on one side of zero, so the weights are centred, as the lens's z-scores are. The ranking by `w_j` is the record's logit lens.
- **Final norm frozen.** At each position, the pole adds `c_tj = s_t w_j / σ_t` to logit `j`, where `s_t` is its strength and `σ_t` the final norm's scale on the clean pass. This is the direct logit attribution assumption. It makes the direct path linear, as in the post's one-layer model with no norm.
- **Effectiveness:** `½ w_j² E[(s/σ)² p_j(1 − p_j)]`. **Helpfulness:** `E[log(1 − p_j(1 − e^{−c_tj})) + c_tj 1{j = t}]`, the exact change in loss when the weight is removed. A test checks it against removing the weight from the logits. Both are averaged over every corpus position.
- **References: what the whole model does.**
  - *ablation*: the pole is zeroed at every position of the corpus windows. The change is averaged over the positions where the pole is active.
  - *clamp*: the neuron is set to its signed `max_activation` (×1) at every position of the five steering prompts (`harness/patching/steering.py`). The change is against the baseline, averaged over every position.

  Each reference is read in two ways. One is the change in log-probability, `Δlog p_j`. The other is the change in probability, `Δp_j`, which weights a token by how much of the output it is.
- **Comparison.** Only the tokens that the pole promotes count (`w_j > 0`), the side that `logit_promoted` lists. Each ranking's top 10 among them is compared with the reference's top 10 among them. Spearman's rho is taken over all of them.
- **Baselines.**
  - *frequency*: each token's mean output probability on the corpus, which knows nothing of the pole.
  - *null*: effectiveness with its per-token statistic `E[(s/σ)² p_j(1 − p_j)]` shuffled across the vocabulary, averaged over 20 shuffles. It keeps `w_j²` and removes what the data says about each token.
- **Raw top 10.** For each pole, the script also reads the logit lens's top 10 tokens. It counts the tokens with an effectiveness below 1/1000 of the pole's largest, and the tokens with a negative helpfulness.
- **Intervals.** The value is the mean over poles, with a 95% percentile bootstrap over poles (1,000 draws). *Gain* is the paired difference from raw, with its own interval.

## Results

Each cell is the mean over poles with its 95% interval. *Null* is the mean only. The early, middle and late thirds are by layer depth, and pool the three models.

**Table 1.** Spearman correlation over the promoted tokens with the ablation reference, read as the change in probability.

| Poles | n | Raw | Effectiveness | Helpfulness | Frequency | Null | Effectiveness − raw | Effectiveness − frequency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 40 | 0.25 [0.20, 0.31] | 0.38 [0.30, 0.47] | −0.33 [−0.42, −0.24] | 0.23 [0.15, 0.32] | 0.15 | 0.13 [0.06, 0.21] | 0.15 [0.12, 0.19] |
| GPT-2 | 40 | 0.29 [0.23, 0.34] | 0.47 [0.40, 0.54] | −0.44 [−0.51, −0.37] | 0.28 [0.23, 0.34] | 0.18 | 0.18 [0.12, 0.24] | 0.19 [0.15, 0.23] |
| Qwen2.5-0.5B | 40 | 0.17 [0.12, 0.21] | 0.23 [0.16, 0.30] | −0.21 [−0.27, −0.14] | 0.17 [0.11, 0.24] | 0.09 | 0.06 [0.03, 0.10] | 0.06 [0.04, 0.07] |
| early third | 41 | 0.10 [0.09, 0.12] | 0.13 [0.10, 0.17] | −0.12 [−0.16, −0.08] | 0.06 [0.03, 0.10] | 0.06 | 0.03 [−0.00, 0.07] | 0.07 [0.05, 0.09] |
| middle third | 33 | 0.19 [0.16, 0.22] | 0.30 [0.24, 0.36] | −0.26 [−0.32, −0.20] | 0.19 [0.13, 0.24] | 0.12 | 0.11 [0.05, 0.16] | 0.11 [0.08, 0.14] |
| late third | 46 | 0.38 [0.33, 0.43] | 0.61 [0.55, 0.67] | −0.55 [−0.62, −0.49] | 0.40 [0.35, 0.46] | 0.23 | 0.23 [0.16, 0.30] | 0.20 [0.17, 0.24] |
| All | 120 | 0.23 [0.20, 0.27] | 0.36 [0.31, 0.41] | −0.32 [−0.37, −0.28] | 0.23 [0.19, 0.27] | 0.14 | 0.13 [0.09, 0.16] | 0.13 [0.11, 0.15] |

**Table 2.** The same with the clamp reference, read as the change in probability.

| Poles | n | Raw | Effectiveness | Helpfulness | Frequency | Null | Effectiveness − raw | Effectiveness − frequency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 40 | 0.32 [0.26, 0.37] | 0.46 [0.40, 0.52] | −0.39 [−0.45, −0.33] | 0.31 [0.24, 0.37] | 0.19 | 0.14 [0.09, 0.20] | 0.15 [0.12, 0.19] |
| GPT-2 | 40 | 0.36 [0.30, 0.41] | 0.51 [0.45, 0.56] | −0.44 [−0.49, −0.39] | 0.36 [0.33, 0.40] | 0.24 | 0.15 [0.11, 0.19] | 0.15 [0.08, 0.19] |
| Qwen2.5-0.5B | 40 | 0.20 [0.14, 0.26] | 0.30 [0.24, 0.35] | −0.25 [−0.30, −0.19] | 0.22 [0.16, 0.28] | 0.11 | 0.09 [0.05, 0.14] | 0.08 [0.05, 0.11] |
| early third | 41 | 0.17 [0.15, 0.20] | 0.29 [0.26, 0.32] | −0.26 [−0.29, −0.22] | 0.22 [0.18, 0.26] | 0.10 | 0.12 [0.08, 0.15] | 0.07 [0.05, 0.10] |
| middle third | 33 | 0.29 [0.24, 0.33] | 0.42 [0.35, 0.47] | −0.36 [−0.41, −0.29] | 0.29 [0.21, 0.34] | 0.18 | 0.13 [0.07, 0.19] | 0.13 [0.09, 0.17] |
| late third | 46 | 0.40 [0.34, 0.46] | 0.54 [0.47, 0.60] | −0.45 [−0.51, −0.38] | 0.37 [0.31, 0.43] | 0.24 | 0.14 [0.09, 0.19] | 0.17 [0.12, 0.21] |
| All | 120 | 0.29 [0.26, 0.33] | 0.42 [0.38, 0.46] | −0.36 [−0.39, −0.32] | 0.30 [0.26, 0.33] | 0.18 | 0.13 [0.10, 0.16] | 0.13 [0.10, 0.15] |

**Table 3.** Top-10 overlap with the ablation reference, read as the change in probability.

| Poles | n | Raw | Effectiveness | Helpfulness | Frequency | Null | Effectiveness − raw | Effectiveness − frequency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 40 | 0.02 [0.01, 0.03] | 0.41 [0.36, 0.47] | 0.18 [0.15, 0.22] | 0.32 [0.26, 0.38] | 0.00 | 0.39 [0.34, 0.45] | 0.09 [0.00, 0.18] |
| GPT-2 | 40 | 0.02 [0.01, 0.04] | 0.39 [0.32, 0.45] | 0.17 [0.13, 0.21] | 0.25 [0.20, 0.30] | 0.00 | 0.36 [0.31, 0.42] | 0.14 [0.05, 0.23] |
| Qwen2.5-0.5B | 40 | 0.02 [0.00, 0.04] | 0.32 [0.26, 0.38] | 0.13 [0.10, 0.16] | 0.30 [0.25, 0.36] | 0.00 | 0.29 [0.24, 0.35] | 0.01 [−0.07, 0.10] |
| early third | 41 | 0.01 [0.00, 0.02] | 0.29 [0.24, 0.34] | 0.13 [0.10, 0.17] | 0.28 [0.23, 0.32] | 0.00 | 0.28 [0.23, 0.33] | 0.01 [−0.06, 0.08] |
| middle third | 33 | 0.01 [0.00, 0.02] | 0.34 [0.29, 0.39] | 0.15 [0.12, 0.20] | 0.33 [0.28, 0.38] | 0.00 | 0.34 [0.28, 0.39] | 0.01 [−0.06, 0.09] |
| late third | 46 | 0.04 [0.02, 0.06] | 0.47 [0.40, 0.52] | 0.19 [0.15, 0.22] | 0.27 [0.22, 0.34] | 0.00 | 0.43 [0.37, 0.48] | 0.19 [0.09, 0.28] |
| All | 120 | 0.02 [0.01, 0.03] | 0.37 [0.33, 0.41] | 0.16 [0.14, 0.18] | 0.29 [0.26, 0.32] | 0.00 | 0.35 [0.32, 0.38] | 0.08 [0.03, 0.13] |

**Table 4.** Top-10 overlap with the clamp reference, read as the change in probability.

| Poles | n | Raw | Effectiveness | Helpfulness | Frequency | Null | Effectiveness − raw | Effectiveness − frequency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 40 | 0.00 [0.00, 0.01] | 0.22 [0.18, 0.27] | 0.11 [0.07, 0.15] | 0.38 [0.34, 0.42] | 0.00 | 0.22 [0.17, 0.27] | −0.15 [−0.20, −0.10] |
| GPT-2 | 40 | 0.01 [0.00, 0.02] | 0.17 [0.12, 0.22] | 0.08 [0.05, 0.11] | 0.29 [0.24, 0.34] | 0.00 | 0.16 [0.11, 0.21] | −0.12 [−0.18, −0.06] |
| Qwen2.5-0.5B | 40 | 0.04 [0.01, 0.09] | 0.13 [0.10, 0.17] | 0.05 [0.03, 0.08] | 0.21 [0.17, 0.25] | 0.00 | 0.10 [0.02, 0.15] | −0.07 [−0.12, −0.03] |
| early third | 41 | 0.00 [0.00, 0.00] | 0.14 [0.10, 0.18] | 0.07 [0.04, 0.10] | 0.29 [0.24, 0.33] | 0.00 | 0.14 [0.10, 0.18] | −0.15 [−0.19, −0.10] |
| middle third | 33 | 0.00 [0.00, 0.01] | 0.17 [0.13, 0.21] | 0.07 [0.04, 0.10] | 0.30 [0.25, 0.35] | 0.00 | 0.16 [0.12, 0.21] | −0.14 [−0.18, −0.09] |
| late third | 46 | 0.04 [0.01, 0.09] | 0.21 [0.16, 0.26] | 0.10 [0.07, 0.14] | 0.29 [0.24, 0.33] | 0.00 | 0.17 [0.10, 0.23] | −0.08 [−0.14, −0.02] |
| All | 120 | 0.02 [0.00, 0.04] | 0.17 [0.15, 0.20] | 0.08 [0.06, 0.10] | 0.29 [0.27, 0.32] | 0.00 | 0.16 [0.12, 0.19] | −0.12 [−0.15, −0.09] |

**Table 5.** Spearman correlation with the ablation reference, read as the change in log-probability. The logit lens wins here, most in the late third, as *Limits* says.

| Poles | n | Raw | Effectiveness | Helpfulness | Frequency | Null | Effectiveness − raw | Effectiveness − frequency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 40 | 0.48 [0.39, 0.57] | 0.31 [0.25, 0.37] | −0.19 [−0.24, −0.14] | −0.01 [−0.06, 0.03] | 0.28 | −0.17 [−0.24, −0.10] | 0.32 [0.27, 0.38] |
| GPT-2 | 40 | 0.59 [0.51, 0.67] | 0.37 [0.30, 0.44] | −0.23 [−0.28, −0.16] | −0.05 [−0.09, −0.02] | 0.38 | −0.23 [−0.28, −0.17] | 0.42 [0.37, 0.49] |
| Qwen2.5-0.5B | 40 | 0.31 [0.23, 0.39] | 0.20 [0.15, 0.25] | −0.13 [−0.16, −0.09] | 0.03 [0.00, 0.05] | 0.17 | −0.11 [−0.15, −0.07] | 0.17 [0.13, 0.21] |
| early third | 41 | 0.21 [0.17, 0.24] | 0.17 [0.12, 0.22] | −0.12 [−0.17, −0.07] | 0.01 [−0.03, 0.05] | 0.12 | −0.04 [−0.08, 0.01] | 0.16 [0.12, 0.20] |
| middle third | 33 | 0.40 [0.35, 0.45] | 0.25 [0.19, 0.31] | −0.15 [−0.21, −0.09] | −0.02 [−0.06, 0.03] | 0.24 | −0.15 [−0.20, −0.09] | 0.27 [0.22, 0.31] |
| late third | 46 | 0.73 [0.66, 0.80] | 0.43 [0.38, 0.49] | −0.26 [−0.30, −0.22] | −0.03 [−0.07, 0.00] | 0.43 | −0.30 [−0.34, −0.26] | 0.46 [0.40, 0.51] |
| All | 120 | 0.46 [0.41, 0.52] | 0.29 [0.25, 0.33] | −0.18 [−0.21, −0.15] | −0.01 [−0.04, 0.01] | 0.27 | −0.17 [−0.20, −0.14] | 0.30 [0.27, 0.34] |

The clamp reference read as log-probability, and the top-10 overlap with both log-probability references, are in the summary rows. They give the same picture as Table 5.

## Limits

- **The scores read the direct path only, with the final norm frozen.** Both references read the whole model. So a score can match a reference only as far as the direct path carries the pole's effect. Early-layer poles act mostly through later layers, and every ranking agrees least with the references in the early third. The Jacobian lens reads the indirect path, and is out of scope here.
- **The log-probability references favour raw by construction at late layers.** At a last-layer pole, the change in `log p_j` is the raw weight times `s/σ`, minus a term that is the same for every token. So the log-probability references rank tokens almost as the logit lens does there. They are not a fair test of the post's scores. The probability references are the fair test, and they are the answer above.
- **Helpfulness answers another question.** It asks if a weight lowers the loss on the corpus, not how far it moves the output. A token that the pole makes much more probable, when that token is not the next token, costs loss. So helpfulness puts the tokens that the pole moves most near the bottom.
- **The frequency baseline is strong.** The probability references favour tokens that are probable anyway, because a change in probability scales with the probability. Frequency, which knows nothing of the pole, gets top-10 overlap as high as effectiveness, or higher, on the clamp reference. Effectiveness beats frequency on Spearman over all promoted tokens.
- **The sample.** 40 VERIFIED poles from each of three models. Qwen2.5-1.5B is left out, because another job held most of this machine's GPU, so the 1.5B model did not fit in float32. Qwen2.5-0.5B ran on the CPU.
- **The clamp prompts are few.** The clamp reference uses the five steering prompts, about 30 positions. The ablation reference uses the 20,000-token corpus sample.

## Reproduce

The run took about 10 minutes for pythia-70m and GPT-2 on a GPU, and about an hour for Qwen2.5-0.5B on the CPU. With a free GPU, one command runs all three:

```bash
uv run python scripts/vocab_effectiveness.py --out docs/analyses/vocab-effectiveness.jsonl
```

This run was split, and `--rows` joined the pole rows of the two parts:

```bash
uv run python scripts/vocab_effectiveness.py --device cuda --memory normal --model EleutherAI/pythia-70m --model openai-community/gpt2 --out small.jsonl
uv run python scripts/vocab_effectiveness.py --device cpu --memory normal --model Qwen/Qwen2.5-0.5B --out qwen.jsonl
uv run python scripts/vocab_effectiveness.py --rows small.jsonl --rows qwen.jsonl --out docs/analyses/vocab-effectiveness.jsonl
```
