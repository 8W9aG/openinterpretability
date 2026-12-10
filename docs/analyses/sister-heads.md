# Sister heads across models

`open-interpretability head-sisters` matches each VERIFIED attention head with the heads of another model whose strength over the corpus correlates best with it (#4438). It is the method of [sister neurons](sister-neurons.md), for heads. This note reports the first run, of 2026-11-29, and a second run of 2026-12-04. The second run added the heads that were VERIFIED since then, and a null for the mutual test (#7745). Rows: `sister-heads.jsonl`.

## Method

The source heads are the 56 heads whose standing was VERIFIED: 44 of pythia-70m, 8 of GPT-2 small, 2 of Qwen2.5-1.5B and 2 of Qwen2.5-0.5B. Each one is matched against the three other models, so there are 12 ordered pairs and 168 rows. The first run matched 49 of these heads (147 rows). The second run matched the 7 new heads and kept the first run's rows.

A head has no sign, so its series is its strength, `|W_O,h (z_t − z̄_h)|` (`docs/PROTOCOL.md` §1). Here `z̄_h` is the head's mean output over the whole corpus, with each text's first token left out. The scan takes its mean over the scan corpus instead.

Each model read `corpus.jsonl` (500 pile-10k documents) once per run, in float32, in two passes. The first run used the CPU, and the second used MPS. The first pass took each head's mean output. The second took every head's strength at every position. GPT-2 reads at most 1,024 tokens, so it read a few long documents only in part. Two models are compared at the token ends that both tokenizations share, as for neurons. Coverage is the share of the source model's positions that pair. It was 84% to 100%.

For each source head, every head of every layer of the other model is a candidate. That is 48 heads for pythia-70m, 144 for GPT-2, 336 for Qwen2.5-1.5B and 336 for Qwen2.5-0.5B. The 5 best by Pearson correlation are kept. Each match's best partner back among all heads of the source model says whether the match is mutual.

The rotated reference turns the match's layer by a Haar-random rotation `R` of its concatenated head outputs. It turns `W_O` by `R^T`. The layer's write to the residual stream stays the same, but it is cut into pseudo-heads that aren't the model's own. `rotated` is the best correlation that the source head reaches with one of them. A *sister* is a mutual best match above that reference.

The first run took 2.4 hours, with a peak of 20 GB. Qwen2.5-1.5B took about 1.5 hours of it.

### The null of the mutual test

A shuffle null tells how many mutual best matches a pair gets by chance. For each pair, the other model's paired rows are shifted circularly inside each text. The random offset is between a quarter and three quarters of the text's paired rows. A shift keeps each series' values and its order inside a text, but it breaks the alignment of the two models' tokens. Then the mutual test runs again, for every source head of the pair. Each pair gets 100 seeded shifts (`--shifts`), and the same shifts serve every head of the pair. A row keeps the shifts in which its head had a mutual best match (`null_hits`).

*Null* is the mean count of mutual heads per shift. The one-sided p is `(1 + n) / (1 + 100)`, where `n` counts the shifts with at least as many mutual heads as the observed count. So the smallest p is 1/101 = 0.0099. The second run filled the null of the first run's rows from the same corpus, and left their matches as they were.

## Results

| Pair | Heads | Median best r | Median rotated | Mutual | Null | p | Sisters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m → Qwen2.5-0.5B | 44 | 0.44 | 0.27 | 22 | 5.48 | 0.0099 | **22 (50%)** |
| pythia-70m → Qwen2.5-1.5B | 44 | 0.40 | 0.27 | 24 | 5.27 | 0.0099 | **24 (55%)** |
| pythia-70m → GPT-2 | 44 | 0.38 | 0.21 | 22 | 2.38 | 0.0099 | **22 (50%)** |
| GPT-2 → pythia-70m | 8 | 0.66 | 0.63 | 2 | 0.20 | 0.0099 | 2 |
| GPT-2 → Qwen2.5-0.5B | 8 | 0.69 | 0.59 | 3 | 0.00 | 0.0099 | 3 |
| GPT-2 → Qwen2.5-1.5B | 8 | 0.72 | 0.48 | 4 | 0.00 | 0.0099 | 4 |
| Qwen2.5-1.5B → Qwen2.5-0.5B | 2 | 0.54 | 0.41 | 1 | 0.00 | 0.0099 | 1 |
| Qwen2.5-1.5B → GPT-2 | 2 | 0.49 | 0.25 | 1 | 0.00 | 0.0099 | 1 |
| Qwen2.5-1.5B → pythia-70m | 2 | 0.40 | 0.25 | 0 | 0.00 | 1 | 0 |
| Qwen2.5-0.5B → Qwen2.5-1.5B | 2 | 0.49 | 0.29 | 2 | 0.00 | 0.0099 | 2 |
| Qwen2.5-0.5B → GPT-2 | 2 | 0.32 | 0.22 | 0 | 0.00 | 1 | 0 |
| Qwen2.5-0.5B → pythia-70m | 2 | 0.29 | 0.23 | 0 | 0.00 | 1 | 0 |

**Half of the VERIFIED heads have a sister.** Of the 168 rows, 81 have a sister. 43 of the 56 heads have a sister in at least one other model. 12 have one in every other model: 11 of pythia-70m and GPT-2's L5/H5.

**Every pair with a mutual match has more than its null.** 9 pairs have a mutual match. In each of them, no shift gave as many mutual heads as the observed count. So p = 0.0099, the smallest that 100 shifts can give. pythia-70m's pairs have the largest null: 2.4 to 5.5 mutual heads of 44 per shift, at most 7 in one shift. They have 22 to 24 mutual heads. The pairs from the larger models have a null of 0 to 0.2. There, a match must be the best of 336 or 144 candidates both ways. So the mutual test isn't satisfied by chance, even with pythia-70m's 48 heads. A p of 0.0099 for a pair of 2 heads says only that no shift gave a mutual match. It doesn't say that the pair's count is large.

**A sister sits at about the same relative depth.** The median gap in relative depth, layer over the depth of the last layer, is 0.09 between a head and its sister, in both runs. For example, pythia-70m's L5/H5 (depth 1.00) matches GPT-2's L10/H5 (0.91) at r = 0.54. That is far above its rotated reference of 0.04. GPT-2's L10/H9 (0.91) matches Qwen2.5-1.5B's L23/H11 (0.85) at r = 0.53, against 0.10.

**The rotated reference decided no row.** Each mutual best match was also above its reference, in both runs. So the mutual test alone found the sisters, and the null shows that the mutual test is not met by chance. The reference still gives each sister's margin.

**GPT-2's heads correlate well with everything.** Their median best r is 0.66 to 0.72, the highest of any model. But their median rotated reference is 0.48 to 0.67, so the margins are small. The strengths of these heads seem to follow a quantity that the whole layer writes, not one head's own behaviour.

## Limits

- **Few heads, so a mutual match comes more easily.** pythia-70m has only 48 heads. So a random pair of series is a mutual best match much more often than in a neuron search, with 233,472 poles. The null measures this: 2.4 to 5.5 chance mutual heads of 44 in pythia-70m's pairs. A shift keeps each text's own statistics, so a head whose strength follows the text, not the token, can still match in the null. The null counts such matches as chance.
- **100 shifts.** The smallest p is 0.0099. Run with a larger `--shifts` for a finer p.
- **Strength, not attention patterns.** Two heads can write with the same strength for different reasons. Whether a sister does the same thing is a further test: the head's explanation tested on its sister.
- **One corpus.** Every number comes from the 500 documents of `corpus.jsonl`.

## Reproduce

```bash
open-interpretability head-sisters --device cpu
```

The run resumes: a head with a row in `docs/analyses/sister-heads.jsonl` for a model is skipped. A row with no null gets one, when the row's corpus is `--corpus`. `--shifts` sets the number of shifts per pair (default 100). At the end, the command prints each pair's mutual count, null and p. The site's head pages don't show these rows yet (#7683).
