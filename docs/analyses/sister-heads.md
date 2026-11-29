# Sister heads across models

`open-interpretability head-sisters` matches each VERIFIED attention head with the heads of another model whose strength over the corpus correlates best with it (#4438). It is the method of [sister neurons](sister-neurons.md), for heads. This note reports the first run. Rows: `sister-heads.jsonl`. Run 2026-11-29.

## Method

The source heads are the 49 heads whose standing was VERIFIED: 39 of pythia-70m, 7 of GPT-2 small, 2 of Qwen2.5-1.5B and 1 of Qwen2.5-0.5B. Each one is matched against the three other models, so there are 12 ordered pairs and 147 rows.

A head has no sign, so its series is its strength, `|W_O,h (z_t − z̄_h)|` (`docs/PROTOCOL.md` §1). Here `z̄_h` is the head's mean output over the whole corpus, with each text's first token left out. The scan takes its mean over the scan corpus instead.

Each model read `corpus.jsonl` (500 pile-10k documents) once, in float32 on the CPU, in two passes. The first pass took each head's mean output. The second took every head's strength at every position. GPT-2 reads at most 1,024 tokens, so it read a few long documents only in part. Two models are compared at the token ends that both tokenizations share, as for neurons. Coverage is the share of the source model's positions that pair. It was 84% to 100%.

For each source head, every head of every layer of the other model is a candidate. That is 48 heads for pythia-70m, 144 for GPT-2, 336 for Qwen2.5-1.5B and 336 for Qwen2.5-0.5B. The 5 best by Pearson correlation are kept. Each match's best partner back among all heads of the source model says whether the match is mutual.

The rotated reference turns the match's layer by a Haar-random rotation `R` of its concatenated head outputs. It turns `W_O` by `R^T`. The layer's write to the residual stream stays the same, but it is cut into pseudo-heads that aren't the model's own. `rotated` is the best correlation that the source head reaches with one of them. A *sister* is a mutual best match above that reference.

The run took 2.4 hours, with a peak of 20 GB. Qwen2.5-1.5B took about 1.5 hours of it.

## Results

| Pair | Heads | Median best r | Median rotated | Sisters |
| --- | --- | --- | --- | --- |
| pythia-70m → Qwen2.5-0.5B | 39 | 0.44 | 0.27 | **22 (56%)** |
| pythia-70m → Qwen2.5-1.5B | 39 | 0.41 | 0.26 | **23 (59%)** |
| pythia-70m → GPT-2 | 39 | 0.38 | 0.20 | **19 (49%)** |
| GPT-2 → pythia-70m | 7 | 0.70 | 0.67 | 2 |
| GPT-2 → Qwen2.5-0.5B | 7 | 0.70 | 0.59 | 3 |
| GPT-2 → Qwen2.5-1.5B | 7 | 0.72 | 0.48 | 3 |
| Qwen2.5-1.5B → Qwen2.5-0.5B | 2 | 0.54 | 0.41 | 1 |
| Qwen2.5-1.5B → GPT-2 | 2 | 0.49 | 0.25 | 1 |
| Qwen2.5-1.5B → pythia-70m | 2 | 0.40 | 0.25 | 0 |
| Qwen2.5-0.5B → Qwen2.5-1.5B | 1 | 0.62 | 0.39 | 1 |
| Qwen2.5-0.5B → GPT-2 | 1 | 0.43 | 0.25 | 0 |
| Qwen2.5-0.5B → pythia-70m | 1 | 0.38 | 0.26 | 0 |

**Half of the VERIFIED heads have a sister.** Of the 147 rows, 75 have a sister. 37 of the 49 heads have a sister in at least one other model. 12 have one in every other model: 11 of pythia-70m and GPT-2's L5/H5.

**A sister sits at about the same relative depth.** The median gap in relative depth, layer over the depth of the last layer, is 0.09 between a head and its sister. For example, pythia-70m's L5/H5 (depth 1.00) matches GPT-2's L10/H5 (0.91) at r = 0.54. That is far above its rotated reference of 0.04. GPT-2's L10/H9 (0.91) matches Qwen2.5-1.5B's L23/H11 (0.85) at r = 0.53, against 0.10.

**The rotated reference decided no row.** Each mutual best match was also above its reference. So in this run, the mutual test alone found the sisters. The reference still gives each sister's margin.

**GPT-2's heads correlate well with everything.** Their median best r is 0.70, the highest of any model. But their median rotated reference is 0.48 to 0.67, so the margins are small. The strengths of these heads seem to follow a quantity that the whole layer writes, not one head's own behaviour.

## Limits

- **Few heads, so a mutual match comes easily.** pythia-70m has only 48 heads. So a random pair of series is a mutual best match much more often than in a neuron search, with 233,472 poles. This run has no null for the mutual test, such as a shuffle of one model's positions.
- **Strength, not attention patterns.** Two heads can write with the same strength for different reasons. Whether a sister does the same thing is a further test: the head's explanation tested on its sister.
- **One corpus.** Every number comes from the 500 documents of `corpus.jsonl`.

## Reproduce

```bash
open-interpretability head-sisters --device cpu
```

The run resumes: a head with a row in `docs/analyses/sister-heads.jsonl` for a model is skipped. The site's head pages don't show these rows yet (#7683).
