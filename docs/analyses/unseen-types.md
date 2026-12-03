# How many neuron kinds has the random arm not seen yet? (#3542)

This page counts the kinds of neuron pole that the registry's random arm has found. It estimates how many it hasn't found yet, with species-richness estimators from ecology. It holds Parts 1 and 2 of #3542. The paper is [`papers/unseen-neuron-types/`](../../papers/unseen-neuron-types/README.md).

## Method

- **The samples.** Each random-arm pole counts once, at its first draw (`provenance.selection == "random"`). A draw that the scan stopped counts too, as its own kind: `unauditable.default_on` (923 draws) or `unauditable.dead` (24 draws). In all, that is 3,632 draws.
- **The kinds.** A pole's kind is the code of its first explanation in codebook 0.1 (`docs/codebook/codes-v0.1.jsonl`), at the coarse level (13 codes) or the fine level (27 codes). The VERIFIED poles are counted apart, each at the code of its VERIFIED explanation.
- **The estimators.** For each sample, `scripts/unseen_types.py` gives:
  - the accumulation curve, the mean number of kinds seen after each number of draws, over 200 random orders.
  - the bias-corrected Chao1 estimate of the total number of kinds, with a log-normal 95% interval.
  - the estimated sample coverage, 1 − f₁/n, where f₁ is the number of kinds seen once. Coverage estimates the chance that the next draw is a kind already seen.
- **The results:** [`unseen-types.json`](unseen-types.json).

## Results

**At the codebook's resolution, the random arm has seen every kind.** Over all models, every coarse kind and every fine kind occurs, and none occurs only once. So Chao1 equals the observed count and the coverage is 1.

| Sample | Draws | Kinds seen | Seen once | Chao1 (95% interval) | Coverage |
| --- | ---: | ---: | ---: | --- | ---: |
| All, coarse | 3,632 | 15 | 0 | 15.0 (15.0–15.0) | 1.000 |
| All, fine | 3,632 | 29 | 0 | 29.0 (29.0–29.0) | 1.000 |
| VERIFIED, coarse | 735 | 13 | 0 | 13.0 (13.0–13.0) | 1.000 |
| VERIFIED, fine | 735 | 27 | 0 | 27.0 (27.0–27.0) | 1.000 |

The counts include the two unauditable kinds, so 15 = 13 + 2 and 29 = 27 + 2. The VERIFIED poles have every explanation kind, so no kind is found only on poles that failed.

**Within one model and one third of its layers, a few fine kinds are still unseen.** These are the samples whose coverage is below 0.99 at the fine level:

| Model, layers | Draws | Kinds seen | Seen once | Chao1 (95% interval) | Coverage |
| --- | ---: | ---: | ---: | --- | ---: |
| Qwen2.5-1.5B, late | 68 | 23 | 6 | 24.5 (23.2–32.9) | 0.912 |
| Qwen2.5-1.5B, early | 94 | 20 | 5 | 22.5 (20.4–36.8) | 0.947 |
| Qwen2.5-1.5B, middle | 119 | 21 | 4 | 24.0 (21.4–43.8) | 0.966 |
| pythia-70m, middle | 342 | 28 | 5 | 31.3 (28.5–50.0) | 0.985 |
| Qwen2.5-0.5B, early | 271 | 25 | 4 | 27.0 (25.2–41.0) | 0.985 |
| pythia-70m, early | 379 | 24 | 5 | 29.0 (24.8–56.1) | 0.987 |
| Qwen2.5-0.5B, middle | 300 | 25 | 4 | 27.0 (25.2–41.0) | 0.987 |

Qwen2.5-1.5B has the fewest draws, so it has the most unseen kinds. In its late layers, about one draw in eleven is still of a kind that its sample hasn't shown. The other models' thirds are close to complete.

## What it means

**The vocabulary, not the sample, limits the count.** A coverage of 1 means that new random draws will add samples, but not new codebook kinds. That doesn't mean that the models have only 13 or 27 kinds of neuron. It means that the codebook can name only 13 or 27. So the question of how many kinds remain unseen depends on a vocabulary that the neurons don't choose, as the issue's emic/etic addition warns.

**The next part tests that limit.** Part 2 clusters the random-arm poles without labels, on their top-example windows, with the method and the number of clusters set before the run. Then it codes a sample from each cluster. The share of clusters that get no clear code estimates what the registry misses because of its vocabulary.

## Part 2: kinds that the codebook can't name?

**The method, posted on #3542 before the run** (`scripts/unseen_clusters.py`, results in [`unseen-clusters.json`](unseen-clusters.json)):

- **The text:** the 2,685 random-arm poles that have examples. Each pole's text is the window around the peak of each of its first 10 examples (12 tokens before, 3 after).
- **The clusters:** the text is embedded with `all-MiniLM-L6-v2` and clustered by k-means into 27 clusters, the number of fine codes.
- **The measure:** a cluster's purity is the share of its poles with its commonest coarse code. It has a clear code at a purity of 2/3 or more. Codes shuffled across poles, with the cluster sizes kept, give the null.

**The result.** No cluster has a clear code: 0 of 27, against a null of 0 (97.5th percentile 0). The mean purity is 0.322, against 0.224 in the null. The purest clusters reach 0.59.

**What it means: this test can't answer the question.** The clusters follow the text that the poles fire on, not what they do with it:

- **By source:** Python code, French, Shakespeare, medical and financial reports, Chinese and Japanese, Turkish, and licence boilerplate each make a cluster.
- **By shared corpus:** several clusters gather poles that were scanned on the same short documents, such as "def add(a, b)" and "Bonjour, je m'appelle Marie".

The codebook's codes name a pole's role: a chunk completion, a part of speech, a token set. Two poles with one role can fire on unrelated text, and two poles on one text can have different roles. So a low purity here says that text and role are different axes. It doesn't show kinds that the codebook can't name. The mean purity above the null shows that the two axes are related, but weakly.

**What would answer it.** The poles need to be compared by what they do, not by the text they saw. Co-activation on one shared corpus (#3535) is one such representation. #3542 records this as the result of Part 2, and Part 2's question stays open.

## Limits

- **Provisional codes.** Codebook 0.1 is provisional, and one Sonnet coder coded the registry (`docs/codebook/reliability.md`). A kind is the explanation's category, so a wrong explanation gives a wrong kind.
- **A first explanation only.** A pole's kind is its first explanation's code, which a later attempt may change.
- **Estimators credited, not read.** The paper takes both estimators from Chao and Jost (2012), who credit Good (1953) and Chao (1984). Those two were not read.

Reproduce: `uv run python scripts/unseen_types.py --out docs/analyses/unseen-types.json`.

## Part 3: poles clustered by co-activation (#8465)

Each of the 2,575 MLP neuron poles of Part 2 is described by its largest activation on each of 300 shared documents. k-means makes 27 clusters, and the purity measure and the null are those of Part 2. The run is `scripts/unseen_coactivation.py`, and its data is [`unseen-coactivation.json`](unseen-coactivation.json).

No cluster has a clear code: 0 of 27, and the shuffled codes also give 0. The purest cluster has a purity of 0.46. The mean purity is 0.261, against 0.228 when the codes are shuffled. Every cluster holds poles of all four models. This test can neither show nor exclude kinds that the codebook cannot name, because the shuffle gives the same result. #8494 repeats it with other seeds and cluster counts. The paper is [`papers/unseen-neuron-types/`](../../papers/unseen-neuron-types/README.md).
