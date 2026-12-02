# How many neuron kinds has the random arm not seen yet? (#3542)

This page counts the kinds of neuron pole that the registry's random arm has found. It estimates how many it hasn't found yet, with species-richness estimators from ecology. It is Part 1 of #3542. The paper follows once the estimators' sources can be read and cited.

## Method

- **The samples.** Each random-arm pole counts once, at its first draw (`provenance.selection == "random"`). A draw that the scan stopped counts too, as its own kind: `unauditable.default_on` (933 draws) or `unauditable.dead` (24 draws). In all, that is 3,632 draws.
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

## Limits

- **Provisional codes.** Codebook 0.1 is provisional, and one Sonnet coder coded the registry (`docs/codebook/reliability.md`). A kind is the explanation's category, so a wrong explanation gives a wrong kind.
- **A first explanation only.** A pole's kind is its first explanation's code, which a later attempt may change.
- **Uncited estimators.** The paper will cite the estimators' sources. They couldn't be read yet (#3542, the Question of 2026-12-02).

Reproduce: `uv run python scripts/unseen_types.py --out docs/analyses/unseen-types.json`.
