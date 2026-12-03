# Layers across models, by relative depth

Do two models' layers correspond by relative depth? This note tests it on the registry's sisters (#4441). A *sister* is a mutual best match above the rotated reference (`docs/analyses/sister-neurons.md`, `docs/analyses/sister-heads.md`). The sister search compares a unit with every layer of the other model, so the search does not force sisters to the same depth. Numbers: `layer-depth.json`, from `scripts/layer_depth.py`. Run 2026-12-03.

## Method

- **Relative depth** of a layer is `layer / (layers − 1)`: 0 is the first layer and 1 the last. The site's sister graph places units by the same value.
- **Sisters.** Every sister in `sister-neurons.jsonl` and `sister-heads.jsonl`. A pair that both models' searches found counts once. That gives 461 neuron-pole sisters and 73 head sisters over the six pairs of the four configured models.
- **Gap.** For each sister, the absolute difference between its two units' relative depths. The statistic is the median gap of a model pair.
- **Chance.** The script shuffles the second model's depths among the pair's sisters, 10,000 times with seed 4441. It takes the median gap of each shuffle. The shuffle keeps both models' depth distributions, for example the many VERIFIED poles at layer 0. It breaks only the pairing. Uniformly random layers would give an easier null. *p* is the share of shuffles whose median gap is at most the observed one, with the +1 correction. So its floor is 0.0001. The pooled test shuffles within each pair.
- **Layer map.** Each layer of the first model has a *found* layer in the second. That is the layer nearest the median relative depth of its sisters there. The *predicted* layer is the one at the layer's own relative depth.

## Results

| Units | Pair (layers) | Sisters | Median gap | Chance | *p* | Spearman | Signed gap | Map within 1 layer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| neuron | pythia-70m (6) ↔ Qwen2.5-0.5B (24) | 79 | 0.096 | 0.391 | 0.0001 | 0.88 | −0.043 | 1 of 6 |
| neuron | pythia-70m (6) ↔ Qwen2.5-1.5B (28) | 74 | 0.163 | 0.400 | 0.0001 | 0.78 | −0.067 | 1 of 6 |
| neuron | pythia-70m (6) ↔ GPT-2 (12) | 90 | 0.091 | 0.400 | 0.0001 | 0.89 | 0.000 | 6 of 6 |
| neuron | Qwen2.5-0.5B (24) ↔ Qwen2.5-1.5B (28) | 110 | 0.045 | 0.330 | 0.0001 | 0.90 | +0.013 | 16 of 24 |
| neuron | Qwen2.5-0.5B (24) ↔ GPT-2 (12) | 61 | 0.079 | 0.324 | 0.0001 | 0.84 | 0.000 | 11 of 17 |
| neuron | Qwen2.5-1.5B (28) ↔ GPT-2 (12) | 47 | 0.199 | 0.343 | 0.012 | 0.68 | +0.047 | 3 of 17 |
| head | pythia-70m (6) ↔ Qwen2.5-0.5B (24) | 22 | 0.104 | 0.356 | 0.0003 | 0.92 | 0.000 | 1 of 6 |
| head | pythia-70m (6) ↔ Qwen2.5-1.5B (28) | 23 | 0.089 | 0.319 | 0.0002 | 0.90 | −0.082 | 2 of 6 |
| head | pythia-70m (6) ↔ GPT-2 (12) | 19 | 0.109 | 0.327 | 0.0007 | 0.90 | −0.036 | 5 of 6 |
| head | Qwen2.5-0.5B (24) ↔ Qwen2.5-1.5B (28) | 2 | 0.104 | 0.104 | 1.0 | — | +0.104 | 0 of 2 |
| head | Qwen2.5-0.5B (24) ↔ GPT-2 (12) | 3 | 0.063 | 0.241 | 0.17 | — | +0.063 | 3 of 3 |
| head | Qwen2.5-1.5B (28) ↔ GPT-2 (12) | 4 | 0.066 | 0.162 | 0.086 | — | −0.066 | 4 of 4 |

The signed gap is the median of the depth in the second model less the depth in the first. The table gives no Spearman for pairs with fewer than 5 sisters.

**Sisters sit at the same relative depth, far more than chance.** Pooled over pairs, the median gap of neuron sisters is 0.087 against 0.362 by chance, and of head sisters 0.089 against 0.304 (both *p* = 0.0001). Every neuron pair passes on its own, and so does every head pair with more than 4 sisters. The sibling pair, Qwen2.5-0.5B ↔ 1.5B, aligns best (median gap 0.045, about one layer). Its sisters all come from one training recipe. The weakest is Qwen2.5-1.5B ↔ GPT-2 (0.199, *p* = 0.012), from 47 sisters.

**It is not only layer 0.** Many VERIFIED poles at layer 0 detect tokens, and their sisters are at layer 0 too. Leave out every sister with a unit at layer 0. Then the median gap is 0.106 against 0.296 for neurons (337 sisters). For heads it is 0.096 against 0.261 (62). Both stay at *p* = 0.0001.

**The relation bends between a shallow model and a deep one.** Pythia-70m's middle layers find their sisters shallower in Qwen than relative depth predicts. Its layer 3 (depth 0.6) maps to layer 10 of Qwen2.5-0.5B (0.43), not layer 14. Its layer 2 (0.4) maps to layer 1 of Qwen2.5-0.5B and layer 3 of Qwen2.5-1.5B. Against both Qwen models, only layer 0 maps within one layer of the prediction. Against GPT-2, every layer of Pythia does. So relative depth puts the layers in the right order (Spearman 0.78 to 0.90). But across a large gap in depth, a linear map is only a first approximation. With 6 layers against 24, one shallow layer does the work of several deep ones. This data can't say where in that span a feature forms.

## Limits

- The test uses only sisters, and sisters come from VERIFIED units only. VERIFIED units cluster at some layers, which is why the null keeps each model's depth distribution.
- The three Qwen head pairs have 2 to 4 sisters each: too few to test.
- The layer map uses a median of few sisters at most layers. A layer with 1 or 2 sisters can land anywhere.
- One corpus, as in the sister searches.

## Rerun

```bash
uv run python scripts/layer_depth.py          # rewrites layer-depth.json from the sister rows
uv run python scripts/layer_depth.py --check  # fails if the file is stale
```

The numbers are those of the sister rows on the run date. After a new sister search, rerun the script and update the tables.
