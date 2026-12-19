# One shared map of explanations for four models

We placed 1,998 studied neuron poles of four language models in one shared map, by the meaning of the text each pole fires on. The map is fitted once over all four, and a new pole is placed among its neighbours without moving the old ones. Each model's poles reach every region of the map, and every region of a finer cut into 29. Pooled over the corpora they were scanned on, most pairs of models spread over the regions less alike than shuffled labels would. But the scan corpus explains most of that difference. One model's poles from two corpora overlap 62–69% by region, against 84–92% for shuffled labels. We then placed all 4,238 mapped poles again from one fixed corpus. Most pairs of models still differ, but so do the same neurons in untrained copies of the models, and only the two models that share a tokenizer differ in neither. On this evidence the map can't attribute the remaining differences to what the models learned.

**Status:** Preprint. Work left: #14024 (separate the tokenizer from training)

## Introduction

Our set of tested explanations explains neurons one pole at a time, in four models. A pole is one sign of a neuron's activation, after Cammarata (2026). Each model page used to draw its own map of explanations, fitted to that model's poles alone, so a place on one map meant nothing on another. Huh et al. (2024) argue that the representations of different models converge "to a shared statistical model of reality". A shared map asks a narrower question of our own units. Do different models' explained neurons fall in the same regions of meaning, and does a new model fill in the space that the others made? It bears on research question 4, whether explanations carry across models ([research questions](../../docs/research-questions.md)). If two models' poles fall in different regions, their explanations can't carry.

The paper's contributions are these:

1. **One shared map that new poles extend.** All four models' poles share one fit. A new pole is placed among its nearest old ones, and no old point moves until a deliberate refit. A re-run on the same records moved none of the 1,998 points. *Limit:* the map places a pole by its top examples, so it is a map of text.
2. **No model keeps a region to itself.** Each model has poles in every region at 7, 14 and 29 regions, and in 57 to 60 of 60 (Figure 2). *Limit:* the studied poles are a sample of each model.
3. **Pooled over corpora, the models spread differently.** At the map's 7 regions, all six pairs overlap less than their shuffled nulls, $p \le 0.025$ (Table 3).
4. **The scan corpus explains most of the difference.** One model's poles from pile-10k and from the mixed corpus overlap 62–69%, against nulls of 84–92%. On pile-10k alone, no pair of models differs from its null, with $p$ from 0.48 to 0.995 (Table 4). *Limit:* those poles are small subsets, of 41 to 251 poles for each model.
5. **On one fixed corpus, the models differ about as much as untrained networks do.** With every mapped pole placed again from one corpus, five of six pairs still fall below their nulls at 7 regions. Four of six pairs of untrained twins do too, and the two Qwen models, which share a tokenizer, differ in neither (Table 5). Three of four models differ from their own untrained twin (Figure 5).

These results don't show that the four models learned the same concepts, or different ones. They show that our evidence can't yet separate what a model learned from its tokenizer and architecture.

## Related work

Huh et al. (2024) argue that representations in different models converge. They measure how alike two models are with a mutual nearest-neighbour metric: the average overlap of each input's nearest neighbours in the two models' representation spaces. This paper compares where units fall, not how inputs are arranged, and it uses our explained poles only. UMAP (McInnes et al., 2018) is a manifold-learning method for dimension reduction, and the map uses it for the layout. Leiden (Traag et al., 2019) finds communities that are guaranteed to be connected, and the map uses it for the regions. Sentence-BERT (Reimers & Gurevych, 2019) gives sentence embeddings that can be compared with cosine similarity. The embedder here, `all-MiniLM-L6-v2`, is one of them: a 6-layer MiniLM model (Wang et al., 2020), fine-tuned on over a billion sentence pairs. Our earlier study of such maps found that layouts keep only about half of each point's neighbours ([the study](../../docs/analyses/concept-map-feasibility.md)). The measure here therefore uses regions, not distances.

## Method

**The map.** The map's code (`openinterpretability/concept_map.py`) reads the newest record of every studied MLP neuron pole in our set of tested explanations, for four models: Pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. A pole's texts are its record's top examples, each cut to 20 tokens on each side of its peak. Lines of the package's 40-line sample corpus are left out, because a scan on it finds the same few lines for every neuron. A pole with no other text isn't placed, which leaves 1,998 poles. Each text is embedded with `all-MiniLM-L6-v2`. A pole's vector is the mean of its texts' embeddings. All poles of all models are centred on one pooled mean and L2-normalised. The layout is a two-dimensional UMAP, cosine, seed 0. The regions are Leiden communities of the 10-nearest-neighbour graph. The resolution is searched for the count nearest 8, which gave 7. Each region is named only from the explanations of its members that passed the adversarial review.

**Stable positions.** A later run keeps each old pole's position and region. A new pole goes at the similarity-weighted mean of its 10 nearest old poles, in their majority region. No fitted reducer is stored. Only a deliberate refit (`map --refit`) moves old points, and it starts from their old positions.

**The measure** (`openinterpretability/concept_regions.py`). A model's coverage is the share of regions that hold at least one of its poles. The overlap of two models is the histogram intersection of their region shares, 100% when the two spread alike. The null shuffles the model labels across all poles 200 times (seed 4586). It is the overlap that two models of those sizes would show if they drew from one spread. The one-sided $p$ counts the shuffles at or below the overlap seen, plus one, over 201, so the smallest $p$ is 0.005. A model's split-half overlap is the overlap of two random halves of its own poles. The partitions finer than the map's are Leiden cuts of the same graph, searched for 15, 30 and 60 regions (`scripts/concept_space_study.py`).

**The corpus control.** Each point records the family of the corpus its texts come from: `mixed` for every version of the mixed blend, else the dataset's name. Two families hold at least 40 poles of every model, pile-10k and the mixed corpus (Table 1).

**Table 1.** Each model's mapped poles, and how many come from each of the two shared corpus families.

| Model | Poles | On pile-10k | On the mixed corpus |
| --- | ---: | ---: | ---: |
| Pythia-70m | 293 | 41 | 251 |
| GPT-2 small | 724 | 251 | 302 |
| Qwen2.5-0.5B | 698 | 145 | 133 |
| Qwen2.5-1.5B | 283 | 104 | 161 |

**The one-corpus control.** The last experiment uses a later version of the map, which holds 4,267 poles. Of these, 4,239 belong to the four models: 1,922 of Pythia-70m, 895 of GPT-2 small, 984 of Qwen2.5-0.5B and 438 of Qwen2.5-1.5B. It takes new texts for each of them from one corpus, the first 2,000 documents of pile-10k (Gao et al., 2020) at a fixed commit, with no new review. Each model's tokenizer cuts each document into pieces of 128 tokens, at most 4 for each document, which gives about 720,000 tokens for each model. A token counts only from the 17th position of its piece, so that it has some context. A pole's texts are the 10 pieces with its highest activation, each cut to 20 tokens on each side of its peak, as on the map. One pole of GPT-2 never fires on this corpus and is not placed, which leaves 4,238. The untrained twin of a model is its architecture with fresh weights from the library's own initialiser (seed 0, float32). Its neuron at the same layer, index and sign gets the same scan. The regions don't move: each new pole goes to the majority region of its 10 nearest poles of the map, as a new pole does. The partitions are the map's 7 regions and the Leiden cuts of the map's graph nearest 30 and 60 regions, which gave 30 and 59. The measures are those above, each with its own 200 shuffles.

Agents wrote this study's code and text, and the maintainer directed it. The explanations that name the regions come from our audits.

## Every model reaches every region

![Every model's poles fill one shared space](media/fill.svg)

**Figure 1.** Every model's poles fill one shared space, and none keeps a region to itself. The 1,998 poles on the shared map, appearing in the order they were first studied. Shape and colour give the model.

The poles of all four models spread across the whole map, and each model's poles appear across it as the dates advance (Figure 1). Table 2 gives the map's 7 regions, by size, with each model's share of its poles in each. The names are the words that set apart a region's explanations that passed the adversarial review, so they are clues, not labels. Pythia-70m has 28% of its poles in the region of scripts and languages, against 11–20% for the others. Most of Pythia-70m's poles were scanned on the mixed corpus, which holds Wikipedia in ten languages. The section after next tests whether that is the model or the corpus.

**Table 2.** The map's regions, and each model's share of its poles in each.

| Region | Poles | Pythia-70m | GPT-2 | Qwen2.5-0.5B | Qwen2.5-1.5B |
| --- | ---: | ---: | ---: | ---: | ---: |
| guilty · penalty · penal | 443 | 16% | 23% | 24% | 22% |
| abbey · cyrillic · korean | 299 | 28% | 12% | 11% | 20% |
| sixty · land · feed | 297 | 14% | 14% | 16% | 16% |
| brackets · django · operator | 278 | 9% | 12% | 17% | 15% |
| clinical · disease · micro | 269 | 10% | 12% | 17% | 11% |
| effort · feminine · got | 262 | 15% | 19% | 8% | 9% |
| permission · gnu · unspaced | 150 | 7% | 8% | 8% | 7% |

![No model leaves a region empty until the map is cut into 60](media/coverage.svg)

**Figure 2.** No model leaves a region empty until the map is cut into 60. Each model's coverage at the map's 7 regions and at Leiden cuts of 14, 29 and 60 regions. The axis starts at 90%.

Every model reaches every region up to 29 regions (Figure 2). At 60 regions, Pythia-70m reaches 57, GPT-2 59, Qwen2.5-0.5B 60 and Qwen2.5-1.5B 58. The models with fewer poles miss more regions, as sampling alone would make them: Pythia-70m and Qwen2.5-1.5B have fewer than 300 poles each, against about 700 for the other two.

## Pooled over corpora, the models spread differently

![Pooled over scan corpora, most pairs of models spread less alike than chance](media/overlap.svg)

**Figure 3.** Pooled over scan corpora, most pairs of models spread less alike than chance. Each pair's overlap (solid dot) against its shuffled null (ring), at four partitions, with poles from every scan corpus.

**Table 3.** Each pair's overlap and shuffled null, at the map's 7 regions and at 60, with poles from every scan corpus.

| Pair | 7 regions | Null | $p$ | 60 regions | Null | $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m · Qwen2.5-0.5B | 75% | 93% | 0.005 | 65% | 79% | 0.005 |
| Pythia-70m · Qwen2.5-1.5B | 86% | 92% | 0.005 | 69% | 76% | 0.010 |
| Pythia-70m · GPT-2 | 83% | 93% | 0.005 | 70% | 80% | 0.005 |
| Qwen2.5-0.5B · Qwen2.5-1.5B | 89% | 93% | 0.025 | 77% | 79% | 0.129 |
| Qwen2.5-0.5B · GPT-2 | 87% | 95% | 0.005 | 80% | 84% | 0.005 |
| Qwen2.5-1.5B · GPT-2 | 86% | 93% | 0.005 | 76% | 79% | 0.075 |

At 7 regions every pair falls below its null (Table 3). At 60 regions four pairs do, and the two Qwen models come closest to theirs. Pythia-70m and Qwen2.5-0.5B differ most at every partition (Figure 3). Each model's split-half overlap at 7 regions is 89% for Pythia-70m and Qwen2.5-1.5B, and 93% for the two larger samples. Every pair with Pythia-70m falls below Pythia-70m's own split-half overlap. Halves are smaller samples than whole models, so the split-half overlap is a loose ceiling, and the shuffled null is the test.

## The scan corpus explains most of the difference

![The scan corpus, not the model, sets most of where the poles fall](media/control.svg)

**Figure 4.** The scan corpus, not the model, sets most of where the poles fall. Overlap against the shuffled null at the map's 7 regions: pairs pooled over corpora, pairs on pile-10k alone, and each model against itself across two corpora.

**Table 4.** The corpus control at the map's 7 regions.

| Comparison | Overlap | Null | $p$ |
| --- | ---: | ---: | ---: |
| Pythia-70m, pile-10k · mixed | 62% | 84% | 0.005 |
| GPT-2, pile-10k · mixed | 65% | 92% | 0.005 |
| Qwen2.5-0.5B, pile-10k · mixed | 66% | 89% | 0.005 |
| Qwen2.5-1.5B, pile-10k · mixed | 69% | 88% | 0.005 |
| Pythia-70m · Qwen2.5-0.5B, both on pile-10k | 86% | 84% | 0.602 |
| Pythia-70m · Qwen2.5-1.5B, both on pile-10k | 88% | 83% | 0.786 |
| Pythia-70m · GPT-2, both on pile-10k | 92% | 85% | 0.935 |
| Qwen2.5-0.5B · Qwen2.5-1.5B, both on pile-10k | 96% | 88% | 0.995 |
| Qwen2.5-0.5B · GPT-2, both on pile-10k | 91% | 91% | 0.478 |
| Qwen2.5-1.5B · GPT-2, both on pile-10k | 90% | 90% | 0.527 |

One model against itself across two corpora is further from its null than any two models are (Figure 4). On pile-10k, every pair sits at or above its null (Table 4). The two Qwen models, which share a tokenizer and training data, overlap 96%, the most of any pair. At 29 regions on pile-10k, Pythia-70m with GPT-2 falls below its null ($p = 0.035$). With six pairs, a Bonferroni threshold is 0.008, which it doesn't pass.

On the mixed corpus, four pairs fall below their nulls at 7 regions: Qwen2.5-0.5B with GPT-2 ($p = 0.005$), Qwen2.5-1.5B with GPT-2 ($p = 0.010$), Pythia-70m with Qwen2.5-0.5B ($p = 0.020$) and Pythia-70m with GPT-2 ($p = 0.035$). The mixed corpus is six versions of a blend whose parts changed between versions, and the models were scanned on different versions. So it controls the corpus less well than pile-10k does.

## On one corpus, the models differ about as much as untrained networks

The pile-10k control above rests on small subsets of each model's poles, which the audits happened to scan on that corpus. This section asks the question of every mapped pole. Each is placed again from one fixed corpus, and each model's untrained twin is scanned the same way, so that a difference between models can be set against what the architecture and the tokenizer give with no training.

![On one corpus the models still differ, and so do their untrained twins](media/fixed.svg)

**Figure 5.** On one corpus the models still differ, and so do their untrained twins. It shows overlap (solid dot) against the shuffled null (ring) at the map's 7 regions. There are four groups: pairs with the published texts of every corpus, pairs on one fixed corpus, pairs of untrained twins on that corpus, and each model against its own untrained twin.

**Table 5.** Each pair's overlap and shuffled null at the map's 7 regions: with the published texts, from one fixed corpus, and for the pair's untrained twins on that corpus.

| Pair | Published | Null | $p$ | One corpus | Null | $p$ | Untrained | Null | $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m · Qwen2.5-0.5B | 76% | 96% | 0.005 | 94% | 96% | 0.035 | 93% | 96% | 0.020 |
| Pythia-70m · Qwen2.5-1.5B | 83% | 95% | 0.005 | 89% | 95% | 0.005 | 93% | 95% | 0.070 |
| Pythia-70m · GPT-2 | 77% | 96% | 0.005 | 85% | 96% | 0.005 | 89% | 96% | 0.005 |
| Qwen2.5-0.5B · Qwen2.5-1.5B | 91% | 95% | 0.035 | 92% | 95% | 0.144 | 95% | 95% | 0.358 |
| Qwen2.5-0.5B · GPT-2 | 83% | 96% | 0.005 | 86% | 96% | 0.005 | 90% | 96% | 0.005 |
| Qwen2.5-1.5B · GPT-2 | 79% | 95% | 0.005 | 87% | 94% | 0.005 | 89% | 95% | 0.010 |

A fixed corpus moves every pair toward its null (Table 5). The pair that differed most with the published texts, Pythia-70m with Qwen2.5-0.5B, goes from 76% to 94%, against a null of 96%. The texts move most poles out of their published region: only 37% of Pythia-70m's poles stay in it at 7 regions, and 43% to 52% of the other models' poles. Both results agree with the section above, that the corpus sets much of where a pole falls. But five of six pairs still fall below their nulls, and four pass a Bonferroni threshold of 0.008 for six pairs. This suggests that the pile-10k subsets above had too few poles to show differences of this size.

The untrained twins show most of the same differences. Four of six pairs of twins fall below their nulls, and the pairs with GPT-2's tokenizer differ most, as the trained pairs do. The two Qwen models share a tokenizer and an architecture family, and they are the one pair that differs neither trained ($p = 0.144$) nor untrained ($p = 0.358$). Five of six trained pairs overlap less than their untrained pairs, by 2 to 5 points, and the sixth overlaps 0.3 points more. So training does not make the models more alike by region. At 30 regions, the trained pairs repeat the result at 7: five of six fall below their nulls with $p \le 0.01$, and the Qwen pair does not ($p = 0.607$). Five of six untrained pairs fall below their nulls at 30 regions, and five at 59.

Training does move a model's poles. GPT-2, Qwen2.5-0.5B and Qwen2.5-1.5B each overlap their own untrained twin less than the shuffled null, by 78%, 87% and 88% against nulls of 94% to 96% ($p = 0.005$ each). Pythia-70m overlaps its twin 96%, against a null of 97% ($p = 0.139$), at 7 regions. At 30 regions it falls below its null too, with 88% against 94% ($p = 0.005$). So a trained network's strongest texts differ from an untrained network's, but a pair of trained networks differs about as much as the same pair untrained.

## Discussion

The pooled result looks like a difference between models. The control says most of it is a difference between corpora. Pythia-70m differs most from the others pooled, and it is also the model scanned almost only on the mixed corpus. Its large share in the region of scripts and languages matches that corpus, which holds ten Wikipedia languages. On pile-10k, the four models' spreads are as alike as random splits of one spread.

The one-corpus control changes that reading in part. With every pole placed from one corpus, the differences shrink but most remain, so the small pile-10k subsets hid them. The untrained twins then show that the remaining differences don't need training. Two untrained networks with different tokenizers already place their strongest texts in different regions, by nearly as much as the trained pairs. The tokenizer is the likely cause, because it sets how one document is cut into pieces and windows. The Qwen pair, which shares one, is the one pair that differs neither trained nor untrained. That is one pair, though, and the architectures differ too, so the test is still to come (#14024). Training does change where a model's poles fall, because three of four models differ from their own twin. So the map sees training, but not yet a difference in what two models learned.

For research question 4 this is a modest result. The explained poles of four models fall in the same regions of meaning, so there is room for their explanations to carry. It does not say that a given pole has a matching neuron in another model. Our search for matching neurons answers that ([matching neurons](../../docs/analyses/sister-neurons.md)). It also does not separate learned concepts from the corpus's own topics, because an untrained network's strongest texts spread over the same regions, nearly as alike between models as the trained ones.

## Limitations

- **Positions read the corpus, not the neuron.** A pole is placed by the text it fires on most, and that text comes from whatever corpus the scan used. The shared map is a map of top examples.
- **The studied poles are not a fixed sample.** Our audits draw neurons at random, but it follows some up and stops on dead or default-on ones. Coverage therefore measures what has been studied.
- **The regions are coarse.** At 7 regions, coverage is 100% for every model and can't separate them. The finer cuts are Leiden partitions of the same graph, not separate fits.
- **Distances mean little.** Another layout keeps about half of each point's neighbours. The measure uses regions, not distances.
- **One untrained seed, and different tokenizers.** Each model has one untrained twin, so the twins' differences carry no spread over seeds. Each model also cuts the corpus with its own tokenizer, so its windows differ from another model's. #14024 holds both tests.
- **The one-corpus control uses a later map.** It places 4,238 poles, against the 1,998 of the earlier sections, and its published overlaps differ from Table 3 for that reason.
- **No correction across tests.** Each $p$ is per test. The text names the Bonferroni threshold where a result is near it.

## Conclusion

One shared map now holds every model's studied poles, and new poles extend it without moving the old ones. Each model reaches every region. The differences between models that the pooled data show come mostly from the scan corpus. With every pole placed from one corpus, most pairs still differ, but untrained copies of the same networks differ about as much, and only the pair with a shared tokenizer differs in neither. So the map can't yet attribute a difference between models to what they learned. These tests would go further:

- Give every model the same text windows, and run several untrained seeds, to separate the tokenizer from training (#14024).
- Repeat the measure as each model's studied poles grow. A new model's poles fill in the same regions, because the map keeps old positions.
- Compare the map's regions with the mutual nearest-neighbour alignment of Huh et al. (2024), which measures how alike two models' representations are.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). *Position: The Platonic Representation Hypothesis*. In Proceedings of the 41st International Conference on Machine Learning (PMLR 235, pp. 20617–20642). [PMLR](https://proceedings.mlr.press/v235/huh24a.html). Preprint: [arXiv:2405.07987](https://arxiv.org/abs/2405.07987).
- McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. Preprint. [arXiv:1802.03426](https://arxiv.org/abs/1802.03426).
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: Guaranteeing Well-Connected Communities*. Scientific Reports, 9, 5233. [arXiv:1810.08473](https://arxiv.org/abs/1810.08473).
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. Advances in Neural Information Processing Systems 33 (NeurIPS 2020). [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). Preprint: [arXiv:2002.10957](https://arxiv.org/abs/2002.10957).

## Appendices

### Reproduce

```bash
uv run --extra map open-interpretability map              # data/concept-maps/shared.json, no refit
uv run --extra map python scripts/concept_space_study.py  # papers/shared-concept-space/results.jsonl
# One corpus and the untrained twins: one scan per model, then the measure
for m in EleutherAI/pythia-70m openai-community/gpt2 Qwen/Qwen2.5-0.5B; do
  uv run --extra map python scripts/concept_space_one_corpus.py scan $m
  uv run --extra map python scripts/concept_space_one_corpus.py scan $m --untrained
done
uv run --extra map python scripts/concept_space_one_corpus.py scan Qwen/Qwen2.5-1.5B --batch 4
uv run --extra map python scripts/concept_space_one_corpus.py scan Qwen/Qwen2.5-1.5B --untrained --batch 4
uv run --extra map python scripts/concept_space_one_corpus.py measure  # one-corpus.jsonl
uv run python scripts/paper_figures.py                    # the figures
```

The one-corpus control reads [`NeelNanda/pile-10k`](https://huggingface.co/datasets/NeelNanda/pile-10k) at commit `127bfedcd5047750df5ccf3a12979a47bfa0bafa`, the first 10,000 documents of the Pile. Its card gives the licence as `bigscience-bloom-rail-1.0`. The scans ran in float32 on one 12 GB GPU, in about six minutes for all eight networks, and the measure embeds on the GPU in about five minutes. The untrained twins' seed is 0.

The seeds are fixed: UMAP `random_state=0`, Leiden seed 0 and the shuffles' seed 4586. The study embeds every pole again on CPU, in about ten minutes. The site's [concept atlas](https://open-interpretability.com/models/atlas.html) draws the same map, and each model page draws it with that model's poles marked.
