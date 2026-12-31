# Neuron to Graph

**Citation.** Alex Foote, Neel Nanda, Esben Kran, Ioannis Konstas, Shay B. Cohen and Fazl Barez. "Neuron to Graph: Interpreting Language Model Neurons at Scale". arXiv 2305.19911v1, 31 May 2023. [Paper](https://arxiv.org/abs/2305.19911). [Code](https://github.com/alexjfoote/Neuron2Graph). The listed affiliations are Apart Research, Independent, Heriot-Watt University, the University of Edinburgh and the University of Oxford. The HTML does not show which author has which affiliation. Preprint, no venue given. The paper names no funding. It uses DistilBERT and one Tesla T4 GPU.

**Status.** Used. `open-interpretability n2g-baseline` (`openinterpretability/scans/n2g.py`, `openinterpretability/harness/n2g.py`, #3219) builds N2G graphs as a floor that uses no language model. `docs/PROTOCOL.md` §4 and `docs/analyses/n2g-baseline.md` report it. #8713 would add the augmentation step that the repo leaves out.

**Read.** The abstract page and the v1 HTML, on 2026-12-03. A model read the text in two passes and reported it to us, with short quotes. All sections came back as the paper's own text: sections 1 to 6, the references and appendices A to C. We saw the figure captions, but not the figures. We did not read the code repository.

## Summary

**Claim.** Neuron to Graph (N2G) turns a language-model neuron's top dataset examples into a graph of token patterns. The graph predicts the neuron's activation on new text, and a program can search and compare the graphs of many neurons.

**Method.**

- **Model and units.** All MLP neurons of a six-layer SoLU model trained on the Pile. SoLU was chosen "to minimise polysemanticity".
- **Data.** The top 20 examples of each neuron from NeuroScope, 1,024 tokens each. They are split at random into 10 for training and 10 for test.
- **Prune.** Keep the shortest context that ends at the peak token and keeps at least half of its activation.
- **Saliency.** Replace each token in turn by a padding token. A token is important when the drop in activation is "above the threshold". The paper gives no value for this threshold.
- **Augment.** DistilBERT proposes substitutes for the important tokens. A new example is kept when it keeps at least half of the activation.
- **Graph.** Each pruned example becomes a path in a trie, read backwards from the peak. Important tokens stay exact, and the others match any token. Each end stores the activation over the largest one seen.
- **Prediction and metrics.** The prediction is the largest stored value among the paths that match. A token fires above 0.5. Precision, recall and F1 are computed per neuron on the test examples, then averaged over a layer.
- **Baselines.** A token lookup, which maps each training token to its largest activation, and a lookup of the 5 tokens before.

**Findings, as the source reports them.** Table 1, averaged over each layer's neurons. The caption says the statistics are "only computed for the tokens on which the neuron fired".

| Layer | N2G precision | N2G recall | N2G F1 | Token lookup F1 | n-gram lookup F1 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.67 | 0.84 | 0.68 | 0.53 | 0.17 |
| 1 | 0.64 | 0.82 | 0.65 | 0.44 | 0.18 |
| 2 | 0.56 | 0.75 | 0.55 | 0.37 | 0.17 |
| 3 | 0.45 | 0.71 | 0.45 | 0.30 | 0.18 |
| 4 | 0.39 | 0.66 | 0.38 | 0.28 | 0.18 |
| 5 | 0.38 | 0.68 | 0.37 | 0.27 | 0.28 |

The n-gram lookup has the best precision in every layer, from 0.86 to 0.97. The token lookup has the best recall in every layer, from 0.78 to 0.90. The graphs of all neurons took about 48 hours on one T4. A search over the graphs found 60 pairs of neurons with more than 90% overlap in context and activating tokens. In appendix A, a polysemantic neuron shows as separate subgraphs, one each for Dutch, English and Swedish phrases.

## Where the claims go beyond the evidence

**One model, chosen to be easy.** Every number comes from one six-layer SoLU model, which was picked for its few polysemantic neurons. The authors say themselves that standard models could make N2G capture less.

**Precision on firing tokens only.** The caption says the statistics use only the tokens on which the neuron fired. Precision needs the tokens where the neuron is silent, so the table may not measure false positives. The text does not resolve this.

**Ten test examples per neuron, all top examples.** The test set is the other half of the top 20. So the scores say how well N2G finds the top behaviour again, not how it does on typical text. This is the recall-only problem of [Beyond Top Activations](beyond-top-activations.md).

**No spread and no counts.** Table 1 gives means only, with no intervals, seeds or neuron counts per layer. The F1 is averaged per neuron, so it is not the F1 of the mean precision and recall.

**No null.** There is no random or untrained baseline. The two lookups are the only comparison, and each wins on one of the two measures.

**An unstated threshold.** The saliency threshold, which decides which tokens stay exact, has no value in the text. The authors credit the 0.5 pruning ratio to "empirical guidance".

**Credit.** The authors state that precision and recall fall in deeper layers, and that larger models will make this worse. They release the code.

## Use in this repo

**The repo already runs N2G as an explainer floor.** `openinterpretability/scans/n2g.py` keeps the paper's pruning rule and its backwards trie, with wildcards for tokens that are not important. Masking uses the pad token, as the paper does. The repo sets the importance threshold to 0.5 (`IMPORTANCE`), because the paper gives none. It caps the context at 64 tokens, because a held-out window has 32.

**The repo's scoring is stricter than the paper's.** N2G is scored on each record's own held-out windows, which include inactive windows, with no judge. So the repo's numbers count false positives that Table 1 may not. Over 4,531 held-out experiments, N2G scored detection 0.56 against the agent's 0.61. Over 4,151, it scored fuzzing 0.51 against 0.58 (`docs/analyses/n2g-baseline.md`). Over VERIFIED experiments, N2G reached 39% of the agent's lead over chance on detection and 19% on fuzzing.

**The augmentation step is missing.** The repo leaves out the DistilBERT step, so a graph matches only tokens from its own top examples, and its recall is a lower bound. #8713 adds it. The paper's own numbers do not show how much the step adds, because it reports no ablation of it.

**The paper's token lookup could sit below N2G.** The token lookup had higher recall than N2G in every layer, with lower precision. The repo has no such baseline. It would show how much of N2G's score comes from its context and how much from the activating token alone. #8836 holds this.

**What the bears-on tag names.** The issue tagged `explanation-simulation-scoring`. N2G is a simulator with no language model, so the tag fits. The code that uses the paper is the N2G baseline above.

**The graphs as a search tool are not used.** The paper's search over graphs and its neuron-similarity pairs have no counterpart here. The registry compares units by their text explanations and records, and no open issue plans a graph search.
