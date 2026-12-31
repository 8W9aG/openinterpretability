# Pointer Sentinel Mixture Models

**Citation.** Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, of MetaMind, a Salesforce company (Palo Alto, CA, USA). "Pointer Sentinel Mixture Models". [arXiv:1609.07843](https://arxiv.org/abs/1609.07843), version 1 of 26 September 2016, the only version on arXiv. Web search places the published poster at ICLR 2017 ([OpenReview](https://openreview.net/forum?id=By4qMgqee)). The paper links to the WikiText dataset at `metamind.io/research/the-wikitext-long-term-dependency-language-modeling-dataset/` and to Gal's baseline code at [github.com/yaringal/BayesianRNN](https://github.com/yaringal/BayesianRNN). It gives no code link for its own model and names no external funding.

**Mismatch.** arXiv dates version 1 to 26 September 2016 and loads the `icml2016` style file, with no venue note or later arXiv revision. The conference venue is ICLR 2017. The paper states no data licence in its text. The Hugging Face copy (`Salesforce/wikitext`) carries Wikipedia's CC BY-SA 3.0 licence.

**Status.** Used. The repo's `wikitext` corpus preset reads WikiText-103 (`openinterpretability/corpora/corpus_presets.py`, `openinterpretability/corpora/blends.py`), and `papers/copy-bonus-confirmation/` scores 1,000 fresh passages from WikiText-2 (`scripts/copy_bonus_stats.py`). Issue #16258 also plans a context-gated copy bonus inspired by the sentinel gate.

**Read.** On 2026-12-30 a `web-fetch` subagent read the arXiv abstract page and the full arXiv v1 LaTeX source (`pointerRNN.tex`, all 658 lines) verbatim. It read those files for this page's author, a model (Gemini). It read every section, Algorithm 1, Tables 1 to 3 and all nine supplementary figure captions in the source's own text. The ICLR 2017 venue came from a web search summary because OpenReview blocked direct fetch behind a browser check. We did not see the rendered figures, the ICLR 2017 camera-ready PDF or the compiled bibliography.

## Summary

**Claim.** Standard softmax recurrent language models struggle to copy rare words from recent context. A Pointer Sentinel Mixture Model mixes a softmax vocabulary distribution with a pointer over recent hidden states, weighted by a learned sentinel gate. The paper also introduces the WikiText-2 and WikiText-103 benchmarks from Wikipedia Good and Featured articles to test long-range language modelling beyond Penn Treebank.

**Method.**

- **Models (Sections 2.1–2.7).** A two-layer LSTM with hidden size $H = 650$ (20M parameters) predicts a vocabulary distribution from its top hidden state. The Pointer Sentinel-LSTM (21M parameters) projects that state into a query vector $q = \tanh(W h + b)$. It then scores inner products against the last $L = 100$ hidden states plus one learned sentinel vector $s$. Softmax over those $L + 1$ scores yields pointer weights and a scalar sentinel gate $g \in [0, 1]$. The model sums pointer mass across repeated occurrences of each word and outputs $g \cdot p_{\text{vocab}} + (1 - g) \cdot p_{\text{ptr}}$. Adding $W$, $b$ and $s$ adds $H^2 + 2H$ parameters regardless of depth.
- **Training (Sections 5.1–5.2).** Both models use zoneout on recurrent connections and variational dropout (0.5) on layer inputs and final outputs. Training uses batch size 32, gradient clipping at norm 1 and truncated backpropagation through time over all $L = 100$ steps at every token. After each update, the run recomputes the $L$-step hidden-state window so states never go stale.
- **Data (Section 4, Table 1).** Penn Treebank (PTB) holds 929,590 train, 73,761 valid and 82,431 test tokens over a 10,000-word vocabulary (4.8% out of vocabulary). WikiText-2 holds 600 train, 60 valid and 60 test Wikipedia articles (2,088,628 train, 217,646 valid, 245,569 test tokens, 33,278 vocabulary, 2.6% out of vocabulary). WikiText-103 holds 28,475 train articles (103,227,021 train tokens, 267,735 vocabulary, 0.4% out of vocabulary) and shares WikiText-2's valid and test articles. Both WikiText sets keep original casing and punctuation and split numbers with an augmented Moses tokeniser.
- **Metric and baselines (Sections 5.3–5.4).** Word-level perplexity on validation and test splits. PTB compares against n-gram, cache, RNN, LSTM, CharCNN and Variational RHN baselines. WikiText-2 compares against Gal (2015)'s medium Variational LSTM and the authors' Zoneout + Variational LSTM.

**Findings, as the source reports them.** All numbers come verbatim from Tables 2 and 3.

| Setting | Validation perplexity | Test perplexity |
| --- | --- | --- |
| PTB, Gal (2015) Variational LSTM (medium, 20M) | 81.9 ± 0.2 | 79.7 ± 0.1 |
| PTB, Gal (2015) Variational LSTM (large, 66M, MC) | — | 73.4 ± 0.0 |
| PTB, Zilly (2016) Variational RHN (32M) | 72.8 | 71.3 |
| PTB, Zoneout + Variational LSTM (medium, 20M, authors) | 84.4 | 80.6 |
| PTB, Pointer Sentinel-LSTM (medium, 21M, authors) | 72.4 | 70.9 |
| WikiText-2, Gal (2015) Variational LSTM (medium, 20M) | 101.7 | 96.3 |
| WikiText-2, Zoneout + Variational LSTM (medium, 20M, authors) | 108.7 | 100.9 |
| WikiText-2, Pointer Sentinel-LSTM (medium, 21M, authors) | 84.8 | 80.8 |

## Where the claims go beyond the evidence

- **No seeds, intervals or tests.** Every number for the authors' models is a single point estimate. The paper reports no seed count, no variance and no significance test, even though its PTB gain over Variational RHN is 0.4 perplexity points.
- **No results on WikiText-103.** The paper introduces WikiText-103 as a long-term dependency benchmark, but trains and evaluates no model on it.
- **Weaker base LSTM.** The authors' Zoneout + Variational LSTM scores worse than Gal (2015)'s Variational LSTM on both PTB (80.6 against 79.7) and WikiText-2 (100.9 against 96.3). The paper notes that a 12 GB K80 GPU could not fit Gal's large LSTM on WikiText-2, so the WikiText-2 comparison omits larger baselines.
- **No window-length or gating ablation.** The paper fixes $L = 100$ and reports no sweep over window size, no ungated pointer control and no random-gate null. It also reuses PTB hyperparameters on WikiText-2 without tuning.
- **Hand-picked gate examples.** Section 6.2 and the supplementary material inspect eight selected PTB validation examples, with pointer reaches up to 97 steps. They report no aggregate calibration or false-copy rate for $g$.
- **Unreleased model code and minor notation slip.** The paper gives no repository for the Pointer Sentinel-LSTM. Section 2.4 also writes the attention vector over $V + 1$ entries instead of the $L + 1$ window positions. The paper notes that recomputing the window after every step makes training far slower. It also notes that early batches spike in perplexity even with gradient clipping.

## Use in this repo

- **WikiText-103 feeds the repo's scan corpus blends.** `openinterpretability/corpora/corpus_presets.py` defines the `wikitext` preset from `Salesforce/wikitext` (`wikitext-103-raw-v1/train-*.parquet`), and `openinterpretability/corpora/blends.py` gives it weight 2 in every `mixed-v*` blend. Its comment cites 28,475 Good and Featured Wikipedia articles, which matches Table 1 verbatim. `openinterpretability/corpora/corpus_layouts.py` (`wikitext_articles`) joins paragraph rows back into full articles.
- **WikiText-2 is the fresh-passage test in `papers/copy-bonus-confirmation/`.** `scripts/copy_bonus_stats.py` loads the pinned `wikitext-2-raw-v1/test-00000-of-00001.parquet` split (SHA-256 checked) to slice 1,000 fresh 40–80 word passages. The paper's citation and description of WikiText-2 match the source.
- **The repo uses the raw splits, not the `<unk>`-filtered splits of Table 1.** Both `corpus_presets.py` and `copy_bonus_stats.py` read `-raw-v1`, which keeps rare words intact for BPE tokenisers rather than replacing them with `<unk>`. Table 1's vocabulary sizes (33,278 and 267,735) and out-of-vocabulary rates (2.6% and 0.4%) apply only to the word-level splits.
- **The sentinel gate bears directly on #16258.** In `papers/copy-bonus-confirmation/`, an unconditional copy bonus improves held-out LAMBADA (+94 on Pythia-70m, +98 on GPT-2, +58 on Qwen2.5-0.5B). On fresh WikiText-2, the same bonus finishes at 0, −2 and −14 net gain because 74% of WikiText-2 endings are non-copyable. Merity et al.'s sentinel gate $g$ avoids that loss in a trained LSTM. It turns off the pointer when the next token does not appear in the prefix. Open issue #16258 tests a context-gated copy bonus on frozen transformers. Unlike Merity et al., it must learn or read a gate without retraining the base model.
- **Nothing on single neurons or explanations.** The paper studies no individual hidden units, probes or nulls, so it changes nothing in the registry protocol.
