# Predicting memorization before fine-tuning language models

**Citation.** Jaydeep Borkar (Northeastern University), Niloofar Mireshghallah (Carnegie Mellon University) and David A. Smith (Northeastern University). "Predicting Memorization Before Fine-Tuning Language Models". [arXiv:2611.38437](https://arxiv.org/abs/2611.38437), version 1 of 28 November 2026. The arXiv comment says "Accepted to EACL 2027 Main Conference", but the PDF has no venue header. The code is at [github.com/jaydeepborkar/predicting-memorization](https://github.com/jaydeepborkar/predicting-memorization). The authors also release their fine-tuned models, classifiers, features and labels on Hugging Face. The paper states no funding and has no acknowledgements. It says that the authors used generative AI as a coding assistant and to polish the writing. The licence is arXiv's non-exclusive distribution licence.

**Status.** Not applicable. Each feature describes a whole sequence: perplexity, loss variance, a gradient norm over all parameters and a one-step loss drop. None reads a neuron, a layer or an activation. So no code, skill or protocol here would use it. The repo's nearest test of a gradient feature per unit, the diagonal Fisher in `papers/fisher-keep`, did not predict which poles keep.

**Read.** On 2026-12-01, a model (Claude) read the whole PDF from its extracted text. That covers every section, the Limitations, the Ethics, Reproducibility and AI-usage statements, the references, and Appendices A to E with Tables 1 to 25. It read Figures 1 to 11 only through their captions and the values that the text quotes. It didn't open the code repository, the model collection or the demo.

## Summary

**Claim.** Features of the base model, computed before any fine-tuning, predict which sequences a fine-tune will memorize. A classifier fit on the labels of one fine-tuning run predicts memorization in new runs, domains, model families and sizes.

**Method.**

- **Models.** Pythia-1.4B, Qwen-2.5 1.5B and Llama-3.2 1B. A Qwen-2.5 ladder adds 0.5B, 3B, 7B and 14B on three domains. Pythia appears at 1.4B only.
- **Fine-tuning.** One epoch on 1M sequences of 128 tokens from one of six domains: FineWeb, Enron, PG-19, The Stack, OpenWebMath and WildChat. The optimizer is AdamW at a learning rate of 5 × 10⁻⁵.
- **Label.** A sequence is memorized when greedy decoding from its first 50 tokens reproduces the next 50 exactly. Sequences that the base model already reproduces are removed. An appendix repeats the work with a BLEU of 0.75 or more as the label.
- **Features.** zlib entropy, perplexity and the variance of the per-token loss come from the text and one forward pass. The norm of the full-parameter gradient comes from one backward pass. The absolute and relative loss change after one plain gradient step ($\eta = 2 \times 10^{-5}$) needs one more forward pass. Duplicate counts are added in a setup without deduplication.
- **Classifier.** Scikit-learn's gradient boosting, on a 1:3 balance of memorized to other sequences, scored by five-fold ROC-AUC. Baselines are a guess, ranking by perplexity, and the text features alone.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Pythia-1.4B, all features, five-fold cross-validation, 3 seeds (Table 1) | AUC 0.900 on WildChat to 0.999 on PG-19, with a seed SD of 0.003 or less |
| The same, text features alone (Table 1) | AUC 0.60 to 0.78 |
| Qwen-2.5 1.5B and Llama-3.2 1B, one run each (Table 10) | AUC 0.892 to 0.994 and 0.850 to 0.996 |
| Train on one domain, test on another, Pythia (Figure 4) | Mean AUC 0.961 without WildChat, against 0.977 in the same domain. WildChat as the target gives 0.765 to 0.849. |
| Train on one family, test on another (Table 7) | Mean AUC 0.924, against 0.964 in the same family |
| Train on Qwen 0.5B, test on 14B (Figure 6) | AUC 0.965 on FineWeb, 0.909 on The Stack and 0.734 on WildChat |
| Remove the top 10% of flagged sequences before fine-tuning, Qwen 1.5B, The Stack, 3 seeds (Table 17) | Memorization falls from 3.71% to 1.86%. A random 10% gives 3.65%. |
| Memorization rate against size, Qwen 0.5B to 14B (Table 8) | $N^{0.43}$ on The Stack, $N^{0.39}$ on WildChat and $N^{0.83}$ on FineWeb, from 5 sizes |

**Learnability.** The paper sorts memorized sequences by their loss under the base model and by how far that loss falls after one step. Most memorized sequences start with a high loss that falls fast. The paper relates the starting loss to overlap with the pretraining data, and memorization itself to repeats within the fine-tuning data. This evidence is correlational.

## Where the claims go beyond the evidence

- **Most numbers come from one run.** Pythia's main results have 3 seeds. Qwen's and Llama's main results, and the 7B and 14B rungs, have one each. A power law from five sizes, two of them single runs, has wide intervals: $[0.15, 0.72]$ for The Stack's exponent.
- **The AUC is high partly because the task is easy at the top.** On FineWeb, 0.015% of sequences are memorized, and the text features alone reach well above a guess. A high AUC over a million mostly unmemorable sequences says less about the hard cases. WildChat's recall at a 10% budget is only 32% to 37.5%.
- **No earlier method is run as a baseline.** The paper discusses two earlier predictors but doesn't run them. Ranking by perplexity is the strongest baseline that it runs.
- **One task and one label.** The work covers language-model fine-tuning with an exact 50-token match. The authors say so: they don't cover instruction tuning or RLHF, and other kinds of memorization are left open.
- **The learnability account is not causal.** N-gram overlap goes with the categories, but no experiment changes the overlap and measures the result.

The authors state the task, label, scale and sample-size limits themselves, and they release the code, models, features and labels.

## Use in this repo

- **Its features can't be read per unit.** The issue asked whether any feature could be read per neuron. None can as defined: each is a scalar over a whole sequence and all parameters. A per-unit version of the gradient feature already exists here and failed. `papers/fisher-keep` read the diagonal Fisher of every MLP neuron of Qwen2.5-0.5B. After instruction tuning, it separated the 311 VERIFIED poles that keep from those that fail with an AUC of only 0.475. The within-layer null gives 0.523. So the issue's possible follow-up, a test of these features on which poles a fine-tune changes, would repeat a null result. This review opens none.
- **It predicts something different from the keep tests.** The paper predicts which *training sequences* a fine-tune writes in. The keep tests (`papers/sequential-tuning`, #6890, #6891) ask which *units* a fine-tune breaks. A sequence that a fine-tune memorizes need not change any VERIFIED pole, and a pole can break with no memorized sequence. The paper doesn't measure forgetting or any internal change.
- **Our models are only partly in it.** Qwen2.5-0.5B and 1.5B are on its ladder, but only for The Stack, FineWeb and WildChat. Pythia appears at 1.4B, not the registry's 70M. Its labels are about training sequences, not the registry's units, so none can be reused here.
- **The prediction pattern matches `papers/verdict-prediction`.** Both fit gradient boosting on one run's labels and predict new runs. The paper's AUCs above 0.9 are far higher than our 0.764 on held-out units. One reason is the label. Greedy exact match is deterministic. A second review agrees with our first on pass or fail only 82% of the time, which caps any predictor's AUC. The other is the split: the paper's main numbers are five-fold cross-validation over sequences, while ours hold out whole units. Its cross-family transfer (0.924) is the nearer match to our held-out model (0.690).
- **The learnability account doesn't test the key-value view.** The paper links memorization to n-gram repeats, which agrees in spirit with feed-forward layers as stores of patterns (`ffn-key-value-memories.md`). It never looks inside the model, so it gives no evidence for or against that view. As with `hallucination-memorisation.md`, it measures memorization by behaviour only.
- **The removal result is a data-side fix.** Dropping the top 10% of flagged sequences halves memorization, at a cost of at most 1.7 points on each benchmark. That is a change to the data, not to units. The campaign to fix models works on units and routes (#5220). So it adds nothing to that plan, and this page records it only as context.
