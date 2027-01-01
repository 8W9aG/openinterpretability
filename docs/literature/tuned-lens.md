# Eliciting Latent Predictions from Transformers with the Tuned Lens

**Citation.** The authors are Nora Belrose (EleutherAI, FAR AI), Igor Ostrovsky (EleutherAI), Lev McKinney (FAR AI, University of Toronto) and Zach Furman (EleutherAI, Boston University). They also include Logan Smith, Danny Halawi and Stella Biderman (EleutherAI), and Jacob Steinhardt (UC Berkeley). "Eliciting Latent Predictions from Transformers with the Tuned Lens". arXiv 2303.08112. arXiv dates version 1 to 14 March 2023 and version 6 (read here) to 11 November 2025. [Paper](https://arxiv.org/abs/2303.08112). [Code](https://github.com/AlignmentResearch/tuned-lens), which the paper says holds "all code needed to reproduce our results" and released lens checkpoints. Preprint, no venue given on arXiv. CoreWeave gave the compute. A member of the OPT team helped train the OPT lens on OPT's private validation set.

**Status.** Not applicable. No code, skill step or protocol rule depends on it. The `vocab-projection-lookahead` skill cites it only to explain why the repo reads a neuron with the Jacobian lens instead.

**Read.** On 2026-12-03, from the v6 HTML at `https://arxiv.org/html/2303.08112` and the abstract page. We downloaded the HTML and changed it to plain text with a script, so no model summarised it. We read in the source's own text: the abstract, Sections 1–6, the acknowledgements, Appendices A–D, and Appendix E's introduction, E.1, E.4 and E.5. We did not read E.2 and E.3, which give the score distributions and the BPEmb metric. We did not see Figures 1–20, so the per-layer values in them are not here. We did not read the PDF or the earlier versions.

## Summary

**Claim.** The logit lens decodes a hidden state with the model's own unembedding. It is brittle, biased and fails on some models. A trained affine "translator" for each layer fixes this. The tuned lens's predictions have lower perplexity and less bias, and the features it relies on also matter to the model.

**Method.**

- **The lens.** For layer ℓ, TunedLens(h) = LogitLens(A_ℓ h + b_ℓ). The translator starts at the identity. Training minimises the KL divergence from the model's final distribution, a distillation loss.
- **Models.** GPT-2, GPT-Neo, GPT-NeoX-20B, OPT, Pythia and BLOOM, up to 20B parameters, with LLaMA 13B and Vicuna 13B for transfer.
- **Training.** SGD with Nesterov momentum for 250 steps, with 2^18 tokens per step. Version 6 adds that the Muon optimizer trains much better lenses. Evaluation is on 16.4M tokens of each model's validation set.
- **Bias.** The KL divergence between the lens's marginal token distribution and the model's.
- **Causal fidelity.** Causal basis extraction (CBE) finds, one at a time, the orthogonal directions whose mean ablation most changes the lens. The paper then ablates the same directions in the model. Stimulus-response alignment compares the change in the lens with the change in the model, under resampling ablation of the top 10 directions.
- **Applications.** Taboo-word elicitation, Halawi et al.'s few-shot results and prompt-injection detection on Pythia 12B. Also prediction depth, against the training step at which the model learns an example.
- **Static analysis (Appendix E).** MLP and attention weight vectors read through each lens, scored by an automatic BPEmb metric, against shuffled matrices.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Logit-lens bias, GPT-Neo-2.7B | "around 4 to 5 bits for most layers" |
| Bias of Pythia 160M's final layer relative to Pythia 12B, for scale | 0.0068 bits |
| Transfer penalty against covariance similarity, Pythia 12B | Spearman ρ = −0.78 |
| Lens moved from LLaMA 13B to Vicuna 13B, RedPajama | At worst 0.3 bits per byte more KL |
| CBE influence on lens against on model, Pythia 410M, layer 18 | Spearman ρ = 0.89 |
| Prompt injection, Pythia 12B | Near-perfect AUROC on BoolQ, MNLI, QNLI, QQP and SST-2. The SRM baseline beats the lens on MC TACO and SciQ |
| Prediction depth against step learned, Pythia 12B | Tuned lens correlates better than the logit lens in 8 of 11 tasks |
| Static analysis of MLP output rows, Pythia 125M | Logit lens 0.0796 real against 0.0688 random. Tuned lens 0.1630 against 0.1532 |
| Toxicity edit, OPT-125m, 20 most toxic values set to 0 | Toxic share 0.50 to 0.39 with the tuned lens, 0.43 with the logit lens |
| Layer deletion, Pythia 6.9B | Only the first layer is crucial |

Version 6 says that "all of the tuned lenses trained and evaluated in the earlier versions of this paper were severely undertrained". The authors did not re-run the experiments with Muon.

## Where the claims go beyond the evidence

**The results come from undertrained lenses.** By the authors' own note, the published numbers use lenses far from what Muon trains. A better-trained lens is further from the logit lens. The paper does not show whether its comparisons, such as causal fidelity, still hold for those lenses.

**A distillation probe can read ahead.** The lens learns to predict the final output from layer ℓ. It is free to use features that the model reads only in later layers. Low perplexity then shows what the model will say, not what layer ℓ says. The causal tests check that the lens's directions matter. They do not check that the lens ignores directions the model has not yet used.

**Table 3 does not match its text.** The text says the gap between real and random scores is "consistently higher with the tuned lens". In 3 of the 8 columns, the logit lens has the larger gap. For MLP output rows, the gap is 0.0108 under the logit lens and 0.0098 under the tuned lens. Table 3 also names "Pythia 125M", which is not a Pythia size.

**Task counts disagree.** Section 5.4 says the paper evaluates "twelve multiple-choice tasks, listed in Table 2". Table 2 lists 11. The text says the correlation is "significant" on all tasks but gives no test. RTE's ρ is 0.156.

**Narrow edits that did not carry over.** The toxicity result holds on OPT-125m only. The authors report no significant drop on four other models.

**Credit.** The authors state the training cost, the cost of CBE and the undertrained lenses. They also report where the SRM baseline beats them.

## Use in this repo

**The repo reads neurons, not hidden states.** The paper's lens decodes a whole residual state at a layer. The repo needs the vocabulary reading of one pole's output direction, which `vocabulary_lens` in `openinterpretability/harness/readouts/jlens.py` takes. A tuned lens could do that too, as the paper's Appendix E does for MLP output rows. On its own numbers there, the tuned lens adds nothing for output rows over the logit lens.

**The Jacobian lens fits the question better.** The skill's question is what a pole *writes* that later layers use. The Jacobian lens carries the direction through the model's own average linearisation, with nothing trained. A tuned lens fits a map to the final output, so it can credit the pole with what later layers add. The skill records Gurnee et al.'s finding that the tuned lens "skips ahead". The Muon note makes that risk larger, not smaller, because the new lenses move further from the identity.

**No follow-up.** The repo has the logit lens and the Jacobian lens. A tuned lens needs training per model, and the paper's own static analysis gives no reason to expect a better reading of a neuron. The paper says its library releases checkpoints "for the most commonly used pretrained models". We did not check which. If they cover the registry's models, a comparison would be cheap when a future question needs it.

**One idea carries over: test the lens on the model.** CBE checks that directions which move the lens also move the model. `vocabulary_lens` reports the cosine of a pole's direction with its Jacobian transport, but not the model's response. The skill's behavioural check, `measure_lookahead`, already plays that part for a single pole.
