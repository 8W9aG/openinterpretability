# LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures

**Citation.** Hai Huang (Atlassian), Yann LeCun (NYU) and Randall Balestriero (Brown University). "LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures". [arXiv:2509.14252](https://arxiv.org/abs/2509.14252) [cs.CL], version 2 of 7 October 2025 (version 1 of 11 September 2025). Preprint, no venue stated. License: CC BY-NC-SA 4.0. Code: [rbalestr-lab/llm-jepa](https://github.com/rbalestr-lab/llm-jepa). No funding or AI-tool disclosures appear in the text.

**Status.** Planned. Open issues #16472 and #16475 evaluate auxiliary latent-space objectives beside cross-entropy. LLM-JEPA is a conditional candidate for #16475 if paired views can be constructed for pretraining text. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 2. It read Sections 1 through 6, References, Appendix A (A.1–A.7), Equations 1 through 3, Tables 1 through 15 and all figure captions verbatim. It did not inspect the PDF, embedded figure plots or the GitHub repository.

## Summary

**Claim.** Adding a Joint Embedding Predictive Architecture (JEPA) cosine-similarity loss between paired views alongside cross-entropy improves fine-tuning accuracy. It also resists overfitting and induces a near-linear latent mapping across model families.

**Method.**

- **Objective.** The combined loss adds standard autoregressive cross-entropy $\mathcal{L}_{\text{LLM}}$ and $\lambda \cdot d(\text{Pred}(\text{Enc}(\text{Text})), \text{Enc}(\text{Code}))$, using cosine similarity as $d$.
- **Encoder and predictor.** `Enc` takes the last-layer hidden state of the final token. Appending $k \in \{0, \dots, 4\}$ `[PRED]` tokens gives a tied-weight nonlinear predictor (`k = 0` is identity). A 2-block causal attention mask encodes both views in one extra forward pass (2× training compute, 0× inference cost). Batch-level loss dropout ($LD = \alpha$) lowers training cost to $2 - \alpha$ times standard fine-tuning.
- **Models and tasks.** Fine-tuning across Llama-3.2 (1B, 3B), Llama-3.1-8B, Gemma-2-2B, OpenELM-1.1B, OLMo-2 (1B, 7B), Qwen3-1.7B and R1-Distill-Qwen-1.5B on paired-view tasks: NL-RX-SYNTH, NL-RX-TURK, GSM8K, Spider, NQ-Open and HellaSwag. Pretraining tests: random-init Llama-3.2-1B on NL-RX-SYNTH, plus 4-epoch paraphrase continual pretraining (`cestwc/paraphrase`) evaluated on Rotten Tomatoes and Yelp.
- **Protocol.** Five fixed seeds (`{82, 23, 37, 84, 4}`), reporting mean, standard deviation and paired one-tailed $t$-test p-values against $\mathcal{L}_{\text{LLM}}$.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| NL-RX-SYNTH fine-tuning: 71.46 ± 1.34% vs. 57.29 ± 5.32% ($p = 1.0 \times 10^{-3}$) | Llama-3.2-1B-Instruct, 5 seeds, $\lambda=1, k=1$ (Table 12) |
| Fine-tuning across tasks: GSM8K 36.36% vs. 32.36%, Spider 50.55% vs. 47.52%, NL-RX-TURK 30.94% vs. 22.49% | Llama-3.2-1B-Instruct, 5 seeds, all $p \le 4.0 \times 10^{-3}$ (Table 13) |
| Random-init pretraining on NL-RX-SYNTH: 60.59 ± 1.01% vs. 54.38 ± 1.70% ($p = 2.94 \times 10^{-4}$) | Llama-3.2-1B, relaxed `startswith` metric, 5 seeds (Table 2) |
| Paraphrase pretraining + NTP-only FT: Rotten Tomatoes 57.76% vs. 56.57%, Yelp 27.15% vs. 26.46% | 5 pretrain × 5 FT runs, $p \le 10^{-3}$ (Table 9) |
| Least-squares error $\|\text{Enc}(\text{Text})X - \text{Enc}(\text{Code})\|_2$: 4.04 ($k=0$) vs. 3,035.01 ($\mathcal{L}_{\text{LLM}}$) | Representation geometry check (Table 14) |
| Loss dropout at matched PFLOPs (Row 6): 73.08% ($LD=0.75, \lambda=4$) vs. 63.96% ($LD=0, \lambda=1$) | Matched compute steps 4.83 PFLOPs apart (Table 6) |

## Where the claims go beyond the evidence

- **Requires paired views and does not apply directly to plain text.** Every experiment needs paired `(Text, Code)`, `(Question, Answer)` or paraphrase data. Standard single-stream pretraining text lacks those views.
- **Main tables compare fixed epochs, not matched FLOPs.** LLM-JEPA doubles forward-pass compute when $LD = 0$. Only Table 6 and Figure 5 compare matched PFLOPs, and Table 6 omits a standard $\mathcal{L}_{\text{LLM}}$ column at the same PFLOP rows.
- **Asymmetric hyperparameter search.** The baseline tunes only learning rate (4 values). LLM-JEPA then searches a 20-point grid of $(k, \lambda)$ on top of that learning rate, with no multiple-testing correction across the grid or tables.
- **Pretraining evidence is narrow and uses relaxed metrics.** Random-init pretraining runs only on synthetic regex data, where models fail to terminate and require a relaxed `startswith` metric. Paraphrase pretraining gains only 0.69 to 1.19 points on sentiment classification.
- **Zero single-neuron analysis.** The paper never mentions individual neurons or mechanistic interpretability. Its geometric analysis examines only sequence-level last-token embeddings.

The authors state the paired-view requirement, the 2× training compute cost and the expensive $(k, \lambda)$ grid search as limitations in Sections 1 and 6.

## Use in this repo

- **Not a drop-in pretraining loss for #16475.** Because our testbed (#16474) pretrains on plain single-stream text, LLM-JEPA cannot run unchanged without inventing a view split (such as prefix-to-continuation latent prediction). That turns it into a latent-space cousin of multi-token prediction (#16481).
- **Sets strict compute and tuning rules if tested.** Any prefix-continuation JEPA arm in #16475 must use loss dropout ($LD = 0.5$ or $0.75$). It must compare against cross-entropy at equal total FLOPs and equal hyperparameter search budgets.
- **Stronger fit for fine-tuning stability than pretraining.** Its resistance to epoch-overfitting and near-linear view alignment make it more relevant to continual fine-tuning and forgetting studies (`papers/sequential-tuning/`) than to raw pretraining speed.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
