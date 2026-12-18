# GateWatch: Low-Overhead LLM Monitoring with Boolean Circuits

**Citation.** Firas Spanioli and Yaniv David (Technion – Israel Institute of Technology). "GateWatch: Low-Overhead LLM Monitoring with Boolean Circuits". arXiv 2611.24619v1, 18 November 2026. [Paper](https://arxiv.org/abs/2611.24619). Preprint, no venue given. The paper gives no code link. Its data is the SAE-Probes datasets of Kantamneni et al. (2025), and its feature descriptions come from Neuronpedia. We found no funding statement. The authors' AI disclosure says that Claude edited drafts and wrote the figure scripts. Claude and ChatGPT searched the literature, and ChatGPT helped to write experiment and serving code. The authors say that they reviewed and tested all code.

**Status.** Not applicable. `openinterpretability/patches/gates.py` already composes threshold gates with `and`, `or` and `not` (#5229). The paper's own control shows that the Boolean form adds nothing over a linear probe on the same features. Our gate problem is the position in the network, and the paper doesn't address that (#5233).

**Read.** On 2026-12-18. A model read the paper for us. The arXiv HTML gave 404, so it read all 23 pages of the v1 PDF as page images and transcribed the quotes. So the numbers below are its transcription, not extracted text. It read the main text, the AI disclosure and Appendices A to H. It saw Tables 14 and 15 (per-task results) but did not transcribe them. It read the figures only as images, so their small values are approximate. We did not see code, because the paper links none.

## Summary

**Claim.** A small Boolean circuit reads about four binarised SAE features. It classifies text almost as well as a probe on all 16,384 features of an SAE layer. It uses 99.98% less memory. A thousand such monitors run inside vLLM and keep 97–98% of the server's throughput.

**Method.**

- **Model and units.** Gemma-2-9B, with Gemma Scope residual-stream SAEs of width 16K on all 42 layers. The paper does not name the L0 variant.
- **Bits.** A feature fires when its activation is above the SAE's own threshold. Each feature gives three bits: it fires at the last token, at any token, or at least twice.
- **Feature selection.** Bits are ranked one at a time by firing asymmetry, |P(b=1|y=1) − P(b=1|y=0)|, on the fit split. The validation split sets how many to keep.
- **Three circuit builders.** *Compile* rounds an L1 logistic regression to integers, synthesises it with Yosys and ABC, and prunes gates. *Search* runs PySR symbolic regression over and, or, xor and not. *Train* fits a DiffLogic network. The budget is 5 or 10 two-input gates, and the best builder on validation is kept.
- **Data.** 24 of the 113 binary SAE-Probes tasks. Each has 1,024 training examples, split into 924 fit and 100 validation. Test sets have up to 3,975 examples, and three have 99.
- **Baselines.** The five SAE-Probes classifiers on layer-20 activations: logistic regression, PCA plus LR, k-NN, XGBoost and an MLP. Also an L1 logistic probe on all 16K layer-20 SAE features. All baselines read the last token of layer 20 only.
- **Serving.** A vLLM plugin computes only the needed encoder rows, and reads each circuit as a 64-bit truth table. One A100 80 GB.

**Findings, as the source reports them.**

| Setting | Method | Mean test accuracy over 24 tasks |
| --- | --- | --- |
| Layer 20, last token | Best activation classifier per task | 83.84% |
| Layer 20, last token | Logistic regression on activations | 83.76% |
| Layer 20, last token | L1 probe on all 16K SAE features | 81.66% |
| All layers, all tokens | Search, at most 5 gates (3.8 features, 3.5 gates) | 80.49% |
| All layers, all tokens | Search, at most 10 gates | 80.77% |
| All layers, all tokens | Compile, at most 5 gates | 78.48% |
| All layers, all tokens | Train (DiffLogic) | 78.42% |
| Layer 20, last token | Search, at most 5 gates | 74.02% |
| All layers, last token | Search, at most 5 gates | 78.54% |
| The Search features, other classifiers (LR, XGBoost, MLP, tree) | Same features as the circuit | 80.39–80.61% |

- **Against the SAE probe.** The 5-gate circuit is 1.17 points below, with a 95% interval of −3.6 to +1.3 points (Wilcoxon p = 0.22). It wins on 10 of 24 tasks.
- **By task type.** It is 2.57 points ahead on 13 content tasks and 5.58 points behind on 11 relational tasks. Its largest losses are TruthQA (−14.1), deontology (−8.5) and temporal sense (−8.3).
- **Memory.** 26.3 KiB against 115,261 KiB for the SAE probe. The authors note that an SAE probe that keeps only the 265 selected encoder rows needs about 1.8 MiB.
- **Serving, 1,000 monitors.** 97.1% of offline throughput, 98.3% at saturation, 99.8% of KV-cache capacity and +5.5% time per output token. An MLP monitor on mean-pooled activations gives 66.1% and +23.7%.
- **Selection.** Choosing on the test set in place of validation would raise the circuit from 80.49% to 81.70%, and the SAE probe from 81.66% to 82.60%.

## Where the claims go beyond the evidence

**The comparison isn't matched.** The circuits read all 42 layers and every token. Every baseline reads the last token of layer 20. Under matched access, the circuit scores 74.02%, 7.64 points below the SAE probe. The authors state this, and they say that they have not compared classifiers that choose features from all layers under the same budget.

**The circuit isn't what gives the accuracy.** LR, XGBoost, an MLP and a tree on the circuit's own features score 80.39–80.61%, the same as the circuit. So the gain comes from feature access, and the Boolean form only makes it small and readable.

**No null.** No random features, no shuffled labels and no untrained model. With bits ranked over 42 layers × 16K features × 3 kinds, a random baseline would show how much accuracy selection alone finds. This is most important on the tasks with 99 test examples.

**Small splits and one run.** Validation has 100 examples, and three test sets have 99. There are no seeds, no per-task intervals and no correction across 24 tasks and the grid of builders and budgets. Appendix C says that an earlier version selected on the test set. The analyses of Appendix D (ensembles, an "oracle" and label collisions) still choose K on test.

**"Interpretable" is not tested.** The readable form rests on Neuronpedia's machine descriptions. Some selected features read as unrelated to their task, such as "legal terms" for CoLA. The paper runs no simulation, no causal test and no user study. The authors state this limit.

**One model, static tasks.** One model, one SAE family and one serving stack. The tasks are benchmark classification, not the live monitoring of agents that the title suggests. The authors state this too.

## Use in this repo

**Our gate format already has the Boolean part.** A gate in `openinterpretability/patches/gates.py` is a `threshold` on one unit or a direction, a `linear_probe`, or a composite of `and`, `or`, `not`, `min` and `product` (#5229). A GateWatch circuit is a set of hard threshold gates under a composite. So the format can hold one now, at the cost of more ops than a truth table.

**The paper's own control says that the logic is not the lever.** On fixed features, a Boolean circuit and a logistic regression score the same (Table 11). Our copy gate is already a logistic regression on the residual stream. So a circuit over a few units would make that gate easier to read, not more accurate.

**Our gate's limit is where it sits, and the paper reads everywhere.** In [`docs/analyses/copy-gate.md`](../analyses/copy-gate.md), a corpus-safe probe after layer 5 catches 58% of held-out wrong copies. It opens on 5 of 97 right copies and on 0 of 18,000 corpus tokens. At layers 2 and 3, where a module would sit, it catches 12% and 21%. The paper's gain comes from reading all layers and all tokens. A gate that switches a module at layer 2 can't read layer 5. The paper's matched-access row, 7.64 points below the SAE probe, is the setting that our mid-network gate faces.

**We already test what a gate means, and the paper doesn't.** #5462 scored our late gate as a dictionary latent, with detection, fuzzing and adversarial prompts. It stayed shut on 19 of 20 hard negatives, but opened on only 1 of 7 new wrong copies. So the review rejected its stated meaning (Table 6 of [`papers/explanation-guided-fixes/`](../../papers/explanation-guided-fixes/README.md)). GateWatch takes the meaning of each feature from Neuronpedia, and some read as unrelated to the task. Our protocol would treat such a circuit's readable rule as a claim to review, not as an explanation.

**The serving cost is not our constraint.** The repo runs small open models offline, one patch at a time. A thousand concurrent monitors in vLLM is not a setting that we have.

**No follow-up issue.** A Boolean gate over VERIFIED poles could be made from the existing ops. But the paper gives no reason to expect it to beat the logistic gate, and the copy gate's limit is its layer. If #5220 later needs a readable gate, the format already allows it.
