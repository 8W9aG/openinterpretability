# Atlas of Circuits & Manifolds

**Citation.** Libor "Burny" Burian. *Atlas of Circuits & Manifolds*. A website and a code repository, read at commit `1964b43` of 1 December 2026. [Site](https://burnycoder.github.io/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/) and [repository](https://github.com/BurnyCoder/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas). The repository was created on 27 November 2026, and it changes often, so each number here is from that commit. The README gives no affiliation and no funding. The code is MIT. The text is the author's paraphrase of the sources, with short quotes. It is not a paper and has no venue or peer review. The models that it trained are in a [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/circuits-and-manifolds-atlas-6b09d298455cc520d1ceaaf6).

**Status.** Planned. #8531 would add the atlas's arc control to our circle test, and `docs/analyses/band-ablation.md` (#7327) compares its band ablation with the atlas's. A new issue, #8891, would repeat its neuron-sparsification test on our registry models. Our verdict gates already avoid most of the faults that its audits found.

**Read.** On 2026-12-03 a model (Claude Opus 5.5) read the repository for this page's author, from a `git clone` at commit `1964b43`. The site renders in JavaScript, so we did not read it. We read these files in full: `README.md`, `reports/reviews/methods-review.md` and `reports/experiments/neuron-basis/experiment.md`. We read the first 140 of 372 lines of `reports/reviews/independent-audit-2-2026-11-29.md`. We did not read the first independent audit, the fact check, `reports/planned-runs.md`, `reports/experiments/learnings.md`, the entry pages, the code or the stored results. So we have not checked the code against any number below.

## Summary

**Claim.** The atlas is a cited guide to mechanisms that interpretability work found inside networks. These are circuits, manifolds, neurons, SAE features, steering vectors, attribution graphs and lenses. It has 33 entries. Where the model is open and fits an 8 GB GPU, it recomputes the finding with its own code. Each recomputed claim gets pass, partial or fail against a criterion that was to be written down before the run. In the author's words, "Several of those re-tests turned earlier passes into negative or inconclusive results."

**Method.**

- **Models.** GPT-2 small and XL, Pythia from 160M to 2.8B, Qwen3-1.7B, Qwen2.5-1.5B-Instruct, Othello-GPT, InceptionV1, the FLUX VAE, and small models trained in the repository. Closed-model findings, such as Claude's, are redrawn from published numbers. These are not recomputed.
- **Controls.** Random heads or directions, shuffled labels and random-init models, matched to each test.
- **Criteria.** Each claim has a pass and a partial bar in `reports/planned-runs.md`. Changes are dated amendments.
- **Statistics.** About a third of the rows give a 95% interval: Wilson for rates, bootstrap for means and R². The others give point values only.
- **Reviews.** An adversarial methods review on 2026-11-28 found analyses that had changed after their results were seen. Those rows are marked *post-hoc* and left out of the tally. The review led to *confirmatory* re-tests, stated before they ran. Two independent audits, on 2026-11-28 and 2026-11-29, re-checked every entry. The second audit did not use the earlier reviews as evidence.

**Findings, as the source reports them.** The tally is 76 pre-stated verdict rows: 50 pass, 12 partial and 14 fail. Another 31 post-hoc rows are not counted. The 76 rows cover 67 distinct claims.

| Entry | Setting | Result | Verdict |
| --- | --- | --- | --- |
| Neuron basis (Goodfire) | Qwen3-1.7B, WikiText-103, 48 chunks of 512 tokens. Keep the top 480 of 6,144 neurons per token in each layer by absolute activation (92.2% zeroed) | Loss 3.030 → 4.112 (+35.7%, 95% CI +34.1 to +37.2), KL 1.609. Random 480 kept: loss 14.532. Goodfire's MoE: +2.9%, KL 0.140 | partial |
| Neuron basis, audit row | Same, at Goodfire's matched sparsity: keep 1,110 (81.9% zeroed) | Loss +6.7%, KL 0.492. Random 1,110: +328.7% | pass (post-hoc) |
| Neuron basis, band | Same model. Mean-ablate the P25–P75 band of activations | Loss 3.030 → 3.045, KL 0.053 | reported |
| Neuron basis, top only | Same model. Zero only the top 480 per token | Loss 14.329 | pass |
| Neuron basis, gate-open share | Top 1% of gradient × activation cells (880,803 per sequence) | 56% gate-open, against a bar of 80%. At Goodfire's set sizes (top 100, 800, 8,000): 99%, 97%, 90% | fail |
| Number helix | Pythia-2.8B embeddings over 0–99 | Strongest periods 100, 50, 33.3, 2 | fail |
| Number helix, audit row | Layer-0 output over 0–360, high-frequency band, every Pythia size | Peaks at periods 5, 10 and 2 | post-hoc |
| Base-10 circles | Pythia-2.8B layer 21, Fourier probes of a + b | Top 8 periods 143–150, none from the base-10 set. R²(T = 10) 0.20 | fail, confirmatory partial |
| Character count | Qwen3-1.7B, linear probe | Held-out R² 0.747 at layer 6, shuffled −0.005. GPT-2 small 0.759 | pass, confirmatory partial |
| Jacobian lens | Qwen3-1.7B, rank of the unspoken intermediate | Median rank 7 (lens) against 9 (logit lens), n = 3 | pass (post-hoc), confirmatory partial |
| Induction heads | Two-layer attention-only model | Layer-1 induction score 0.65, random init 0.031 | pass |
| Copy suppression | GPT-2 small L10H7, OV circuit | 66.6% of tokens in the top 10 most negative. Other L10–11 heads: median 0.0% | pass |
| Refusal direction | Qwen2.5-1.5B-Instruct, 64 harmful prompts | Refusal 86% → 0%. Random direction 84% | pass |

The audits name the ways in which a verdict misled. The methods review and the second audit report each of these:

- **A criterion that can't be met.** In the belief-fractal entry the untrained control reached R² 0.932. A pass then needed R² ≥ 1.23, above the maximum of 1.
- **A vacuous ratio.** The copy-suppression criterion asks for "> 5× the median other head". That median is 0%, so the half asks only for more than 0.5%.
- **A score that an arc passes.** The calendar cyclic-order score is 1.0 for any monotone order of angles. A simulated ordered code that is not cyclic scored 1.0, with the same p-values.
- **Controls that can't fail.** Examples are a random direction ablated out of a 1,536-wide stream, and a random-plane shift with about 0.1% of the real shift's squared norm.
- **Controls that weren't random.** Two "random-init" models were all zeros, because TransformerLens loads a pretrained config with `init_weights=False`.
- **Selection on test data.** A verdict layer was the best layer on the test set's R², and margins were within noise.
- **Analysis changed after the results.** In attribution graphs, three full runs moved the result from 0/3 to 3/3 while the code changed. The criteria were committed 11 minutes after the passing run.
- **Unclustered intervals.** The IOI and greater-than intervals ignored the clustering by template.

## Where the claims go beyond the evidence

- **Many small samples.** The methods review counts verdicts on n = 3 to 12, such as three J-lens prompts and 12 steered completions for each cell. The atlas has since added intervals and raised some n. The README still says that many rows give point values only.
- **Small models stand in for large ones.** Most papers in the atlas used larger models, such as GPT-J, Llama-3.1-8B and a 35B MoE. A fail on Pythia or Qwen3-1.7B can come from the scale. The atlas lists runs at paper scale as work to do.
- **One person and their agents audit their own work.** The second audit gives the author as its author. Its "independent auditors" are not named, and we read no part of the audit that says who they are. The audits are thorough, but they are not outside review.
- **Pre-stated, but loosely.** The methods review found amendments committed minutes after the runs that they enabled had started. The README's own word is "Pre-registered-style".

The author states most of these limits on the site, keeps every fail and marks every post-hoc row. That candour is the atlas's main strength.

## Use in this repo

- **Our gates already guard against most of these faults.**
  - *Clustering.* Near-duplicate probes form one cluster, and each cluster is one observation (`docs/PROTOCOL.md` §4). That is the fix that the audit asks for in the IOI intervals.
  - *Matched random sets.* The answer and circuit nulls draw random sets with the route's own layers and kinds. They are not one random direction.
  - *No tuning after the measure.* The proposer's counterfactuals are not evidence. The reviewer writes its probes without seeing a measure, and the answer review draws its seed after the claim is written.
  - *A real untrained model.* `scripts/default_on_poles.py` builds it with Hugging Face's `from_config`, which initialises the weights. In `docs/analyses/untrained-null.md` 2 of 20 random-init GPT-2 units verified, against 9 of 20 trained units. The random units fail on specificity. So the random weights are not all zeros.
- **Our circle test has the calendar's fault.** The multi-dimensional feature check (`openinterpretability/harness/scoring/manifold.py`) scores weekdays and months by mean resultant length, against 999 shuffled orders. An ordered arc beats the shuffles too. So a small p-value shows order, not a closed circle. The score is reported, not gated, and #8531 already questions its base rate. We added the atlas's arc control to #8531.
- **The answer gate `beats_null` can be vacuous, as the copy-suppression ratio is.** It asks that the route's cut be at least 3 times the mean cut of 8 random sets (`openinterpretability/core/records/answer_records.py`). When that mean is 0 or below, the gate asks only for a cut above 0. In the 9 answer records in `wiki/answers/` on 2026-12-03, the route cut was 1.7 to 8.4 and the random mean 0.00 to 0.75. One record had a random mean of 0.000. The `necessity` gate still holds the route to half of the full cut, so no verdict passed on this gate alone. *Question for the maintainer:* should `beats_null` compare with a percentile of the random sets, as `patching_null` does since rule 1.1? That changes the decision rule and needs a version bump (§6).
- **The neuron-basis numbers bear on question 1 (`docs/research-questions.md`).** At 92% zeroed, a dense Qwen3-1.7B loses far more than Goodfire's MoE (KL 1.609 against 0.140). At matched sparsity the cost falls to +6.7%. No registry model is in the atlas, so we cannot compare these numbers with ours. #8891 would run the same per-token top-k test on our registry models.
- **The band ablation bears on #7327.** On Qwen3-1.7B, mean-ablating the middle half of the activations costs KL 0.053 and loss +0.5%. Tigges et al. (2026) report +0.010 loss for the same band on their MoE (`neurons-as-an-interpretable-basis.md`). Gao (2026) expects weak activations to matter more (`not-already-clean.md`). We put the atlas's number on #7327.
- **Cite the replications where they help.** The atlas's open replications of induction heads, copy suppression, the refusal direction, grokking and the character count stand beside our pages on the same papers. A page that relies on one of those findings can cite the atlas's verdict and its setting.
