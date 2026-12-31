# ERA: Embed, Route, Adapt for Cold-Start Cross-Model Latent Retrieval

**Citation.** Venkata Chivukula, Zifeng Wang and Jinsung Yoon, all of Google. "ERA: Embed, Route, Adapt for Cold-Start Cross-Model Latent Retrieval". [arXiv:2611.26919](https://arxiv.org/abs/2611.26919) [cs.IR], version 1, 20 November 2026. 20 pages, 2 figures and 11 tables. Preprint, no venue given. Licence CC BY 4.0. The paper gives no code or data link, no funding and no acknowledgments. It discloses AI help for drafting text and formatting tables.

**Status.** Not applicable. The repo maps units across models by activation correlation and a linear fit. This paper aligns two embedding models' query spaces for retrieval, with no units and no explanation test. Its anchor choice is one idea that could bear on scan corpus selection, but no open issue uses it.

**Read.** On 2026-12-31 a `web-fetch` subagent read the abstract page, the full HTML and the 20-page PDF for this page's author, a model (deepseek-flash). It read the abstract, Sections 1 to 5, the limitations, Appendix A, the references and all 11 tables in the source's own words. It saw both figures: the architecture diagram and the two anchor-scaling plots. The points of Figure 2 are visual readings, because the paper does not tabulate them. No code or data exists to read.

## Summary

**Claim.** A small nonlinear adapter can map queries from a source embedding model into a target index space. The index then needs no re-embedding and the adapter needs no query labels. A router sends the queries that the adapter fails to the target model.

**Method.**

- **Setup.** The target is gemini-embedding-001 (3,072 dimensions). The sources are Qwen-Embedding-3-0.6B (1,024) and text-embedding-004 (768). A reverse control projects gemini into a 1,024-dimension Qwen index.
- **Anchors.** Cosine farthest-point sampling (FPS) picks spread-out documents from the stored target vectors. A budget of N anchors costs N embeddings by the source model. The main Cold runs use 4,000 anchors drawn uniformly at random. Section 4.3 tests FPS apart.
- **Adapter.** A 2-layer SwiGLU MLP of width 4,096. The baselines are LEAF, a point-wise L2 fit, and Embedding-Converter, a ReLU MLP of the same width. Both train on the same anchors.
- **Loss.** The method defines `L_MAL = L_cos + L_GOR` with learned weights. `L_cos` aligns each mapped query with its target direction. `L_GOR` squares the cosine between mapped queries of different documents. The system results use a four-term variant. It adds listwise KL distillation over the target's top 100 documents and a signed bilinear term. For some columns it also adds an anchor-only refinement stage. The paper gives no formula or weight for those additions.
- **Curriculum.** Cold trains on anchors only. Independent continues on unlabeled in-domain queries. Foundation pools queries from SciFact, NFCorpus and FiQA. ArguAna and SciDocs have no training queries and stay zero-shot.
- **Router.** An MLP predicts top-K retrieval agreement `J(q)` between the target model and the source model. A quantile threshold on held-out queries sets the escalation budget. A low score sends the query to the target model. The top-K value K is not stated.
- **Data and metrics.** Five BEIR datasets: SciFact, FiQA, NFCorpus, ArguAna and SciDocs. Metrics are nDCG@10 against ground truth and T-nDCG@10 against the target encoder's top 10. A ± value is one standard deviation over three random seeds.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Table 1: text-embedding-004 → gemini, no routing, ERA (`L_cos + L_GOR`) | ArguAna nDCG@10 0.459 ± 0.017, against 0.340 ± 0.007 for LEAF (+35.0%). FiQA 0.475 ± 0.006, against 0.424 ± 0.002. NFCorpus 0.243 ± 0.002, against 0.230 ± 0.008. SciDocs 0.164 ± 0.004, against 0.159 ± 0.007. SciFact 0.865 ± 0.001, against 0.864 ± 0.005 |
| Table 1: same setting, T-nDCG@10, ERA against LEAF | ArguAna 0.742 ± 0.009 against 0.664 ± 0.011. FiQA 0.604 ± 0.004 against 0.583 ± 0.003. SciDocs 0.534 ± 0.004 against 0.504 ± 0.004. NFCorpus 0.662 ± 0.005 against 0.651 ± 0.007. SciFact 0.771 ± 0.002 against 0.764 ± 0.005 |
| Table 3: FPS against random anchors, Qwen-0.6B → gemini, Cold, ERA, T-nDCG@10, N = 400, one seed | ArguAna 0.568 against 0.361. SciFact 0.434 against 0.401. NFCorpus 0.401 against 0.379. SciDocs 0.250 against 0.298. FiQA 0.173 against 0.183 |
| Table 4: router at a 20% nominal budget, text-embedding-004 → gemini, Foundation | SciFact huge-gap queries: 37.5% (3 of 8) routed, against 0.0% (0 of 8) for the random arm. SciDocs huge-gap: 32.0% (8 of 25) against 8.0% (2 of 25). FiQA huge-gap: 9.6% (5 of 52) against 13.5% (7 of 52) |
| Table 4 text: random escalation, exact hypergeometric probabilities | The random arm routes no SciFact huge-gap query with probability 15.9%. On SciDocs, ERA's 32.0% huge-gap capture exceeds 89% of random draws |
| Table 5: latency components, Qwen-0.6B → gemini | Local encoder about 20.0 ms. Adapter 0.62 ± 0.04 ms. Router 0.58 ± 0.03 ms. Target API round trip 160.45 ± 14.98 ms |
| Table 5: estimated end-to-end latency at a 20% nominal budget | 37.7 to 85.5 ms. Observed routed fractions 10.3% (FiQA) to 40.1% (ArguAna) |
| Table 6 and Table 8: native gemini nDCG@10 | SciFact 0.916. FiQA 0.620 in Table 6 and 0.621 in Table 8. NFCorpus 0.276 and 0.277. ArguAna 0.633. SciDocs 0.253 |
| Table 2: Qwen-0.6B → gemini, no routing, Cold → Independent → Foundation nDCG@10 | SciFact 0.676 → 0.837 → 0.840. FiQA 0.289 → 0.354 → 0.458. NFCorpus 0.211 → 0.224 → 0.228. ArguAna 0.312 → 0.306 → 0.559. SciDocs 0.173 → 0.175 → 0.180 |

## Where the claims go beyond the evidence

- **No code or data.** Nobody can rerun the study as published. The paper gives no code, checkpoint or anchor list.
- **The headline anchor method is not in the headline runs.** Section 4.1 says the Cold phase uses 4,000 uniform random anchors. Section 4.3 tests FPS apart, on one seed, up to N = 1,000 and only on T-nDCG@10. No FPS nDCG@10 result appears. Figure 2 uses nDCG@10, but the paper does not state its sampling or objective and does not tabulate it.
- **The named ERA loss is not the loss in the system tables.** The method defines `L_cos + L_GOR`. Tables 2, 4 and 5 and the appendix use a four-term variant with KL and bilinear terms, and sometimes an anchor-only refinement. The paper gives no formula for those terms. Table 1 has no full ERA+ row and leaves out the other leave-one-out comparisons.
- **FPS is worse than random on SciDocs.** Table 3 shows random anchors above FPS at all three budgets and for all three methods. For ERA at N = 400, T-nDCG@10 is 0.298 for random against 0.250 for FPS. The text calls this a slight edge to uniform sampling. The gap is 0.048.
- **No random or untrained map baseline.** The baselines are LEAF, Embedding-Converter, uniform anchors and a random escalation arm. LEAF and Embedding-Converter both train. The paper never compares the adapter with an untrained map or a random projection.
- **The router evidence is thin.** The SciFact huge-gap bucket has 8 queries and the NFCorpus huge-gap bucket has 3. The random escalation arm is one draw, not an expectation. On FiQA the router routes fewer huge-gap queries than random. The authors say the router acts closer to uniform load balancing on FiQA.
- **The latency is an estimate.** Table 5 adds local encoding, adapter and router time, and the observed routed fraction times the API round trip. It leaves out index search and target-query encoding. The observed routed fraction is 10.3% to 40.1%, not the 20% nominal budget.
- **No intervals or tests.** The paper reports 1 SD over three seeds. Table 3 has one seed. It gives no confidence intervals, significance tests or multiple-comparison correction.
- **The scope is English retrieval.** The authors state the dimensionality ceiling, the outlier sensitivity of pure FPS, router drift under distribution shift and the English-only scope themselves.

## Use in this repo

- **The repo's cross-model map works at unit level, while ERA maps whole query spaces.** `openinterpretability/crossmodel/sisters.py` matches each VERIFIED pole with the single pole of another model that has the best activation correlation. It keeps mutual best matches and compares them with a random rotation of the layer. `docs/analyses/sister-neurons.md` reports 53 sisters of 259 VERIFIED Qwen2.5-0.5B poles in Qwen2.5-1.5B (20%), 10 in GPT-2 (4%) and 9 of 73 GPT-2 poles in Qwen (12%). ERA trains a nonlinear map between embedding vectors of different widths for retrieval. It tests no unit and no explanation, so it does not change the sister search or its rotated reference.
- **The closest existing work is the fitted-direction analysis (#7349).** `scripts/fitted_directions.py` fits a ridge map from each layer's MLP activations of another model to a pole's strength. It trains on 300 of the 500 corpus documents and tests on 100. It compares the fit with the best single neuron, a random rotation, a random-weights twin and a token baseline. Of the poles with no sister in another family, 64% of rows match a fitted direction on held-out documents. In layers after the first, 44% of rows match beyond the token (`docs/analyses/fitted-directions.md`). ERA's adapter is nonlinear and acts on whole embeddings, not on one layer's neuron activations. Its data claim concerns anchor choice, not a shared concept. It does not replace the ridge fit or add a null that the analysis lacks.
- **Anchor choice is the one idea that carries over.** ERA picks spread-out anchors by cosine farthest-point sampling in the target space. The sister search reads all 500 documents of `corpus.jsonl`. The fitted-direction analysis splits the same 500 documents into fixed train, validation and test sets. The corpus presets in `openinterpretability/corpora/corpus_presets.py` set dataset and language shares, not document spread. Nobody tested whether farthest-point sampling would lower the document cost of these analyses. It is also unclear which model's embedding space would pick documents that separate neurons. The related open question is #3191 on how much a neuron's apparent function depends on the scan corpus. This page opens no follow-up issue, because the paper gives no concrete change that the repo should make.
- **A diversity rule needs an outlier safeguard.** ERA's own limits note that FPS spends budget on disconnected outliers on heavy-tailed corpora. That hurt SciDocs at every budget and FiQA at small budgets. Any scan-text selection by embedding spread would need to bound outliers or mix in random documents. ERA gives no evidence for the right mix.
- **No decision-rule change.** Nothing here changes the protocol, the verdict rule or a gate.
