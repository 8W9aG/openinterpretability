# SAEScientist-Bench

**Citation.** Yuqiao Tan, Shizhu He (corresponding author), Jun Zhao and Kang Liu. All four authors are at the Key Laboratory of Cognitive Intelligence, Institute of Automation, CAS. All four are also at the School of Artificial Intelligence, University of Chinese Academy of Sciences. "SAEScientist-Bench: Can AI Agents Conduct Autonomous SAE Interpretability Research?" arXiv:2609.09113 [cs.AI, cs.CL, cs.LG]. Version 1 is dated 8 September 2026, and version 2 is dated 11 September 2026. Preprint, no venue given: the arXiv comment says "Preprint. Work in Progress". [Paper](https://arxiv.org/abs/2609.09113). [Code](https://github.com/Trae1ounG/SAEScientist). The paper gives no separate link to its data or its agent traces. It states no funding. Its AI-use statement says that generative AI tools helped only with the writing. **Mismatch:** none in the title or the authors. The LaTeX source uses the ICLR template, but the paper claims no venue.

**Status.** Not applicable. The benchmark scores an agent's choice of one SAE feature for a named concept. The repo explains native neuron poles that a random draw selects, and its benchmark scores explanations, not feature choices. The paper's two lessons, that agents misread their measurements and that selectivity is not steering, are already in the repo's records and analyses.

**Read.** On 2026-12-16 a reading subagent fetched `https://arxiv.org/abs/2609.09113` and the full v2 HTML at `https://arxiv.org/html/2609.09113`. It read the abstract, Sections 1 to 8, the reproducibility and AI-use statements, the references and Appendices A to E verbatim. That includes Tables 1, 2 and 4 to 29 and the full judge prompts. It recovered the equations from their LaTeX alt text. It did not see the images of Figures 1 to 12. So it has only their captions and the numbers that the text quotes from them. It did not open the PDF or the GitHub repository, and it did not compare v1 with v2. The reader was this page's author, a model, through that subagent's report.

## Summary

**Claim.** Frontier agents can find SAE features that separate a concept's texts from controls almost as well as an expert can. But the features that they choose steer the model's generation much less well than the expert's features. The authors say that the gap comes from poor counterexamples, surface distractors and misread measurements, not from too little search.

**Method.**

- **Model and units.** Gemma-2-9B-IT, with Gemma Scope residual-stream JumpReLU SAEs at layers 9 and 20, each 131,072 features wide. SAE features only: no native neurons and no transcoders.
- **Tasks.** 20 concept and layer tasks over 17 concepts. Examples are six languages, "cat", gardening, three finance concepts at both layers, clinical symptoms and weather forecasts.
- **Agent interface.** The agent receives the concept, the model and SAE identifiers, the hook point and the width. Its only tool, `probe_sae`, takes up to 64 texts that the agent writes. The tool returns the top features on those texts, or the activations and ranks of given candidates. The agent submits one feature ID.
- **Agents.** Ten agents at high reasoning effort, eight in Cursor and two in Codex. They have no network, no step limit and a 60-minute timeout. Each agent runs every task 3 times, so 600 episodes in all.
- **Ground truth.** One "Expert" feature per task, from Neuronpedia. For "cat" it is Neuronpedia's steering preset. For the other tasks, the authors chose candidates with 6 positive and 6 negative probes. Then they checked them on 8 positive, 8 hard-negative and 4 neutral texts.
- **Metrics.** *Rank* compares the mean dictionary rank of the chosen feature on positive texts with the Expert's rank. It can exceed 100. *Activation* is 100 × max(0, 2·AUROC − 1), with positives against hard-negative and neutral texts. A text's activation is the mean of its top 3 tokens. *Steering* adds the feature's decoder direction at every token on 20 instructions. GPT-4o rates target relevance from 0 to 4 for the baseline, the steered text and a norm-matched random direction. The score is the steered rating above the larger of the two controls, scaled to 100. *Overall* is the mean of the three.
- **Baselines.** The Expert feature, and one random direction (seed 0) inside the steering score. There is no random-feature baseline and no human agent.

**Findings, as the source reports them.**

All numbers are verbatim from the paper. Agent rows are means over 3 runs ± their standard deviation, over 20 tasks.

| Setting | Overall | Rank | Activation | Steering |
| --- | --- | --- | --- | --- |
| Expert features (Table 1) | 85.56 | 100.00 | 98.92 | 57.75 |
| Kimi K3, best Overall (Table 1) | 65.82 ± 1.87 | 74.30 ± 5.60 | 92.91 ± 1.07 | 30.26 ± 2.02 |
| Claude Opus 5 (Table 1) | 65.41 ± 0.41 | 75.35 ± 0.14 | 91.89 ± 0.86 | 28.99 ± 2.01 |
| Claude Sonnet 5 (Table 1) | 65.04 ± 2.20 | 73.45 ± 2.81 | 92.01 ± 3.47 | 29.66 ± 2.68 |
| Grok 4.6, best Steering (Table 1) | 62.93 ± 1.01 | 67.21 ± 3.07 | 90.11 ± 0.83 | 31.47 ± 3.39 |
| GPT-5.6 Luna, lowest Overall (Table 1) | 50.27 ± 7.40 | 46.92 ± 14.91 | 83.36 ± 1.72 | 20.54 ± 5.76 |

| Setting | Result |
| --- | --- |
| Expert recovered, of 60 episodes (Appendix B.1) | Opus 5 in 25, Sonnet 5 in 24. Opus 5 tests the Expert but chooses another feature in 27 episodes, Sonnet 5 in 9 |
| Search effort (from Figure 4, as the text quotes it) | GPT-5.6 Sol: 115.1 texts, 20.2 candidates. Opus 5: 77.6 texts, 80.2 candidates |
| Portuguese task (Table 6) | Sol's feature: Rank 3.97, Activation 100, Steering 88.75, Overall 64.24. Expert: Overall 95.00 |
| Same feature in all runs (Table 29) | 20% (GLM-5.2) to 55% (Gemini 3.8 Flash) of tasks |
| Max token against top-3 mean, AUROC (appendix) | Sol 0.969 against 1.000. Opus 4.8 0.927 against 0.958 |
| Spearman ρ with an intelligence index, 4 models (Appendix E.1) | Overall 0.800, Activation 1.000, Rank 0.400, Steering 0.400 |
| Archive (Appendix A.5) | 600 episodes, 4,873 probe calls, 49,407 texts. 10,940 steered generations and 14,880 ratings |

## Where the claims go beyond the evidence

- **The Expert was chosen on the evaluation texts.** Appendix A.2 says that the evaluation texts "were used during Expert construction". So the Expert's Activation of 98.92 is partly fitted to the test set, and the agents' gap to it is too large.
- **The steering control never fires.** Appendix D.2 reports that every baseline and random-direction rating has zero target relevance. So the Steering score is in effect the judge's rating of the steered text alone, with no working null.
- **The steering scales are not the same.** Each agent's feature receives its own scale from a grid search, but the Expert's scale is fixed. The paper does not test how this choice moves the 57.75 against 31.47 gap.
- **One judge model, and no human check.** GPT-4o at temperature 0 gives every Steering rating. The authors name this limit in Section 7 and suggest judge ensembles and human checks.
- **One model, two layers, one reference feature per task.** Every result is on Gemma-2-9B-IT with one SAE family. The authors also name this limit. A concept can have more than one good feature, so a different feature is not always worse.
- **No intervals or tests on the ranking.** Three runs give a standard deviation, but no interval or significance test. The top three Overall scores, 65.82, 65.41 and 65.04, are closer than their standard deviations. The correlation with the intelligence index rests on 4 models.
- **No random-feature or untrained-model baseline.** The paper cites Heap et al. on random transformers, but no task asks how well a random feature or a random-weight SAE scores.
- **One number goes beyond its setting.** Section 5.4 calls Sol's 88.75 a result "across the full 20-instruction benchmark suite". Table 6 gives it for the Portuguese task only.

## Use in this repo

- **The repo already measures that agents misread measurements.** In `docs/analyses/proposer-measure-ab.md` (#9159), proposers measured their own near misses on 7 of 9 Pythia-70m poles. Specificity still did not rise: 3 of 9 passed in each arm, paired difference −0.04 (95% interval −0.09 to +0.01). Binding `self_checks` (#9205) address that gap. The paper's case studies show the same fault in feature search.
- **Independent review does what the paper's hidden evaluation set does.** Here a separate reviewer model writes adversarial probes that the proposer never sees (`openinterpretability/agents/reviewer.py`). The paper's agents check only their own probes, and nobody reviews their reports.
- **Selectivity is not steering, and the repo reports both.** `openinterpretability/scans/steering_effect.py` (#10513) judges blind, shuffled continuations from baseline, ablated, clamped, control and prompted conditions. It is reported, not gated (#3209). Its control conditions are measured, so the repo does not have the paper's zero-control problem. [`axbench.md`](axbench.md) covers the steering comparison in more detail.
- **The repo's benchmark measures a different task.** `docs/benchmark.md` scores an explanation of a randomly drawn neuron pole against measured probe labels. Its test split uses fresh probes that no explanation saw. SAEScientist-Bench scores the choice of a feature for a named concept against an expert's choice. Concept-first search here is the `sparse-probing-search` skill.
- **The repo's random-draw rule avoids the paper's Expert bias.** Units here come from a random draw, and the untrained-model null (`docs/analyses/untrained-null.md`) gives a floor for verdicts. The paper's reference features came from the same texts that score the agents.
- **Peak against top-3 mean is not a reason to change.** The paper prefers the top-3 token mean to the max token for activation. The protocol's activity rule uses each probe's peak (`docs/PROTOCOL.md` §1), and the hard negatives test that peak directly. A change to it would be a change to the decision rule.
- **No follow-up issue.** The paper adds no gate, agent step or baseline that the repo lacks.
