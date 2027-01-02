# DeepSeek passes more neuron explanations per dollar than Groq GPT-OSS on the same units, but most passes fail an independent review

Different units, protocols and dates confound a comparison of model families for neuron explanation. We ran a controlled comparison of DeepSeek Flash and Groq's GPT-OSS 120B on the same 12 randomly drawn neuron poles from Pythia-70m and GPT-2 small under protocol v0.13. Each family wrote and reviewed one explanation of each pole from the same scan evidence, and every primary pass went to a blind independent review by the other family. We found that DeepSeek passed 4 of 12 primary attempts (33.3%, 95% CI 13.8% to 60.9%) for $0.78, against 2 of 12 (16.7%, 4.7% to 44.8%) for $1.44 for Groq GPT-OSS 120B. The paired difference was 16.7 points (95% CI −19.2 to 47.8, exact McNemar p = 0.625), and cost per primary pass was $0.19 against $0.72. Only 2 of the 6 primary passes survived independent review by the other family, both from DeepSeek. The point estimates favour DeepSeek, but the interval is wide and a primary pass is a noisy signal of a durable explanation.

**Status:** Preprint. Work left: #16497 (larger paired sample and durability estimate).

## Introduction

A neuron explanation is cheap to write and expensive to test. An attempt at a neuron pole, one sign of an MLP neuron's activation, needs a corpus scan, a writing model, a second model that writes test prompts to break the explanation, and a fixed rule. That rule decides whether the explanation passed. Recent work argues that native neurons are a usable basis (Cammarata, 2026, and Tigges et al., 2026). Evaluations of natural-language neuron explanations find large gaps between what an explanation says and what the neuron does (Huang et al., 2023, and Oikarinen et al., 2025). If one model family produces passing explanations more cheaply than another, the choice of family changes how much of a model a fixed budget can explain.

Our earlier study grouped attempts by the family of the model that wrote them (Verdict prediction, [verdict-prediction](../verdict-prediction/README.md)). There, Claude attempts in a coding-agent harness cost about $1.57 with a pass rate of 44.6%, while attempts written by Meta's Muse cost about $0.03 with a pass rate of 9.5% to 14%. Three confounds weakened that comparison: the families worked on different units, under different protocol versions and at different times. The maintainer asked for a controlled test on the same random sample of units under one protocol. Claude Code and the Anthropic API stopped working for this research on this machine, and Muse no longer ran here. The available pair was therefore DeepSeek and Groq.

This paper reports that controlled test. Its contributions are:

- A paired dataset of 12 randomly drawn, previously unstudied neuron poles from Pythia-70m and GPT-2 small, with one shared scan and one attempt by each of DeepSeek Flash and Groq GPT-OSS 120B under protocol v0.13.
- Primary pass rates, attempt costs and cost per passing explanation for both families, with paired comparisons and interval estimates.
- An independent, blind review of every primary pass by the other family, which measures whether a pass survives a second attempt to break the explanation and gives a cost per durable pass.
- A reproducible runner and result file (`scripts/agent_family_comparison.py`, [results.jsonl](results.jsonl)) that record every priced call.

The work bears on research question 0, *How much of each model does our set of tested explanations explain?* ([research questions](../../docs/research-questions.md)), because the cost and reliability of an attempt set the rate at which the set can grow.

## Related work

Huang et al. (2023) test GPT-4's explanations of GPT-2 XL neurons against new text and by intervention. They report precision 0.64 and recall 0.50 on a random sample of highly rated explanations, and little causal mediation by single neurons. Our review tests both directions of the observational claim: hard negatives for specificity and new positive texts for sensitivity. Oikarinen et al. (2025) show that many explanation metrics fail their sanity checks, and that balanced accuracy on rare concepts is sensitive to extra labels. Our fixed rule uses balanced accuracy on balanced test-prompt sets, so it is a threshold rather than a global quality score.

Cammarata (2026) argues that neurons are cleaner than the polysemantic picture suggests, and Tigges et al. (2026) give a large atlas of neuron descriptions written by one model family. Their counts of one-job poles are a different quantity from our pass rate: ours requires survival of an adversarial review with hard negatives and fixed thresholds. Our paper asks how much the writing family moves that pass rate when the unit, scan and protocol stay fixed.

Zheng et al. (2023) find that LLM judges show position, verbosity and self-enhancement biases, with GPT-4 giving its own answers a 10% higher win rate in their setup. Our primary attempts are self-reviewed because the same family writes the explanation and the test prompts. We therefore add a blind cross-family review of every pass and report whether a pass survives that review. The two families are also compared on the same small models: Pythia-70m (Biderman et al., 2023) and GPT-2 small (Radford et al., 2019).

## Method

**Units and scan.** A *unit* is one neuron pole: the positive or the negative side of one MLP neuron's activation. We drew six units from `EleutherAI/pythia-70m` and six from `openai-community/gpt2`, using seed 8112. We drew them from the poles in the model sweep table with maximum activation above zero and active share below 0.5. Those poles had no experiment, stop or draw record. The sample is a uniform random draw within each model after those exclusions. We scanned each unit once with `corpus.jsonl` and a 20,000-token sample. Pythia-70m used 1,024-token windows and GPT-2 used 128-token windows, matching the configured scan settings. No scan stopped on a dead or default-on pole. Both families received the identical evidence file and writing prompt for a unit.

**Attempts.** A *family attempt* uses one family for all LLM roles. The writing model produces the explanation and counterfactuals. The test-prompt model writes 30 test prompts and may revise them after a token check. A Jev judge scores the explanation on held-out windows (200 candidate windows). Both families used direct provider API calls without a coding-agent session, the same prompts and the same code path. We omitted the optional pre-submission mock review and ran no revision or retry after the review. We made one attempt per family and unit. The review applied protocol v0.13. A pass requires adequate hard negatives and positive texts, specificity at least 0.80, sensitivity at least 0.60, reproducing counterfactual changes, a consistent lookahead claim, beating confound baselines, and not being default-on. Because the writing and test-prompt models were from the same family, the independent-review check is false in every primary record. The record notes it, but the rule does not gate it. One Groq attempt (`openai-community--gpt2/L0/N2312-positive`) first produced a draft without the required output effect. We regenerated that one writing call once and used the second draft. The discarded call is not in that attempt's recorded cost.

**Cost.** An attempt's cost is the sum of priced calls in its final record: writing model, test-prompt model, token check and judge. We list prices per million tokens from the providers. DeepSeek Flash costs $0.15 for input, $0.60 for output and $0.003 for cached input. Groq GPT-OSS 120B costs $0.33 for input, $0.71 for output and $0.17 for cached input. We add no session cost because neither family ran in a coding-agent session. Our records price all 144 primary calls and all independent-review calls.

**Durability.** Every primary pass received one blind independent review by the other family under the same protocol, with a new set of 30 test prompts, the token check and the same judge settings. The reviewing family did not see the primary test prompts. An explanation is *durable* when it passes this independent review as well. Agreement is the share of primary passes that receive a pass from the independent review.

**Statistics.** We report Wilson 95% intervals for pass rates, the exact two-sided McNemar test for paired pass outcomes, and the Bonett–Price 95% interval for the paired difference in pass rates (DeepSeek minus Groq). Cost per pass is total priced spend divided by the number of primary passes. Cost per durable pass adds independent-review spend to primary spend and divides by durable passes. All numerators and denominators are in [results.jsonl](results.jsonl).

## How many explanations does each family pass?

DeepSeek passed 4 of 12 primary attempts and Groq GPT-OSS passed 2 of 12 (Table 1, Figure 1). The paired outcomes were concordant for one unit (both passed), seven units (neither passed), and discordant for four: DeepSeek alone passed three and Groq alone passed one. The paired difference is 16.7 percentage points in DeepSeek's favour, with a 95% interval from −19.2 to +47.8 points and an exact McNemar p of 0.625. The point estimates therefore favour DeepSeek, but the sample is too small to separate the families at conventional significance.

| Family | Model | Units | Passed | Pass rate [95% CI] | Spend | Mean per attempt | Spend per pass | Mean balanced accuracy |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| DeepSeek | All | 12 | 4 | 33.3% [13.8%, 60.9%] | $0.78 | $0.065 | $0.194 | 0.745 |
| DeepSeek | Pythia-70m | 6 | 1 | 16.7% [3.0%, 56.4%] | $0.43 | $0.071 | $0.425 | 0.720 |
| DeepSeek | GPT-2 small | 6 | 3 | 50.0% [18.8%, 81.2%] | $0.35 | $0.059 | $0.117 | 0.771 |
| Groq GPT-OSS 120B | All | 12 | 2 | 16.7% [4.7%, 44.8%] | $1.44 | $0.120 | $0.718 | 0.631 |
| Groq GPT-OSS 120B | Pythia-70m | 6 | 0 | 0.0% [0.0%, 39.0%] | $0.74 | $0.124 | — | 0.550 |
| Groq GPT-OSS 120B | GPT-2 small | 6 | 2 | 33.3% [9.7%, 70.0%] | $0.69 | $0.115 | $0.346 | 0.712 |

**Table 1.** Primary attempts on the same 12 paired units. Spend is the sum of priced API calls in the final records. A dash means the family had no primary pass in that slice.

The family gap differs by model. On Pythia-70m, DeepSeek passed 1 of 6 and Groq passed none. On GPT-2 small, DeepSeek passed 3 of 6 and Groq passed 2 of 6. Mean balanced accuracy follows the same direction, 0.745 for DeepSeek against 0.631 for Groq. Both families failed specificity often, and Groq's failed attempts had lower balanced accuracy. With six units per model, the per-model intervals overlap widely.

![Each family's attempt cost and outcome on each paired unit](media/paired.svg)

**Figure 1.** DeepSeek passes 4 of 12 paired units, and Groq GPT-OSS passes 2. Horizontal bars give the priced API cost of each family's attempt on the same units. A filled circle marks a pass, an open circle a partial pass and a cross a failure.

## Does a primary pass survive an independent review?

Six primary explanations passed, four from DeepSeek and two from Groq. Each received one blind independent review by the other family (Table 2, Figure 2). Only two of the six passed the independent review, both written by DeepSeek. The other three received a partial pass and one failed. The overall survival rate is 33.3% (95% CI 9.7% to 70.0%). By family, 2 of 4 DeepSeek passes survived (50.0%, 15.0% to 85.0%) and 0 of 2 Groq passes survived (0.0%, 0.0% to 65.8%). The independent reviews cost $0.246 in total, a mean of $0.041 per pass reviewed.

![Each primary pass and its independent review outcome](media/durability.svg)

**Figure 2.** 2 of 6 passing explanations stay passed under an independent review by the other family. Each row is one primary pass. The left mark is the primary pass and the right mark is the other family's blind review result.

| Family | Primary passes | Independently reviewed | Durable passes | Survival [95% CI] | Independent review spend | Primary plus review spend | Spend per durable pass |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| DeepSeek | 4 | 4 | 2 | 50.0% [15.0%, 85.0%] | $0.137 | $0.914 | $0.457 |
| Groq GPT-OSS 120B | 2 | 2 | 0 | 0.0% [0.0%, 65.8%] | $0.109 | $1.545 | — |
| Both families | 6 | 6 | 2 | 33.3% [9.7%, 70.0%] | $0.246 | $2.459 | $1.230 |

**Table 2.** Independent review of every primary pass. Durable passes are those that also passed the blind review by the other family. Spend per durable pass adds independent-review spend to all primary attempts of that family.

The fall in passes is the paper's most important qualification. A primary pass is one reviewing model's verdict on one set of test prompts, and different test prompts and a different family overturn four of six passes. The two families' self-reviews cannot be compared as if a pass were a property of the unit alone. In this sample, a primary pass overstates the number of explanations that a second family will accept.

## What does a pass cost?

Figure 3 shows cumulative spend against the number of passing explanations in sample order. DeepSeek reaches four passes after spending $0.78, while Groq GPT-OSS reaches two passes after spending $1.44. The mean attempt cost is $0.065 for DeepSeek and $0.120 for Groq, and cost per primary pass is $0.194 for DeepSeek against $0.718 for Groq. At the role level, the writing model accounts for most of both budgets: $0.417 over 12 DeepSeek attempts and $0.956 over 12 Groq attempts (Table 3). The test-prompt model costs $0.355 for DeepSeek and $0.476 for Groq, and the judge costs less than half a cent per attempt on average.

![Cumulative spend and passing explanations for both families](media/spend.svg)

**Figure 3.** DeepSeek reaches 4 passing explanations for $0.78, and Groq GPT-OSS 2 for $1.44. The marks show cumulative spend and passing explanations over the 12 paired units in sample order. Each marker is one completed unit's outcome. The horizontal axis is cumulative priced API cost in US dollars and the vertical axis is the number of primary passes.

| Role | DeepSeek total | DeepSeek mean | Groq total | Groq mean |
| --- | ---: | ---: | ---: | ---: |
| Writing model | $0.417 | $0.035 | $0.956 | $0.080 |
| Test-prompt model | $0.355 | $0.030 | $0.476 | $0.040 |
| Judge | $0.004 | $0.0003 | $0.004 | $0.0003 |

**Table 3.** Priced API spend by role across the 12 paired units. Means are per attempt. The test-prompt model cost includes token-check calls.

Cost per pass and cost per durable pass can point in different directions when durability is low. DeepSeek's cost per durable pass is $0.457 across its 12 attempts and four independent reviews. Groq GPT-OSS has no durable pass in this sample despite spending $1.545 across its attempts and reviews. The total spend of $2.459 is far below the $30 budget, so the stopping limitation was runtime rather than money.

## Discussion

On the same 12 units, DeepSeek Flash produced more passing explanations than Groq GPT-OSS 120B and did so at lower cost per attempt and per pass. The point estimate for the paired pass-rate difference is 16.7 points, and the cost per pass is about 3.7 times lower for DeepSeek. That direction agrees with the unadjusted comparison in our earlier analysis, but the controlled interval here spans a loss for DeepSeek as well as a large gain. A 12-unit sample cannot settle the family ranking. The two models differ in one comparison only, so this is a pilot, not a reliable estimate of the size of the family effect.

The independent review changes the interpretation of the cost. A pass from the family that wrote the explanation is not a durable explanation: four of six primary passes fail or partly fail when the other family writes fresh test prompts. Both of Groq's primary passes received a partial pass from DeepSeek, while DeepSeek's four passes split evenly between durable passes and failures. The cost of confirmation is small compared with the cost of the attempt in this sample, about $0.04 per pass, but the uncertainty about durability is large. Any ranking of families should therefore report durable passes, not only first passes, and should treat a first pass as a screening result.

Why did the families differ? The main measured cost difference is the writing call's output length and token price. Groq GPT-OSS spent $0.956 on writing calls against $0.417 for DeepSeek, and its mean balanced accuracy on failed attempts was lower. The sample cannot separate model quality from output length, reasoning effort, or the self-review habit. Groq's profile in this checkout uses high reasoning effort, while DeepSeek's direct path uses its own defaults. Both are part of the family as we configured it here, not isolated model weights. The paper therefore compares the two configured agent families, not the underlying models at matched compute.

The controlled design also exposes a practical weakness in the current self-review setup. Because the primary attempts are self-reviewed, the family that writes the explanation also writes the test prompts. Zheng et al. (2023) document self-enhancement in LLM judges, and our independent review is a direct test of that concern. The consistent drop from six primary passes to two durable passes suggests that single-family pass rates should not be read as ground truth. A two-family confirmation, or a fixed third-family reviewer where available, is a cheap addition to the protocol and a better basis for comparing agents.

## Limitations

- The sample has 12 paired units, six per model, drawn with one seed. The paired pass-rate interval is wide and includes zero. Six units per model cannot resolve model-by-family interactions.
- Both primary attempts are self-reviewed. The independent review uses one model from the other family and one new set of test prompts. It measures the agreement of one alternative family, not the truth of the explanation. Reviewer noise and family disagreement remain confounded.
- We scanned 20,000 tokens per unit and scored explanations on 200 candidate windows. These are smaller than the largest stored runs. Both families saw the same evidence and settings, so the comparison is fair, but absolute pass rates may differ under other scan sizes or scoring settings.
- We omitted the optional pre-submission mock review and ran one attempt per family and unit with no revisions. This measures first-pass economics, not the cost to reach a pass after retries, which may be the relevant quantity for an explanation run.
- We regenerated one Groq primary proposal after it omitted a required field. We also exclude one discarded early trial pair from pipeline setup. The recorded total of $2.459 omits those discarded calls. Their cost is small against the $30 budget, but it makes the recorded figure a lower bound on total spend.
- We ran the two families on their configured direct-call paths on one machine. The DeepSeek path and Groq path differ in provider API, token limits and reasoning effort. The result applies to those configured families, not to matched model comparisons.

## Conclusion

On the same 12 neuron poles, DeepSeek Flash passed 4 of 12 primary explanations for $0.78, while Groq GPT-OSS 120B passed 2 of 12 for $1.44. The paired pass-rate difference is 16.7 points with a wide interval that includes no difference, so the cost advantage of DeepSeek in this pilot is a point estimate rather than a demonstrated effect. More importantly, only 2 of the 6 primary passes survived a blind independent review by the other family, both from DeepSeek. A family comparison that counts only self-reviewed passes overstates how many explanations another family will accept. Follow-up #16497 holds the remaining 18 units of the original draw and a larger sample.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Huang, J., Geiger, A., D'Oosterlinck, K., Wu, Z., & Potts, C. (2023). *Rigorously assessing natural language explanations of neurons*. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. In Proceedings of the 42nd International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an interpretable basis*. Goodfire Research. [Post](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). *Judging LLM-as-a-judge with MT-Bench and Chatbot Arena*. In Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685).

## Appendices

### Reproduce

The runner sampled the units, ran one shared scan per unit, ran both family attempts and the independent reviews, and wrote the result file. We ran the commands from the repository root with `corpus.jsonl` present and without an inherited model-worker socket:

```sh
uv sync --frozen
env -u OPENINTERPRETABILITY_WORKER uv run python scripts/agent_family_comparison.py sample \
  --out papers/agent-family-comparison/sample.json
env -u OPENINTERPRETABILITY_WORKER uv run python scripts/agent_family_comparison.py run \
  --manifest papers/agent-family-comparison/sample.json \
  --root exchange/agent-family-comparison --corpus corpus.jsonl --parallel 4 --device mps
env -u OPENINTERPRETABILITY_WORKER uv run python scripts/agent_family_comparison.py report \
  --manifest papers/agent-family-comparison/sample.json \
  --root exchange/agent-family-comparison \
  --out papers/agent-family-comparison/results.jsonl
uv run python scripts/paper_figures.py
```

The fixed manifest is in [sample.json](sample.json). The raw attempts and independent reviews are in the scratch folder. [results.jsonl](results.jsonl) holds every unit, family summary, paired test, durability summary and cost table used by the paper.

### Per-unit outcomes

| Unit | DeepSeek primary | DeepSeek cost | DeepSeek independent | Groq primary | Groq cost | Groq independent |
| --- | --- | ---: | --- | --- | ---: | --- |
| pythia-70m L3/N1180+ | partial | $0.062 | — | failed | $0.110 | — |
| pythia-70m L2/N1848+ | partial | $0.079 | — | partial | $0.120 | — |
| pythia-70m L3/N1853+ | partial | $0.095 | — | partial | $0.166 | — |
| pythia-70m L4/N1532+ | partial | $0.070 | — | partial | $0.124 | — |
| pythia-70m L0/N124+ | partial | $0.057 | — | partial | $0.116 | — |
| pythia-70m L4/N678+ | passed | $0.062 | passed | failed | $0.108 | — |
| gpt2 L0/N2312+ | partial | $0.057 | — | failed | $0.099 | — |
| gpt2 L0/N47+ | passed | $0.066 | passed | passed | $0.133 | partial |
| gpt2 L10/N466+ | passed | $0.056 | partial | failed | $0.110 | — |
| gpt2 L6/N1042+ | partial | $0.066 | — | passed | $0.135 | partial |
| gpt2 L6/N2269+ | partial | $0.045 | — | partial | $0.106 | — |
| gpt2 L4/N1333+ | passed | $0.061 | failed | partial | $0.111 | — |

**Table 4.** Per-unit outcomes and primary attempt costs. A dash means the unit did not have a primary pass and therefore no independent review.
