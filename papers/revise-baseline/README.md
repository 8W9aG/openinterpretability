# How often does a second attempt at a neuron explanation pass review?

An explanation of a neuron's behaviour is written by one model and tested by a second model that writes prompts meant to break it. When an explanation passes some of the review's tests but not all, a follow-up attempt revises it with the failed prompts in view. We ask how often that follow-up passes. Over 3,192 follow-ups on neuron poles of six language models, 31.1% pass (95% Wilson interval 29.6% to 32.8%). The rate is 33.5% for a first follow-up and 28.5% for later ones. It is 38.4% on Qwen2.5-0.5B and 25.6% against 32.0% in the late and early layers of Pythia-70m. This gives a baseline for the claim that the late units of a subject–verb agreement circuit are as explainable as the early ones. Six of the circuit's seven second attempts passed. That is 2.2 times the rate on Qwen2.5-0.5B, and it has a chance of 1.5% under that rate. The follow-ups are not a random sample, because each follows a failure and a planner chose it. So the baseline is a reference and not a matched control.

**Status:** Published 2026-12-23. Changes since are in the addenda at the end.

## Introduction

Papers that score neuron explanations usually report the share that pass at the first reading (Huang et al., 2023). A pipeline that keeps trying differs from that setting: a unit that fails once can get another attempt, and the model that writes the explanation then sees which test prompts broke the first one. A pass after a second attempt is not a first-reading pass, so it cannot be set beside a first-reading rate. The two numbers differ in what each selects for.

Our analysis of a subject–verb agreement circuit hit this problem. Thirteen of its twenty audited units passed after at most two attempts, whereas random units of the same model pass about 30% of the time at the first reading. The analysis warned that the two rates do not compare, and it gave no rate for second attempts to compare with. This paper supplies that rate.

The contributions are these:

- The share of follow-up attempts that pass review, over every follow-up of a failed attempt in our set of tested explanations, with Wilson intervals.
- That share by model and by the early or late half of the layers, and for first follow-ups apart from later ones.
- A comparison of the circuit's six passing second attempts out of seven with that share.

The paper bears on research question 2, *How reliable is one verdict?* ([research questions](../../docs/research-questions.md)), because a verdict after a revision is a different quantity from a first verdict.

## Related work

Huang et al. (2023) test explanations of neurons of GPT-2 XL on new text and by intervention. They report explanations as written, with no second attempt. Oikarinen et al. (2025) compare metrics for neuron explanations, and also score each explanation once. We know of no work that reports how often a revision of a failed explanation passes. Our own [reliability study](../verdict-reliability/README.md) measures how often a verdict changes when the review is repeated. That is a different noise from the one here, because it keeps the explanation fixed.

## Method

**Poles and attempts.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. An *attempt* is one explanation of a pole with its adversarial review: a second model writes test prompts, and a fixed rule on the pole's activations gives one of three outcomes. The explanation *passes*, it *fails*, or it *passes some tests but not all*. Our set of tested explanations held 10,306 attempts on neuron poles on 2026-12-23, with each erratum applied and each attempt that an erratum sets aside left out.

**Follow-ups.** A follow-up is an attempt whose record names an earlier attempt on the same pole as the one it revises. The planner draws such a revision for a pole whose attempt passed some tests but not all, and the model that writes the explanation receives the failed test prompts. The base of this paper is every follow-up whose earlier attempt passed some tests but not all. It holds 3,192 follow-ups. Of them, 1,707 revise a first attempt, and 1,485 revise an earlier follow-up. The statistic is the share that pass, $k/n$, with the Wilson (1927) interval of $k$ passes in $n$ follow-ups:

$$
\frac{\hat p + z^2/2n \pm z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n}
$$

where $\hat p = k/n$ and $z = 1.96$.

**Models and halves.** The attempts are on GPT-2 small (Radford et al., 2019), GPT-2 medium, Pythia-70m (Biderman et al., 2023), and Qwen2.5 of 0.5, 1.5 and 3 billion parameters (Yang et al., 2024). A pole is early when its layer is in the first half of the model's layers, and late otherwise.

**Comparison.** The circuit's second attempts were seven on Qwen2.5-0.5B, six of which passed. We give the Wilson interval of 6 in 7, and the chance of six or more passes in seven trials at the baseline's rate, which is an exact binomial tail. The second is a descriptive number, not a test of a pre-registered hypothesis.

**Figure.** Figure 1 reveals its groups in turn, from the whole set to the circuit's row. The animation is a build-up of the rows, and every mark is measured.

## How often does a follow-up pass?

Across the base, 994 of 3,192 follow-ups pass, a rate of 31.1% (29.6% to 32.8%). A first follow-up passes in 571 of 1,707 cases (33.5%, 31.3% to 35.7%), and a later one in 423 of 1,485 (28.5%, 26.2% to 30.8%). The interval of the first does not overlap that of the later ones. This suggests that each further attempt on a pole is slightly less likely to pass, because the planner continues only on poles that kept failing.

![Four groups of rows, each row a dot and an interval for the share of follow-ups that pass, with one row for the circuit's second attempts at the bottom](media/rates.svg)

**Figure 1.** A second attempt passes about one time in three, so the circuit's six of seven is well above the baseline for second attempts. The dot is the share of follow-ups that pass and the line is its 95% Wilson interval. The last row is the seven second attempts of the agreement circuit on Qwen2.5-0.5B.

## Does the rate depend on the model and the layer?

Pythia-70m supplies 2,605 of the follow-ups, which is 82% of the base, and its rate is 28.9% (27.2% to 30.7%). The other five models give between 35% and 47%: Qwen2.5-0.5B 38.4% of 229, Qwen2.5-1.5B 43.5% of 46, Qwen2.5-3B 45.9% of 109, GPT-2 small 35.4% of 113 and GPT-2 medium 46.7% of 90. The intervals of the five smaller groups are wide, 12 to 28 points. Late layers pass less often than early ones in the whole base: 28.4% of 1,576 against 33.8% of 1,616. In Pythia-70m the split is 25.6% of 1,244 against 32.0% of 1,361, and in Qwen2.5-0.5B it is 35.3% of 150 against 44.3% of 79. The other four models have fewer than 70 follow-ups in each half, and their halves differ by less than their intervals. So the late half passes less often in the two models with enough follow-ups to show it.

## How does the agreement circuit compare?

The circuit's seven second attempts passed six times, which is 85.7% (48.7% to 97.4%). The baseline for all models is 31.1% and for Qwen2.5-0.5B it is 38.4%. The chance of six or more passes in seven attempts at those rates is 0.5% and 1.5%. The circuit's interval does not reach the baseline's rate. So the circuit's second attempts pass more often than follow-ups in general, and its units are not harder to explain than the units that the baseline draws from. The sample of seven is small, and the 1.5% is one of several comparisons that we could have made, so we treat it as a reference and not as a test.

## Discussion

The baseline changes how the circuit's result reads. Its first-reading rate of 35% for the top twenty units, against 30.2% for random units, showed no difference. Its rate after a second attempt, 65% of the twenty, is not a first-reading rate either, but its seven second attempts pass at about double the rate of follow-ups in general. The most direct reading is that the failed test prompts told the model that writes the explanation what was wrong, and that the circuit's units were explainable in the sense that a narrower claim could pass. That reading is open to a different one: the planner picks follow-ups by a rule that we do not model, and a follow-up on a unit with a strong signal may pass more often than the base's average.

## Limitations

- **The follow-ups are not a random sample.** The planner chose each pole, and the review's rules changed between versions, so the base mixes versions of the rule. We did not separate them here.
- **One model dominates.** Pythia-70m supplies 82% of the base, so the pooled rate is mostly its rate. We report each model's rate for that reason.
- **Chains.** A later follow-up revises a follow-up that itself failed, so the 1,485 later follow-ups are not independent of the first ones. The intervals treat all follow-ups as independent, so they are too narrow.
- **The circuit's units are in the base.** The seven second attempts are among the 229 of Qwen2.5-0.5B, so the comparison is not independent of the baseline. Their effect on the baseline is at most 6 passes of 88.
- **A matched baseline needs the newest rule.** Protocol 0.9 added two tests, and only a few random follow-ups ran under it. A baseline under that rule alone does not yet exist.

## Conclusion

A follow-up of a failed explanation passes review about one time in three (31.1%), more often as a first follow-up than later, and less often in late layers than in early ones. The agreement circuit's second attempts passed six times in seven, which is well above that baseline, but the sample is small and the baseline is not matched.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Huang, J., Geiger, A., D'Oosterlinck, K., Wu, Z., & Potts, C. (2023). *Rigorously assessing natural language explanations of neurons*. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212. [doi:10.2307/2276774](https://doi.org/10.2307/2276774).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

```bash
uv run python scripts/revise_baseline.py --out papers/revise-baseline/results.jsonl
uv run python scripts/paper_figures.py
```

`revise_baseline.py` reads the records in `wiki/experiments/` and writes `results.jsonl`. Its tables are the rate of follow-ups that pass (`rate`, by all, model, half, first and model with half) and the circuit's comparison (`circuit`). The script is deterministic and uses no seed.

### Models and agents

Claude Sonnet 5.5, as an agent in Claude Code, planned the analysis, wrote the script and wrote this paper. The explanations and test prompts in the records came from the models that the records name.
