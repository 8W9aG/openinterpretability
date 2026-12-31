# Perplexity and Intelligence

**Citation.** Jakub Pachocki (Chief Scientist, OpenAI). "Perplexity and Intelligence". [OpenAI post](https://openai.com/index/perplexity-and-intelligence/), 22 November 2026. It is an OpenAI website blog post, with no peer review and no preprint. The post links no code, data, corpus or appendix. Its page tags are "Compute Scaling", "Ethics & Safety" and "2026". It states no funding, conflict or AI-writing disclosure. It cites Dario Amodei's "We must pace the frontier" and an OpenAI post on CoT monitorability.

**Mismatches found.**

- **Loss and perplexity.** The prose calls perplexity "or, equivalently, cross-entropy loss". Footnote 2 says that the tracked quantity is the log of perplexity, also called cross-entropy loss. All reported numbers are log-perplexity.
- **The 0.8 milestone.** The prose puts cybersecurity and mathematics capabilities "below 0.8". The chart labels "Cybersecurity expert" at 0.828, above 0.8. It labels the Millennium Prize result at 0.761.

**Status.** Planned. #9191 reviews Jared Kaplan's Anthropic reply to this post, and that review would use this page. No code, skill or protocol in this repo depends on it. The post looks inside no model and reports no unit experiment.

**Read.** On 2026-12-31 a `web-fetch` subagent, a model (DeepSeek Flash), read the post for this page's author. It read the full body and all five footnotes through a reader mirror and the raw HTML. It recovered the single chart's data and labels from the page's embedded Vega-Lite spec, not from a rendered image. It did not follow the post's outbound links. The post has one chart, no tables and no appendices. The report gave short passages verbatim.

## Summary

**Claim.** Perplexity, or cross-entropy loss on held-out text, is a stable measure of the "intelligence substrate" that pretraining produces. Progress on it tracks the emergence of capabilities. The author proposes it as a shared metric for model developers and as a basis for shared safety standards.

**Method.**

- The post is an argument, not a study. It reports one internal series of base-model log-perplexity over time. The series uses a held-out set from OpenAI's internal codebase, for a fixed snapshot.
- It labels released models from GPT-3.5 to GPT-6.2 Astra with capability milestones. It also plots one unnamed internal model as a separate square.
- It adds one anecdote about open mathematics problems. For more than a year, OpenAI posed such problems to models. At log-perplexity ~0.76, a model "started producing groundbreaking results".
- It proposes shared norms for evaluation, red-teaming and transparency standards.
- It proposes "common limits" based on perplexity and other measurements. Developers would not cross a limit until monitoring reaches a concrete milestone, such as "a successor to CoT monitors".
- It does not name interpretability as a monitoring measure. The word "interpretable" occurs once, about pretraining being "less interpretable" than design.

**Findings, as the source reports them.** Prose values come from the post's text. Chart values and labels come from the page's embedded Vega-Lite data.

| Setting | What the post reports |
| --- | --- |
| GPT-3.5, prose | "at a log-perplexity of ~0.99 on our current main evaluation dataset" and "capable of fluent conversation" |
| GPT-4, prose | "at ~0.91" and "proficient at utilizing chain-of-thought reasoning productively" |
| Below 0.8, prose | "the emergence of transformative capabilities in fields like cybersecurity and mathematics" |
| ~0.76, prose | "a model of log-perplexity ~0.76 ... started producing groundbreaking results" |
| 0.68–0.7 window, prose | "we should expect further transformative capabilities" |
| GPT-3.5, chart (March 2022) | 0.986 and "Fluent conversation" |
| GPT-4, chart (March 2023) | 0.913 and "Benefits from thinking before answering" |
| GPT-4 Turbo, chart (November 2023) | 0.909 |
| GPT-4o / o1, chart (May 2024) | 0.904 |
| GPT-4.5, chart (February 2025) | 0.876 |
| GPT-4.1 / o3, chart (April 2025) | 0.902 |
| GPT-5 / 5.1, chart (August 2025) | 0.893 |
| GPT-5.2, chart (December 2025) | 0.888 |
| GPT-5.3-Codex / 5.4, chart (February 2026) | 0.871 and "Useful coder" |
| GPT-5.5, chart (April 2026) | 0.848 |
| GPT-5.6 Sol, chart (July 2026) | 0.828 and "Cybersecurity expert" |
| GPT-6 Astra, chart (September 2026) | 0.783 |
| GPT-6.2 Astra, chart (November 2026) | 0.761 and "Solved a Millennium Prize math problem" |
| Unnamed internal model, chart (November 2026) | 0.732, shown as a square marker off the released-model line |
| Timeline for pretraining research | "as soon as 2027 we could conceivably see a similar avalanche of fundamental pretraining advancements" |

## Where the claims go beyond the evidence

- **One lab and one internal corpus.** All numbers come from OpenAI's internal codebase at a fixed snapshot. The post gives no dataset size, tokenizer, context length, snapshot date or log base. It concedes that labs use different datasets and data mixtures. So the series cannot yet serve as the shared cross-lab metric it proposes.
- **The series has no uncertainty.** It reports one point per model, with no seed, interval or sampling detail. The milestone labels are assigned to models after the fact. No rule links a loss value to a capability before it appears.
- **The milestone labels are not defined measures.** Labels such as "Cybersecurity expert" and "Solved a Millennium Prize math problem" appear only in the chart and prose. The post gives no benchmark, evaluator or criteria for them.
- **The prose and the chart disagree.** The prose puts cybersecurity and mathematics "below 0.8". The chart labels "Cybersecurity expert" at 0.828. It labels the Millennium Prize result at 0.761.
- **The plotted line is not monotonic.** GPT-4.5 at 0.876 is followed by GPT-4.1 / o3 at 0.902. The chart pairs base and reasoning models in one label. It does not say which checkpoint each value belongs to.
- **The prediction has no test.** The 0.68–0.7 window and the 2027 acceleration are extrapolations. The post gives no forecasting model, interval or out-of-sample test. The author states this limit himself: "I don't know what those capabilities will be, and we may not be testing for them today."
- **The central claim ignores elicitation.** The post separates pretraining from later "prompting, finetuning or reinforcement learning". Its own limit says chain-of-thought does not reduce perplexity. So a loss drop measures at best the pretraining substrate, not all capability.
- **The author states four limits himself.** They are: hard cross-lab comparison, detachment from actionable evals, no account of gains outside pretraining, and an unknown floor for loss. Footnote 4 also concedes that code prediction is a poor proxy for the general capabilities of GPT-2 and GPT-3. This is to his credit.
- **No enforcement mechanism.** The call for common limits names no number, verification body or penalty. Its monitoring milestone is only an example: "a successor to CoT monitors". It does not name interpretability as a measure.

## Use in this repo

- **The post names no interpretability measure.** Its monitoring example is a CoT monitor. The registry's method, unit explanations, is not in its list of shared measures. This page records that gap but does not fill it.
- **What `coverage_target` could offer a pacing debate.** `coverage_target` is the verified-neuron share of a configured model (default 80%, `pyproject.toml`). `open-interpretability next` sends most draws to the smallest model below it (`openinterpretability/planning/planner_models.py`). It is a countable target for explanation coverage on open models. It measures how much of a model's units the registry explains, not whether a model is safe. No configured model is close to it. The registry-coverage analysis found that VERIFIED poles recovered under 1% of each model's MLP loss rise (`docs/analyses/registry-coverage.md`, 2026-11-13). So it is a progress measure for understanding, not a frontier limit today.
- **Loss changes of a few hundredths do not order unit formation.** `papers/neuron-development/` follows 86 passing Pythia-70m poles through 20 checkpoints. Loss falls from 11.09 to 3.62 nats by step 16,000. That is within 1% of its final 3.59. At that step the median correlation of the 85 positive poles with their final form is only 0.62. Fewer than half of the explanations hold from step 16,000 on. In OLMo 2 1B, a 2.35% loss drop in the 51B-token Stage 2 anneal breaks seven of ten explanations backward. So small loss drops do not track when poles settle or explanations hold. The post's thresholds are about scale across pretraining runs, not about edits inside one model.
- **After a fine-tune, loss and benchmarks miss what happens to units.** `papers/sequential-tuning/` fine-tunes Qwen2.5-0.5B and its instruct model through three narrow tasks. Each stage lowers its own held-out task loss. For example, SST-2 falls from 2.31 to 0.20 nats on the base model. Yet after three stages about 74% of 362 explanations keep on the base model and 71% on the instruct model (#5125, #6367). ARC-Easy follows the last task and does not track the losses. A short retraining restores the first task's loss and not the explanations. So a loss change of a few hundredths after a fine-tune does not tell whether an explanation survives.
- **A weight change with no retraining is tested at the units.** `papers/pruning-keep/` zeroes up to 90% of a neuron's input weights by magnitude on Pythia-70m. The paper starts from the premise that magnitude pruning removes most weights for a small loss. 94 of 127 explanations keep at 50%, 73 at 75% and 63 at 90%. At 90%, activations correlate with the unpruned form at a median of 0.54. The paper reads unit explanations directly and reports no held-out loss. So its keep counts have no mapping to a loss change.
- **Capability reviews.** The gBench review (`docs/literature/gbench.md`, #6433) covers a harness that pins a scaffold beside each served-model score. The SnyderBench review (`docs/literature/snyderbench.md`, #6437) covers research-proposal grading by AI judges. Neither measures pretraining loss or units. Both share this post's concern with stale or moving capability measures. gBench's scaffold versioning is a concrete form of the post's call for shared evaluation norms.
- **No follow-up issue and no decision question.** The post proposes a governance standard and reports no method that the repo could run on units. Its closest open work is #9191, the review of Kaplan's reply. That issue should compare the two posts' measures. `coverage_target` is not a frontier monitoring standard, so this post gives no reason to change the protocol.
