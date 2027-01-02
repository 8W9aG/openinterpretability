# Scaling Automatic Neuron Description

**Citation.** Dami Choi, Vincent Huang, Kevin Meng, Daniel D. Johnson, Jacob Steinhardt and Sarah Schwettmann, Transluce. "Scaling Automatic Neuron Description". Web report, published 23 October 2024, at [transluce.org/neuron-descriptions](https://transluce.org/neuron-descriptions). No venue given. The page shows no version or update.

- **Code.** [TransluceAI/observatory](https://github.com/TransluceAI/observatory), MIT licence, with the description code in `project/expgen`.
- **Models.** [Transluce/llama_8b_explainer](https://huggingface.co/Transluce/llama_8b_explainer) and `Transluce/llama_8b_simulator` on Hugging Face. Both model cards are empty.
- **Data.** The descriptions are in a JavaScript app, [neurons.transluce.org](https://neurons.transluce.org/). We found no dataset download. The report says that the authors plan to release the dataset.
- **Disclosures.** The explainer is GPT-4o-mini (`gpt-4o-mini-2024-07-18`), fine-tuned by the authors. The simulator is Llama-3.1-8B-Instruct, fine-tuned by the authors. The page states no funding. Transluce is a nonprofit.

**Mismatch.** The report's reference to Bills et al. (2023) reads "Advances in AI. *Journal of AI Research*, 123–145". That is not the real citation, which is OpenAI's 2023 post "Language models can explain neurons in language models".

**Status.** Planned. #13607 would score these descriptions against the registry, as the Neuronpedia baselines do. It waits on #3359, which adds Llama-3.1-8B-Instruct units to the registry.

**Read.** On 2026-12-16 a `web-fetch` subagent read the report for this page's author, a model (Claude Opus 5.5). The fetch tool gave only a summary, so the subagent read the page's HTML with its tags stripped. That gave the source's own text for every section, the appendix and the references. It did not see the figures, two collapsed prompt templates, or the contents of the description database. It read the code repository's README only as a summary.

## Summary

**Claim.** A fine-tuned, cheap explainer and a fine-tuned simulator can describe every MLP neuron of an 8B model for about $0.046 a neuron. On a simulator score, these descriptions beat a human expert's.

**Method.**

- **Model and units.** Llama-3.1-8B-Instruct: 14,336 neurons in each of 32 layers, 458,752 in all. Each neuron has two descriptions, one for its most positive exemplars and one for its most negative.
- **Data.** All of LMSYS-Chat-1M and 10B tokens of FineWeb, in 95-token pieces. The data splits into train, validation and test sets of equal size.
- **Exemplars.** The explainer sees 10 to 20 top-activating excerpts from the train set, with the active tokens marked inline. The held-out set is the top 20 excerpts from the validation set plus 5 random excerpts, "to penalize broad descriptions".
- **Score.** A simulator predicts each token's activation from the description. The score is the Pearson correlation between predicted and real activations, pooled over every token of the held-out set, as in Bills et al. (2023).
- **Pipeline.** The explainer samples k descriptions, and the one with the best score is kept (best-of-k). The authors distil best-of-50 output into GPT-4o-mini, and then into Llama-3.1-8B-Instruct. The database holds best-of-25 descriptions from the distilled GPT-4o-mini.
- **Baselines.** GPT-4o-mini without fine-tuning, Bills et al.'s (token, activation) prompt format, more few-shot examples, chain-of-thought prompting, and one human expert.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Automated against human descriptions, 100 test-set neurons, fine-tuned simulator | 0.61 against 0.55, paired t-test p = 4e−9. Automated is better on 75 of 100 |
| The same, with Llama-3.1-70B-Instruct as a simulator without fine-tuning | 0.38 against 0.34, p = 0.02. Automated is better on 65 of 100 |
| The human expert | One author, who could run the simulator on the validation set, and wrote 3.01 descriptions a neuron |
| Cost of the database | $15,951.40 of API calls and $5,174 of simulation. That is "approximately $0.046" a neuron |
| Best-of-k scaling | A power law in k. Without fine-tuning, GPT-4o-mini needs 150 samples to match 50 from the distilled explainer |
| Score by layer | The mean falls from layer 1 to layer 11 and rises after that. Layers 14–18 and 30–31 are bimodal |
| Validation against test score, 100 neurons | They "differ by only 0.04 on average" |

## Where the claims go beyond the evidence

- **The score is chosen and reported on one set.** Best-of-k picks the description with the best validation score. All results except the human comparison are on that validation set. The authors say this "may bias some of our absolute scores upward by a small factor". On 100 neurons, they find that the validation and test scores differ by 0.04 on average.
- **The simulator learned from similar descriptions.** The fine-tuned simulator trained on descriptions from an explainer like the one under test, in the same format. The authors say so, and repeat the human comparison with a simulator without fine-tuning. There the gap is 0.04, with p = 0.02.
- **One human, who is an author.** The human baseline is one expert, picked from four, on 100 neurons. That person tuned descriptions against the same simulator.
- **No null.** There is no random-description or random-neuron baseline. The 5 random excerpts in the held-out set are the only control for broad descriptions.
- **Correlation, not specificity.** No test is written to break a description, and nothing intervenes on a neuron. The authors themselves say that applications such as steering need "a precision-based scoring metric", which the report does not use.
- **Top exemplars only.** The descriptions cover only the top activations. The authors list this as a limit, with tokenisation and a simulator that "can learn uninterpretable patterns".
- **Few statistics.** The text gives two paired t-tests and no seeds or intervals. We could not see whether the figures have error bars.
- **Release incomplete.** At the time of reading, the dataset had no download and the simulator's training code was "planned".

## Use in this repo

- **A pole matches one Transluce description.** The report describes each sign of a SwiGLU neuron apart, as the registry does with its positive and negative poles. Llama-3.1-8B-Instruct is in `signed_models` in `pyproject.toml`, so the registry can hold signed records of it. It has none yet.
- **We already run this kind of baseline.** [`neuronpedia-baseline.md`](../analyses/neuronpedia-baseline.md) scores Neuronpedia's machine-written descriptions on the agent's held-out windows. Detection is 0.74 for Neuronpedia against 0.78 for the agent, on 36 experiments, sign test p = 0.12. [`neuronpedia-review.md`](../analyses/neuronpedia-review.md) puts the same descriptions through adversarial review. They pass every probe gate on 11 of 36 latents, against 35 of 36 for the agent. #13607 runs both on Transluce's descriptions, once #3359 adds the model.
- **Our selection is apart from our score.** The proposer writes 3 to 5 drafts (`openinterpretability/core/runtime/self_check.py`, #9211). Jev ranks them on held-in scan windows (`openinterpretability/scans/measure_simulate.py`, #9220), and that rank never enters a verdict. The verdict and the stored scores come from held-out windows and the reviewer's probes. So the bias that the authors concede, best-of-k on the reported set, does not reach the registry's numbers.
- **A correlation score does not test what a description excludes.** Our reading: the report's score rewards a description that tracks the top excerpts, and 5 random excerpts penalise only gross breadth. The registry's reviewer writes hard negatives after it sees the explanation, which tests specificity directly. The Neuronpedia review shows the gap that this can open.
- **Our simulator predicts tokens too.** `openinterpretability/coverage_simulation.py` (#3487) has the `explanation-judge` subagent predict a value from 1 to 10 at each token, close to the report's 0 to 10 scale. We use the prediction for causal coverage, not as an explanation's score, and the simulator has no fine-tuning.
- **Related pages.** [`neuron-basis-circuits.md`](neuron-basis-circuits.md) uses these descriptions and finds them "often not specific". [`output-centric-descriptions.md`](output-centric-descriptions.md) uses Transluce's pipeline for its Llama MLP set. [`evaluating-neuron-explanations.md`](evaluating-neuron-explanations.md) and [`beyond-top-activations.md`](beyond-top-activations.md) review why scores on top activations alone mislead.
- **No question for the maintainer.**
