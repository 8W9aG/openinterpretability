# The race for LLM “cognitive core”

**Citation.** Andrej Karpathy (@karpathy), [X post](https://x.com/karpathy/status/1938626382248149433), 27 June 2025. We use the opening words as the title. The post lists no affiliation, funding, research tools, code or data.

**Status.** Not applicable. The proposal divides work between a local model and its tools. It gives no test for the role of a neuron.

**Read.** On 28 December 2026 a research agent found the text in [Ethan B. Holland’s 4 July digest](https://ethanbholland.com/2025/07/04/publishing-ai-news-week-ending-07-04-2025/). We read the opening, all six features, both examples and the closing analogy there. We used no summary. We could not check the transcription or later edits on X.

## Summary

**Claim.** Karpathy wants a model that runs continuously on a personal computer. He would trade some factual recall for the ability to solve problems with tools.

**Method.** The proposal gives the user separate controls for model capacity and reasoning effort. The model would accept and produce text, images and audio. Local low-rank updates (LoRA) would let it adapt to the user. When online, it could ask a cloud service to solve or check part of a task.

**Design target.** The post reports no experiment.

| Setting | Target |
| --- | --- |
| Local model | A few billion parameters |

The model might recognize William the Conqueror and look up when his reign ended. It could also compute a hash on demand. Karpathy expects quick responses, private access to local data and continued use offline. He acknowledges limits on knowledge and on the hardest problems.

## Where the claims go beyond the evidence

**The two examples need different resources.** A local program can compute the hash offline. The date lookup needs a source that contains the answer. The post gives no comparison of speed or accuracy with and without access to such a source.

**Recognition still takes knowledge.** To ask for the right date, the model must identify the ruler and the event. Karpathy explicitly retains name recognition. His example leaves open whether the same neurons help recognize the name and recall the date.

## Use in this repo

**Count components separately from parameters.** Our [reasoning study](../../papers/reasoning-core/README.md) took the top 50 components per prompt. In GPT-2 small, 24 reasoning prompts used 444 distinct components and 24 factual prompts used 381. Reasoning drew on more distinct components in all four models. A small local model could still use different circuits for different tasks.

**Check what replaces recall.** The [Cale experiments](cale-reasoning-core.md) report a run with no trivia leaks and no clean abstentions across 13 prompts. A wrong answer can meet the first criterion. Karpathy’s example requires a further step. The model must seek and use the missing fact. Loss of recall alone gives us no reason to label a surviving neuron a reasoning unit.
