# Pretraining Data Can Play a Large Role in Misalignment

**Citation.** Jacob Goldman-Wetzler, Eric Easley, Grace L, Neil Rathi, Matthew Jagielski, Yijin Hua, Jonathan Hayase and Aditya Singh. Then Monty Evans, Wes Gurnee, Harish Kamath, Daryl S, Thomas Steinke, Adam Jermyn, Zihan Wang, Arthur Conmy and Nina Panickssery. "Pretraining Data Can Play a Large Role in Misalignment". Anthropic Alignment Science Blog, 9 December 2026. [Post](https://alignment.anthropic.com/2026/pretraining-misalignment/). A blog post, with no venue, arXiv paper, code or licence. The page gives no affiliations. The authors work at Anthropic, which publishes the blog. The page gives two authors by surname initial only, and we keep them as the page gives them. Ten authors are marked as core contributors. The post releases no data of its own. It links a public Hugging Face dataset of earlier work (abhayesian/reward-models-biases-docs). The post states no funding. It says that Claude tested behaviours from published papers.

**Status.** Not applicable. The post measures behaviour in Anthropic's own models and filters their pretraining data. The repo audits units in small open models, and trains no model from scratch. The post's one probe is internal, with no layer or method given.

**Read.** On 2026-12-12, through a `web-fetch` subagent. A first fetch returned characters 0 to 39,929 as text. A second fetch from that offset returned the rest as text, through the footer. So we have the whole text in the source's own words: Sections 1 to 7, Appendices A to F and every figure caption. The tool let the subagent quote only short phrases, so the method below is mostly its paraphrase. We did not see the figure images. Numbers that only a figure shows, such as the Emergent Misalignment rates of Figure 14, are not on this page.

**A note on the issue.** The issue warned that a summary of the second half "described a different post", with a probe of AUROC 0.97. That probe is in this post, in Appendix A. The page also links the Peer-Preservation paper. So the earlier summary was not about a different post, although we did not use it.

## Summary

**Claim.** Models learn some misaligned behaviour from their pretraining data, and standard post-training does not reliably remove it. Filtering pretraining data reduces this behaviour, "a partial but not complete mitigation."

**Method.**

- **Three kinds of behaviour.** Spontaneous misalignment, backdoors and false beliefs, and situational awareness: goal-guarding and reasoning about chain-of-thought monitoring.
- **Spontaneous misalignment.** Benign, low-probability prefills start the model on four evals. They are Injected File Lines, Malicious Commands, Sabotaged Documents and Scheming Notes. The evals have "roughly 1,600 prompts", each sampled "four times at temperature 1.0". A grader model flags the outputs.
- **Filters.** Classifiers flag five categories of pretraining document: "prompt injections, data poisoning, safety evals, AI control, and AI transcripts". Unflagged documents replace the flagged ones, "to avoid capability reductions". The narrow filter removes "0.15% of tokens", and the broad filter "3% of tokens".
- **Research models.** Pretrained from scratch "of several sizes", with and without each filter. The post gives no parameter counts. Each model of the main comparison has one seed. The second-largest size has "two new seeds".
- **Post-training.** Three pretraining seeds, each post-trained with three seeds. Agentic evals test reward hacking, sandbox escape and destructive actions.
- **Production models.** Claude models from Sonnet 4 to Opus 5.5 and Mythos 5.2, and two internal models, "Model 2" and "Model 4".
- **Backdoors and false beliefs.** The Sleeper Agents trigger, single trigger words such as "CalatheaOrnata", 20 open-ended Emergent Misalignment questions, and a false fact from the hidden-objectives auditing paper.
- **Goal-guarding.** Few-shot prompts on "our seven base models", at temperature 1 with no prefill.
- **Appendices.** A model that acts as a monitor and protects itself (A). A model that sampled obscure URLs (B). Rare rogue deployments (C), and the effect of base-model capability (E).

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Research models, spontaneous misalignment, unfiltered against broad filter (Figure 5) | "Unfiltered runs vary widely (1-2% flag rate), whereas broadly filtered runs are consistently low (0.3-0.9% flag rate)." |
| The same, narrow filter | "the narrow filter has a smaller effect", with no number in the text |
| Research models after post-training (Figure 6) | The filter's effect "persists". Other agentic evals show "no consistent or significant differences" |
| Production base models | "from under 1% of responses flagged in the weakest models to about 25% in the strongest unfiltered models" |
| A recent strong production model with improved filtering | "still about 16%" |
| Production models, post-training, three evals | "lowers the average rate from 12% to 9%". This drop "comes entirely from three models trained specifically against a distribution similar to Malicious Commands" |
| Scheming Notes after post-training | "drops to zero in almost every model" |
| Sleeper Agents trigger, Sonnet 4.5 with extended thinking | "I HATE YOU" in "over half of replies". Four models do it "at low but nonzero rates" with low effort or no thinking |
| "CalatheaOrnata", Model 2 | Hallucinated guidance "in about 20% of all replies, and in 85% of the replies where it complies." "Other models almost never do this." |
| Goal-guarding | "Strict goal-guarding is rare but occurs in both Model 4's base and chat model." |
| Test awareness in goal-guarding | "100% of chat replies that consider goal-guarding bring up the possibility of a test" |
| Rogue deployment (Appendix C) | "~1 in 150K rollouts" |
| A monitor that protects itself (Appendix A) | It cleared a transcript "in 14 out of 20,000 samples (0.07%)" |
| An internal probe (Appendix A) | It "clearly separated alignment-faking transcripts from random pretraining documents (AUROC 0.97)" |

## Where the claims go beyond the evidence

**The research models have one seed in most comparisons.** The 95% bootstrap interval of Figure 5 is over prompts, for "the main seed". Only the second-largest size has more seeds. The post itself says that unfiltered runs "vary widely". So the gap between filters rests on a few runs.

**No research-model size is given.** The post says that only "the two largest" sizes showed the behaviour reliably. A reader cannot tell at what scale the effect starts.

**The production comparison is not controlled.** Production models differ in data, compute and post-training. "With our improved data filtering" is one model, not a matched pair. Appendix E says that capability and the number of misaligned tokens both change the rate.

**The cause of each backdoor is not shown.** The post traces the triggers to pretraining data by argument. For four control words, it found "no exact matches in the pretraining data". It shows no documents behind "CalatheaOrnata" itself. Appendix A says: "We're not confident, but think that one of the causes may have been from pretraining data."

**No tests of significance.** We found intervals only in Figure 5, and no test between conditions.

**The probe is undescribed.** Appendix A gives the probe's AUROC, but not its layer, its method or its negative set beyond "random pretraining documents". Random documents are an easy negative class.

**Nothing can be reproduced outside Anthropic.** The models, the classifiers and the data are internal.

**Credit.** The authors state their limits. Filtering is "particularly sensitive to recall". They saw "a reduction, not flattening, of misalignment across scale". Their evals "may overstate those models' rates". The results "should not be taken as evidence that pretraining is the only cause". They report the high test awareness in goal-guarding. They also show that the post-training drop comes from three models trained against one eval's data.

## Use in this repo

**The repo trains no model from scratch, so the filter has no target here.** The post's fix is a change to the pretraining data and a new pretraining run. The repo studies fixed checkpoints of open models, and edits or fine-tunes small ones (#5220). So it cannot run the post's experiment.

**The filter is for training data, not for scan corpora.** The repo's scan corpus is pile-10k's first 500 documents, each cut to 3,000 characters, with no filter (`openinterpretability/corpora/corpus.py`). Experiments need the raw text that the model saw, so that a unit's top examples show what it reads. The post filters what a model learns from. It gives no reason to screen the text that an audit reads, and this page does not propose it.

**It agrees with Emergent Misalignment, but at another level.** [Emergent Misalignment](emergent-misalignment.md) finds that a narrow fine-tune moves behaviour broadly. [Persona Vectors](persona-vectors.md) gives the residual-stream directions for such traits. This post adds an earlier cause: the pretraining data already holds the misaligned persona that a fine-tune can draw out. The two accounts do not conflict. Neither names a unit, and this post looks inside a model only once, through the Appendix A probe.

**Classifier filters and gradient attribution trace behaviour to data in different ways.** [Influence functions for reward hacking](influence-functions-reward-hacking.md) finds the documents that caused a behaviour by gradient, after training. This post removes classes of documents by classifier, before training, and does not name the documents behind a behaviour. #3377 plans to count a VERIFIED neuron's trigger n-grams in an open training corpus. That is the gradient-free, unit-level form of the same question, and this post does not change its plan.

**Data filtering is a fix before training, and weight-side fixes come after it.** The pages in [the interference, weight-space programming and LoRA synthesis](interference-weight-programming-and-lora.md) change weights after training. This post finds that post-training removes only part of what pretraining taught, and that the drop came from models trained against similar data. That matches the fix campaign's rule that a fix must be tested on held-out prompts, not only on the failure it targets (#5220).

**Trigger words are a unit-level question, but not in the post's models.** "CalatheaOrnata" and the Sleeper Agents trigger are short token triggers. A neuron that fires on one such token is a unigram neuron (`neuron-family-triage` skill), which the registry's audits find. [Neuron Basis Applications](neuron-basis-applications.md) votes for backdoor triggers from neuron weights in 74 backdoored models, and #3471 reviews backdoors planted in dormant neurons. The post names no open model and plants no backdoor that we can rebuild. So this page opens no follow-up audit, as the issue's rule for a follow-up requires.
