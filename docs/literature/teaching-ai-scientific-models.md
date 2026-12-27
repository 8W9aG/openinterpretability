# Teaching AI to build scientific models

**Citation.** Jakob Macke, Daniel Gedon and Stefan Wahl (ELLIS Institute Tübingen and University of Tübingen). "Teaching AI to build scientific models". [Anthropic research post](https://www.anthropic.com/research/teaching-ai-to-build-scientific-models), 6 November 2026. It is a guest post on Anthropic's site, with no peer review and no venue. The post calls the authors grantees of Anthropic's AI for Science program, which funds their work. It reports no experiments of its own, and it names no model or tool that the authors used. It links three papers that hold the experiments:

- Wahl, Schenk, Farnoud, Macke and Gedon, "A Probabilistic Framework for LLM-Based Model Discovery", ICML 2026, PMLR 306. Code: [github.com/mackelab/ModelSMC](https://github.com/mackelab/ModelSMC).
- Mishra-Sharma, "Program Synthesis for Simulation-Based Inference", [arXiv:2607.17540](https://arxiv.org/abs/2607.17540). The author is also at Anthropic, and the paper uses Claude Opus 4.6 to propose programs.
- Murphy, "Model Discovery Agent", [arXiv:2608.09696](https://arxiv.org/abs/2608.09696).

This page reviews the post. The three papers get only a short note here, and each could get its own page.

**Status.** Not applicable. The post is an essay about agents that build mechanistic simulators, and it looks inside no network. Its main proposal, a distribution of models in place of one fit, is close to the proposer's rival readings, which the repo already has (#3197).

**Read.** On 2026-12-03 a `web-fetch` subagent read the post for this page's author, a model (Claude Opus 5.5). It had the post's full text, footnotes and acknowledgements. It read the abstracts of the three papers, the ModelSMC README, and the first part of the Mishra-Sharma and Murphy HTML. The rest of those two papers came back only as a summary. It did not see the figures, the PDFs, the appendices or the post's other references. The tool allows only short verbatim quotes, so the post's text came back partly paraphrased.

## Summary

**Claim.** AI agents can now propose and fit mechanistic models, the simulators that take parameters in and give data out. They should return "a distribution of plausible models, rather than a single best fit". Of the three steps of modelling, interpretation is "the hardest to hand over to AI".

**Method.** The post is an argument, not a study. It splits modelling into three steps: building a model, constraining its parameters with data, and interpreting it. Its running example is Hodgkin and Huxley's model of the action potential. It describes how simulation-based inference constrains a simulator's parameters, and how an LLM can write and change simulator code. Then it argues for model discovery as inference over programs, as in the three linked papers.

**Findings, as the source reports them.** The post reports no results of its own. Its few numbers describe the methods:

| Setting | What the post says |
| --- | --- |
| Simulation-based inference on a model like Hodgkin-Huxley | The simulator may run "perhaps 100,000 times" |
| Where these systems are tested | "So far, these systems have mostly been tested on rediscovering models that scientists already know." |
| Problems with no known answer | "Evidence that they work on problems with no known answer is sparse." |

For context only, the subagent read one result in the Mishra-Sharma paper's own text. On a damped oscillator, the method finds a model with both damping and oscillation in 10 of 10 seeds. The page does not use the papers' other numbers, which came back only as a summary.

## Where the claims go beyond the evidence

- **The post states its main limit itself.** It says that these systems are tested mostly on known models, and that evidence on unknown ones is sparse. That is to its credit, and it is the main gap.
- **The case for distributions rests on examples, not a test.** The post gives no comparison of a distribution of models with a single best fit on one task. The linked papers compare methods, but the subagent could not check a head-to-head test of that point.
- **No null or random baseline in the post.** It does not say how often an LLM's proposals would fit the data by chance, or how a random program search compares. The subagent found no random-proposal baseline in the Mishra-Sharma paper's text either.
- **The case for interpretation rests on history.** The Hodgkin-Huxley story shows that an interpretation "only carried weight because of what they had ruled out". The post gives no method for an agent to rule things out, only proposals from other work to test understanding by predicted interventions.
- **The post's publisher funds the authors.** The post says so. It is a guest essay, and it does not claim to be neutral.

## Use in this repo

- **The issue's tag is wrong.** It names an entry in `docs/research-questions.md` on agents that build scientific models. No such entry exists. The nearest is question 2, how reliable one verdict is.
- **A neuron explanation is a small scientific model.** The proposer reads a unit's evidence and writes one hypothesis, and the reviewer tries to break it. That is the build-and-constrain loop of the post, applied to one unit. The post's simulators predict data from parameters. An explanation here predicts only which texts make a unit active.
- **The repo already keeps more than one model.** Since #3197 the proposer may write up to three rival readings beside its hypothesis (`core/analysis/rivals.py`, `docs/PROTOCOL.md`). Each reading is scored on the same probes. A rival beats the hypothesis on 504 of 1,941 records, 26% (`docs/analyses/rival-readings.md`). That is a small distribution of models, as the post asks. But the repo does not weight the readings by evidence, as an SMC sampler or a posterior would.
- **A distribution would not fix the rerun noise.** The post argues that a distribution says more than one best fit. Here, a rival's win on the first reading does not predict a different verdict on a rerun: 32% against 37%, Fisher's p = 0.76, 46 hypotheses (`rival-readings.md`). The noise sits in the probes where the readings disagree.
- **What an explanation rules out is what the protocol tests.** The post says an interpretation carries weight by what it excludes. The reviewer's hard negatives are that test, and `docs/analyses/null-calibration.md` checks it with false hypotheses. No swapped hypothesis was VERIFIED in 255 tries.
- **Understanding by intervention is already reported.** The post cites proposals to judge understanding by predicted interventions. The output effect of #3211 does this for a neuron pole: it predicts what the model writes when the unit is clamped high. It is reported, not gated (`docs/PROTOCOL.md`).
- **Question for the maintainer, not an issue.** Should the verdict ever weigh the rival readings, so that a unit's status is a distribution and not one hypothesis? That would change the decision rule and need a `PROTOCOL_VERSION` bump (§6). The rival-readings analysis gives no reason to do it now.
- **No follow-up issue.** The post gives no method that the repo lacks and could apply to neurons.
