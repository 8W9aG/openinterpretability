# Natural Language Autoencoders (Anthropic, 2026)

**Citation.** Kit Fraser-Taliente, Subhash Kantamneni and Euan Ong (equal contribution, alphabetical), Dan Mossing, Christina Lu, Paul C. Bogdan, Emmanuel Ameisen and James Chen. Then Dzmitry Kishylau, Adam Pearce, Julius Tarng, Alex Wu, Jeff Wu, Yang Zhang and Daniel M. Ziegler. Then Evan Hubinger, Joshua Batson, Jack Lindsey, Samuel Zimmerman and Samuel Marks. All are at Anthropic. "Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations". Transformer Circuits Thread, published 7 May 2026. [Paper](https://transformer-circuits.pub/2026/nla/index.html) and [blog post](https://www.anthropic.com/research/natural-language-autoencoders). The venue is an Anthropic web publication without peer review. [Code](https://github.com/kitft/natural_language_autoencoders) is released. Trained NLAs for four open models are on Hugging Face and on [Neuronpedia](https://www.neuronpedia.org/nla). The acknowledgements name the Anthropic Fellows Program, in which Fraser-Taliente first made the method. The warm-start summaries came from Claude Opus 4.5, and from Claude Sonnet 4.6 for the open models.

**Status.** Planned. #8917 trains an NLA for Qwen2.5-0.5B and scores its readings of each unit as a blind proposer baseline, against a random-direction null. No released NLA is for a model in our registry.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent read the blog post in full and the paper up to the *Language Switching* case study. The rest came back truncated. We then downloaded the paper's HTML, removed the markup and read the source's own words. We read the abstract, the introduction, related work, the method and *Reasoning about Rewards*. We read all of *Evaluating NLAs during training*, and the sections on evaluation awareness, auditing and activation oracles. We read *Discussion and Limitations*, *Future Work*, and the appendices on citation, acknowledgements, the alpha scale and the open-model NLAs. We did not read the other case studies in full, or the other appendices. We did not see the figures, so numbers that are only in figures are not here. The blog post's numbers come from the subagent's verbatim reading of the post.

## Summary

**Claim.** Two copies of a language model, trained together to reconstruct an activation through a text bottleneck, write readable explanations of that activation. The explanations grow more informative with training, and they help audit a model.

**Method.**

- **The autoencoder.** The activation verbalizer (AV) is a copy of the target model. It gets a fixed prompt, and a scaled residual activation takes the place of one token's embedding. It writes an explanation z at temperature 1. The activation reconstructor (AR) is the target model cut at layer l. A learned affine map reads its final-token activation as the reconstruction.
- **Objective.** The squared error between the activation and the AR's reconstruction of z. Activations are scaled to unit norm. The metric is the fraction of variance explained (FVE), where 0 means predicting the mean activation.
- **Training.** First a supervised warm start: Claude writes summaries of truncated text, and the AV and AR learn (activation, summary) and (summary, activation). Then each step takes one regression step for the AR and one RL step for the AV, with reward −log of the error. A KL penalty toward the warm-start AV keeps the text fluent. The open models use GRPO with groups of 8.
- **Targets.** Claude Haiku 3.5, Haiku 4.5 and Opus 4.6, at a layer two-thirds of the way through. The released open-model NLAs are for Qwen-2.5-7B, Gemma-3-12B, Gemma-3-27B and Llama-3.3-70B.
- **Evaluations.** Five prediction tasks with known answers, graded by Claude. Behavioural checks: meaning-preserving rewrites of z test for steganography. Others measure agreement with SAE features, writing quality and false claims about the context. Evaluation awareness under three manipulations. An auditing game against the Marks et al. model organism, with SAE and data-search baselines. NLA checkpoints as starts for activation oracles, against a PastLens baseline.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| FVE after the warm start | "around 0.3–0.4" |
| FVE of the NLAs in the paper | "0.6–0.8", growing "roughly linearly in log(training steps)" |
| Classification task, Opus 4.6 NLA, over training | 83% → 86% |
| Gemma-3-27B, AR warm start | Normalized MSE ≈0.42 (FVE 0.58), against 1.0 for a shuffled-pair control |
| Gemma-3-27B, RL on two 8xH100 nodes | FVE 0.38 → 0.71 in about 1.5 days, ≈0.75 by step 3,000 (one week), "approximately $1500–$5000 of compute" |
| Warm-start data for the Gemma-3 models | 250,000 Claude Sonnet 4.6 calls for each of the AV and AR datasets, about 2,000 input tokens each |
| Grader of evaluation awareness | 97% agreement with two authors on 186 hand-graded explanations |
| Deployment control, Claude Code | 2 of 50 transcripts (4%) flagged as aware. Both were about designing evaluations |
| 16 evaluations, Opus 4.6 | NLA-measured awareness above 5% on 10, of which 7 have 0% verbalized awareness |
| Steering toward or against evaluation awareness, ±0.1, six evaluations | NLA-measured awareness rises or falls on all six |
| Realism edits, eleven evaluations | NLA-measured awareness equal or lower on all eleven. "Several of the differences are within noise" |
| Rhyme steering from an edited explanation | "only successful roughly 50% of the time" |
| Auditing game (blog post) | NLA auditor wins "between 12% and 15% of the time", against "less than 3%" without NLAs |
| Evaluation awareness (blog post) | 16% on a destructive-coding test, 26% of SWE-bench Verified problems, "less than 1%" of opted-in claude.ai traffic |
| Activation oracles from AV checkpoints | Scores shift "±10%" when the question is reworded |

## Where the claims go beyond the evidence

- **The open-model NLAs have no evaluation of their explanations.** Every quantitative evaluation is on the three Claude models. For the open models the paper reports only FVE and training curves. So the claim that explanations grow informative is not shown for the NLAs that anyone outside Anthropic can run.
- **Reconstruction is the only null for the content.** FVE is measured against the mean activation, and the warm starts against shuffled pairs. Nothing tests whether a decoded claim is specific to its activation, for example by decoding a random or a different activation. The authors note that an LLM given the full input "would likely attain a high score on all of these tasks". So the tasks compare NLAs only with each other.
- **No intervals over seeds.** The authors say the three NLAs "should be read as independent demonstrations rather than a controlled comparison". The evaluation-awareness noise floor rests on 50 Claude Code transcripts. The figures show standard errors in some places, but the text gives no intervals.
- **A judge measures confabulation.** Haiku 4.5 extracts and judges each claim, and the authors say it "makes miscategorizations some of the time". The study covers only claims about the input text, which the authors also state. Claims about the model's processing, which matter most in audits, stay unchecked.
- **The auditing grader changed in the NLA's favour.** The authors extended the Bricken et al. grader because it "under-credited reports that established this awareness through model internals". They calibrated it on 22 reports, then froze it. The change is reasonable, but it was made after seeing reports, and it credits the kind of evidence that NLAs give. The game has one model organism and one auditor model.
- **Awareness is directional, not calibrated.** The authors say this themselves: "an NLA-measured awareness of 20% does not mean the model believes it is in an evaluation 20% of the time". They also call the any-of-50-tokens rule "arbitrary".
- **The warm start seeds the content.** The authors call it "inelegant": Claude's summaries of the text, not of the activation, start every NLA. They reuse the same data across models and layers.

## Use in this repo

- **No released NLA fits our models.** Our registry explores Qwen2.5-0.5B, Qwen2.5-1.5B, GPT-2 and Pythia-70m, and signs Llama-3.1-8B-Instruct (`pyproject.toml`). The released NLAs are for Qwen-2.5-7B, two Gemma-3 models and Llama-3.3-70B. No new model joins until every configured model reaches `coverage_target`. So the released NLAs can't be used here now. #3369 waits for the same reason for activation oracles.
- **Training one for Qwen2.5-0.5B is possible, but the data costs.** The code is released, and a 0.5B AV and AR need far less GPU time than the 27B run. The large cost is the warm-start data: 250,000 Claude calls per dataset at the paper's scale. The paper reused data "across models with compatible tokenizers". Qwen2.5-0.5B shares the Qwen-2.5-7B tokenizer, but we did not check whether that data is released. #8917 records this and asks before any spend.
- **An NLA reads a residual activation, not a unit.** Our explanations are of one neuron pole or head. Two readings fit: the AV on a pole's scaled `w_out`, as the Patchscope reads it (`openinterpretability/core/analysis/patchscope.py`), or on the residual at the pole's top-activating tokens. A single direction is outside the AV's training distribution, which #3369 also flags for oracles. The paper's alpha heuristic, the 75th-percentile activation norm at the layer, gives the scale to test.
- **The null to check decodings against.** The repo's Patchscope already injects a random direction (`control_seed`). An NLA baseline needs the same: decode random directions of matched norm, and residuals at random tokens. Then score the readings on each record's held-out windows, as `docs/analyses/patchscope-baseline.md` does. There, the Patchscope rule scored at chance: detection 0.51 and fuzzing 0.52 against the agent's 0.60 and 0.62, on 44 Qwen2.5-0.5B experiments. #8917 asks whether an NLA does better.
- **Cheap per-claim checks carry over.** The paper's heuristics are claims that recur across tokens, and claims whose removal hurts reconstruction. Our reviewer's probes test each claim of an explanation against measured activations, which is a stronger check than either. So an NLA reading would be evidence for a hypothesis, never a verdict.
- **The lenses stay.** The Jacobian lens (`openinterpretability/harness/readouts/jlens.py`) projects a pole's output direction onto the vocabulary in a few forward passes. An NLA writes about 150 to 500 tokens per activation. The two answer different questions: what tokens a pole promotes, and what a whole residual state means.
- **Question for the maintainer.** Should an NLA reading go to the proposer as evidence, or only be scored as a blind baseline? Today the Patchscope reading reaches neither the proposer nor the reviewer (`docs/PROTOCOL.md` §4). Showing an NLA reading to the proposer changes what evidence the proposer gets. It doesn't change the decision rule, so it needs no `PROTOCOL_VERSION` bump. #8917 keeps it blind until the maintainer decides.
