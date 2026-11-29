# How Do Models Lose Weight Without Crying? (Chantless)

**Citation.** "How do models lose weight without crying?", a [research post](https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/) by Deus Experiments, on its project Chantless. **The post has no byline, no date and no licence.** The code is at [DeusExperiments/chantless](https://github.com/DeusExperiments/chantless), under Apache-2.0, though its licence file keeps the template line "Copyright [yyyy] [name of copyright owner]". Every commit that we saw, from 30 October to 27 November 2026, is by the GitHub login `tokenbender`. Those from 30 October to 5 November are shared with the `claude` account. The masks are on Hugging Face at [TokenBender/Chantless](https://huggingface.co/TokenBender/Chantless). There the masks are Apache-2.0, but the two detector models carry non-commercial terms (CC BY-NC-SA 4.0). The post cites "Honey, I Shrunk the Circuits!" and "PRISM" by Abhishek Mishra as related work, but it doesn't say that he wrote this post. So this page credits the post to Deus Experiments. It is self-published, with no peer review. It states no funding and no use of tools.

**Status.** Planned. The fix plan (#5220) compares fixes made at the grain of native neurons, and this method silences single gated-MLP neurons chosen from mistakes. No code, skill or protocol here depends on the post. The maintainer designs the fix campaign, so this page reports evidence only.

**Read.** On 2026-11-29 two `web-fetch` subagents read the sources for this page's author, a model (Claude Opus 5.5). One read the whole post, in two fetches, in the source's own text, including its tables and 49 references. The other read the GitHub README, the licence, the commit history and the Hugging Face card in their own text. We saw only the figures' captions and alt text. We didn't read the repository's code, its design notes, or the receipts on Hugging Face. Quotes were capped at 125 characters.

## Summary

**Claim.** A frozen open-weights model can become a task specialist with no training of float weights, in two stages. The first stage cuts the model to a small file. The second learns from up to 25 of the specialist's mistakes which late-layer neurons to switch off. In the post's words: "Instead, we decide which small set of late-layer neurons we can switch off." Switching adds no bytes to the model file.

**Method.**

- **Stage 1, the cut.** The method runs task queries through the frozen model. It then searches for a "Chantless mask": precision per group of weights, dropped groups, narrower MLP widths, fewer MoE experts and a trimmed vocabulary. The mask is built into a GGUF file with llama.cpp.
  - *Search.* Either a greedy search that tests each cut toward a size target, or a one-shot plan from single-block measurements.
  - *Objective.* For generation, KL divergence to the frozen model, or the loss on its successful answers. For classifiers, the loss of partial AUC.
  - *Data.* Separate search, select, calibration and exam splits, with each task family in one split.
  - *Score.* Generative results are "teacher-match": the share of the exam items that the BF16 model answered right and that the cut model still answers right.
- **Stage 2, the switch.** It learns binary on/off gates on the rows of the last 6 to 10 FFN layers, with a straight-through estimator. A switched row is zeroed in `ffn_up` and `ffn_gate`, which silences one gated-MLP neuron. One experiment on Gemma instead zeroes down-projection columns.
  - A KL penalty on replay prompts and A-GEM's gradient projection limit drift.
  - A switch is kept only if it beats four controls on the held-out mistakes: base, empty, flipped labels and shuffled labels.
  - The post doesn't say how the 25 mistakes are sampled, or give any rule for which rows the gates pick.
- **Models.** Inkling-2-Mini, a 26.4B looped MoE. Gemma 4 E2B. Qwen3-4B. Qwen3.5-4B. Qwen3.5-0.8B, fine-tuned as an AI-text detector. Two masks for Qwen3.8-27B are imported, not made by the pipeline.
- **Benchmarks.** ClsBench (Yelp Polarity), BFCL v3 subsets, DeepMath-103K, Terminal-Bench 2.1, and AI-text detection on WildOutlines, Beemo and TextSight.
- **Baselines.** Uniform quantization (IQ1_S, Q2_K, Q3_K), which the post calls "reference points rather than strictly byte-matched". Also small detectors trained on far less data (ModernBERT-base, LFM2.5-230M).

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Cut only, teacher-match | Gemma 4 E2B, ClsBench, 928.7 MB (Table 2) | 99.21% (2,919 of the 3,000 that the source answered right), +49.78 points against IQ1_S |
| Cut only, teacher-match | Gemma 4 E2B, BFCL, 1.95 GB | 97.13% of 418, +44.02 against Q2_K |
| Cut only, teacher-match | Qwen3.5-4B, BFCL, 2.19 GB | 92.39%, a tie with Q3_K at 1.82 GB |
| Cut only | Inkling-2-Mini, ClsBench, 4.17 GiB (8.58% of BF16) | Recall 590 of 600 at 5.33% FPR, against 595 for BF16 |
| Switch, Inkling-2-Mini | ClsBench, 424 of 6,144 late rows off | Exam recall 98.33% → 98.67%. Validation 96.71% → 95.89%. Unseen mistakes fixed 10 of 60, against 4, 4, 3 and 8 for the controls |
| Switch, retention of earlier right answers | Table 3, BFCL | Gemma 4 E2B 99.21% → 83.33%. Qwen3-4B 95.58% → 87.29%. Qwen3.5-4B 93.96% → 83.22% |
| Switch, mistakes fixed | Qwen3.5-4B, ClsBench | 33 of 60. The shuffled-label control fixes 20 |
| Switch, rejected | Inkling-2-Mini, BFCL | 6 of 46. "Blocked by Flipped control" |
| Switch, Gemma AI-text | Beemo | Fixed 241 of 1,528 mistakes and broke 151 of 2,949 right answers. Flipped labels: fixed 36, broke 40 |
| Imported mask | Qwen3.8-27B, Terminal-Bench 2.1, 19.60 GB | 77.8% pass@1 (277 of 356), against "74.7% for the full model" |

**Where the claims go beyond the evidence.**

- **One run per cell, no intervals.** No seed is given for any Chantless run, and the baselines are "single-seed". Several samples are small: 60 unseen mistakes per switch, 46 for the rejected one, and 96 DeepMath items. The post lists multi-seed intervals as future work.
- **The switches forget.** The section on switching is titled "Without Forgetting", but three of the six accepted switches lose 8 to 16 points of BFCL retention. The post names this itself: shared-row zeroing costs strict JSON tool calls "-8.3 to -15.9 pp". The replay penalty and A-GEM guard outputs on replay prompts, and they don't keep these skills.
- **The controls are close.** On Qwen3.5-4B ClsBench the shuffled-label control fixes 20 of 60 mistakes, against 33 for the real labels. No control silences the same number of random rows.
- **Baselines that don't match.** The uniform quantizations aren't matched in size. The detector baselines are trained on 14,991 documents, against 842,301 for the Qwen source. The post says both things. The headline 74.7% for the full Qwen3.8-27B appears in no table.
- **Inconsistencies.**
  - Inkling's FPR is "1%" in Table 1, 5.33% in Table 2 and 5% in the text.
  - The switch zeroes up and gate rows in one place and down-projection columns in another.
  - A "Stage 3" is named but never defined.
  - The post calls the mask "a tiny kilobyte file". Only the mask JSON is that small: the built models are 200 MB to 19.6 GB.
- **What the silenced neurons do is not studied.** The post lists "understanding what the 424 switched rows actually compute" as future work.

## Use in this repo

- **A fix at the neuron grain, chosen with no explanation.** The switch picks rows by a gradient on binary gates, from 25 mistakes, and it reads no unit. So it is evidence about where an output-driven fix lands, like the gradient edit in `bias-in-disguise.md`. It is not a fix guided by an explanation, which is what `fixing-models.md` asks about. The registry could say which of the silenced rows are VERIFIED poles, and what their explanations claim. But the post's models are not ones that the registry has studied.
- **Guarding outputs didn't keep other skills.** A-GEM (`gradient-episodic-memory.md`) and a replay KL constrain outputs on remembered prompts. Here they still let BFCL retention fall by up to 15.88 points. That matches what the interference reviews conclude: a kept output need not keep other skills, and a kept skill need not keep a unit. The Gemma Beemo switch fixed 241 mistakes and broke 151 right answers. That is a measure of interference, but on outputs, not units.
- **Cutting weights and units.** The cut is quantization and pruning chosen per task. Here, `papers/pruning-keep/` zeroes the smallest input weights of 127 Pythia-70m poles with passing explanations. At 90% pruned, 63 still keep, against 17 under random pruning of the same count. `papers/nf4-keep/` rounds every linear weight of Qwen2.5-0.5B to 4-bit NF4, and 281 of 362 explanations keep (77.6%). Ten random changes with the same error norm keep 277 to 299. So a uniform cut keeps most explanations, and a magnitude cut beats a random one by far. A task-chosen cut like this one is untested here. It might keep the poles that the task uses and lose the rest.
- **A random-row control is missing.** The repo's keep tests set every change against a random change of the same size (`papers/random-change-keep/`, `papers/pruning-keep/`). The post's controls change the labels, not the rows. Silencing 424 random late rows would show how much of the fix comes from which rows the gates pick.
- **Related pages.** `packnet.md` prunes and freezes weights per task, and the post cites it with Piggyback for its binary masks. `pruning-failure-modes.md` reviews how pruning fails. `weight-space-micromachines.md` adds weights beside a frozen model instead of switching its neurons off.
