# Attributing Steering Outcomes: How Concept Selection Changes Method Comparisons

**Citation.** Gomathy Venkata Krishnan (University of Southern California), Daniel Tabach (Georgia Institute of Technology) and Aaron Ren (University of Maryland, College Park). "Attributing Steering Outcomes: How Concept Selection Changes Method Comparisons". [arXiv:2612.09615](https://arxiv.org/abs/2612.09615) [cs.CL], version 1 of 6 December 2026, the only version. Venue: the paper says that the ATTRIB 2026 workshop at NeurIPS 2026 accepted it.

- **Code and data.** <https://github.com/gmath-cdr/nla_steering>, under Apache 2.0. On 2026-12-09 it held code and saved experiment files. We listed its files and did not run or check them.
- **Tools and funding.** The judges are gpt-4o-mini-2024-07-18, GPT-5.6 and Opus 5. The paper has no funding statement.

**Status.** Planned. It supports the prompting baseline of #5070. It also led to #10084, which reports a baseline of ours over randomly selected units and not only over units that our own method selected.

**Read.** On 2026-12-09, by this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent read the abstract page and the HTML of version 1. The author then extracted the PDF's text and checked the numbers on this page against it. We have the paper's own text for Sections 1 to 6, Appendices A to J and Tables 1 to 12. We did not look at Figures 1 to 5, only at their captions and the labels in the extracted text.

## Summary

**Claim.** A method's measured success can depend on which concepts the evaluation uses, and interpretability methods often select those concepts themselves. Steering with a Natural Language Autoencoder (NLA) leads the other activation methods on concepts that NLA selected. Its lead over DiffMean is smaller on random concepts, and DiffMean has the higher mean on ten concepts chosen in advance.

**Method.**

- **Models.** Qwen2.5-7B-Instruct at layer 20 and Gemma-3-12B-it at layer 32, with the released NLA checkpoints.
- **NLA steering.** A verbalizer describes the residual activation at the last prompt token. A script appends "The representation specifically concerns: {concept}." A reconstructor maps both texts back to vectors, and their difference is the direction. Each prompt gets its own direction.
- **Baselines.** DiffMean and contrastive activation addition (CAA) use 72 positive and 72 negative AxBench examples per concept. The directions have the same length and layer as NLA's. The paper also tests a sparse autoencoder (SAE) and LoReFT on the NLA-selected sets, and direct prompting. The controls are no steering and three random directions.
- **Strength.** Each concept's strength comes from separate prompts. It maximises concept words, except on the set chosen in advance, where it maximises the judge's score.
- **Measures.** The first is the percentage of responses with a word from the concept's list. The second is AxBench's judge score H, the harmonic mean of concept relevance, instruction relevance and fluency, from 0 to 2. An automated check flags responses on length, repetition and overlap with the unsteered response.

The concept sets all come from AxBench's Concept500:

| Set | How the concepts were selected | Did steering results select them? |
| --- | --- | --- |
| 14 on Qwen, 10 on Gemma | Three passes of NLA steering over all 500 concepts. A concept stays when NLA changes the output reliably, on several prompts, with readable text | Yes, NLA's |
| 10 chosen in advance | From labels and prompts: five lexical or domain concepts, and five abstract or stylistic ones. Frozen before any steering | No |
| Random 50 | Seed 20261012, from the 435 concepts outside 65 that earlier sets used. Same word lists and tuning rule as the first sets | No, but the pool leaves out the earlier sets |
| Matched search, Qwen only | Each method selects its top 20 from the same 100 concepts. The two sets share 8 | Yes, each method's own |

Selection and final evaluation use separate prompts.

**Findings, as the source reports them.** Percentages are responses with a concept word. Brackets are 95% intervals from a bootstrap over concepts, except in the judge rows, where the bootstrap is over concepts and prompts.

| Setting | NLA | DiffMean | NLA − DiffMean |
| --- | --- | --- | --- |
| Qwen, 14 NLA-selected (Table 4) | 44.2 [32.6, 55.4] | 17.4 [8.9, 26.3] | 26.8, no interval given |
| Gemma, 10 NLA-selected (Table 4) | 38.8 [28.7, 48.8] | 11.9 [1.2, 30.6] | Not given |
| Qwen, random 50 (Table 9) | 25.1 [18.5, 32.0] | 12.8 [8.3, 17.8] | +12.4 [6.1, 18.9] |
| Gemma, random 50 (Table 9) | 19.0 [13.9, 24.4] | 10.3 [6.1, 15.4] | +8.8 [2.1, 15.0] |
| Qwen, NLA's 20 of the matched search (Table 10) | 29.7 [22.5, 37.2] | 17.2 [8.4, 27.5] | +12.5 [0.3, 23.1] |
| Qwen, DiffMean's 20 of the matched search (Table 10) | 42.5 [31.3, 53.8] | 18.4 [10.3, 27.2] | +24.1 [9.4, 38.1] |
| Qwen, 10 in advance, words (§4.2, Table 8) | 22.5 | 26.3 | −3.8 [−31.3, 20.0] |
| Gemma, 10 in advance, words (§4.2, Table 8) | 13.8 | 32.5 | −18.8 [−47.5, 8.8] |
| Qwen, 10 in advance, judge H (§4.2, Table 7) | 0.315 | 0.497 | −0.183 [−0.514, 0.130], Holm p = .2614 |
| Gemma, 10 in advance, judge H (§4.2, Table 7) | 0.220 | 0.377 | −0.158 [−0.348, 0.025], Holm p = .1808 |

Other results:

| Setting | Result |
| --- | --- |
| Direct prompting, words (Tables 4 and 9) | 80.8 and 93.8 on the NLA-selected sets, 78.0 (Qwen) and 83.9 (Gemma) on the random 50 |
| Direct prompting, judge H on the 10 in advance (§4.2) | 0.916 on Qwen, 1.075 on Gemma |
| Quality pass rate, Qwen random 50 (Table 9) | Unsteered 96.9, DiffMean 94.6, NLA 83.0, prompting 78.1 |
| Factual accuracy, 0 to 2 (§4.1) | NLA is 0.54 below no steering, and a random direction is 0.04 below |
| Does each method gain on its own 20 concepts? (Appendix H) | The two gaps differ by 11.6 points, [−28.4, +5.3], against the idea of an own-set gain |
| DiffMean run through a copy of NLA's selection (Appendix I) | Approximate copy: 6 concepts, DiffMean 46.9 and NLA 36.5, difference 10.4 [−3.1, 24.0]. Strict copy: no concept passed |
| Whose description builds the direction (Appendix J) | The prompt's own 48.7, another prompt's 27.7, one fixed prompt's 31.3 |
| Direction geometry (Appendix C) | Cosine 0.716–0.807 between a prompt's direction and its concept's mean. The closest means of two different concepts have 0.866 |

## Where the claims go beyond the evidence

**The title says more than the tests isolate.** The lead falls from 26.8 to 12.4 points on Qwen when the concepts are random. The paper gives no interval for the 26.8, or for the fall of 14.4. The 26.8 lies outside the random set's interval [6.1, 18.9], but that does not test the difference. The two sets also have different sizes, 14 and 50.

**The ranking does not reverse in any clear result.** NLA leads on the random 50 on both models, and both intervals exclude zero. The order reverses only on the ten concepts in advance and in the six-concept run of Appendix I. Every interval there includes zero. So selection changes the size of the lead, and the paper does not show that it changes the winner. The authors say this: the results "leave room for either ordering".

**The set that reverses the order changes three things.** The ten concepts in advance differ in selection, in word lists and in the tuning objective. The authors state this. After retuning on words, Qwen's gap changes sign, from −3.8 to +3.8 points (Table 8). That tuning uses four responses per setting.

**The cleanest test finds no own-set gain.** The matched search holds word lists, tuning and prompts fixed. NLA's lead is larger on DiffMean's concepts than on its own. The interval is wide, and these sets skipped the three-pass confirmation. So the full procedure's effect stays untested with a matched design.

**The random set is not a sample of all 500 concepts.** Its pool leaves out 65 concepts from earlier sets. If those include NLA's best concepts, the random set understates NLA's mean over Concept500. The paper states the exclusion but not this direction.

**The word measure favours the NLA edit.** The edit contains the concept's label. The authors report that the directions point toward "the same words we score against". A high word rate can therefore come from vocabulary without the concept. The random 50 has no judge scores, so the fairest concept set has only this measure.

**Two descriptions of the baselines disagree.** Section 3 says that the fixed directions "apply across the prompt and during decoding". Appendix A says that one rule, at the last token position, serves NLA, CAA and DiffMean. The limitations repeat that the token positions differ.

**Some numbers do not match.** In Table 1, NLA's lifts do not follow from its own columns. On Qwen, 44.2 − 5.8 is 38.4, but the table has 38.8. On Gemma the two lifts, 27.2 and 25.4, look swapped. The same 14 concepts give NLA 44.2 in Table 4 and 48.7 in Appendix J, with no explanation.

**Prompting wins on effect, not on every measure.** It has the highest word rate everywhere and the highest judge score on the ten concepts in advance. On Qwen it passes the automated quality check less often than NLA: 78.1% against 83.0% on the random 50.

**Credit.** The authors test their own method's lead on concepts that it did not select, and report the smaller number in the abstract. They resample concepts, not only responses. They also report a selection run that returned no concept.

## Use in this repo

**The same selection effect can apply to the registry, and in one comparison it does.** The VERIFIED status is our version of the paper's three passes. A record is VERIFIED because the agent's explanation passed review. So a comparison of the agent with another explainer over VERIFIED records uses a set that the agent's success selected.

We measured this on the Neuron to Graph (N2G) baseline, from `docs/analyses/n2g-baseline.jsonl`. N2G is an explainer with no language model. The rows are held-out experiments on randomly selected units, and the metric is detection:

| Set | n | Agent | N2G | Agent − N2G | N2G's share of the agent's lead over chance |
| --- | --- | --- | --- | --- | --- |
| All randomly selected | 2,980 | 0.611 | 0.559 | 0.052 [0.044, 0.060] | 53% [48%, 59%] |
| The VERIFIED ones among them | 721 | 0.647 | 0.559 | 0.088 [0.076, 0.101] | 40% [33%, 46%] |

The intervals are 95% percentile intervals from 2,000 bootstrap resamples of units, seed 0. The gap is 0.036 [0.024, 0.048] larger on the VERIFIED set. N2G's score is the same on both sets, so the change comes from the agent's side. The order does not reverse, as in the paper's random set. For fuzzing the gap also grows, from 0.071 to 0.097, but N2G's share does not clearly change.

**The VERIFIED row still answers a question.** It says how far N2G is behind when the agent's explanation is good. It does not say how the two compare on a typical unit. `docs/PROTOCOL.md` §4 quotes the floor only from the VERIFIED set: 39% on detection and 19% on fuzzing. #10084 reports the randomly selected units first, with intervals.

**Most of our comparisons already guard against it.** `docs/PROTOCOL.md` §3 counts only randomly selected units towards registry-wide statistics. Its comparison with dictionary latents counts each unit once, by its first experiment. The explainer benchmark (`docs/benchmark.md`) takes random draws only, and a missing explanation scores 0.5. Each baseline page has a row for randomly selected units next to the VERIFIED row.

**The native-against-learned comparison shows the other form of the effect.** `papers/native-vs-learned/` draws both arms at random, so neither method selects its units. But only units that fire can be audited. Among those, 37 of 40 transcoder latents pass, against 20 of 40 positive poles (p = 4.3 × 10⁻⁵). Counting the 21 dead latents gives 37 of 61, and the gap is no longer significant (p = 0.31, `docs/analyses/transcoder-baseline.md`). The paper there reports both shares. This is the practice that the source asks for: say how the set was made, and test more than one.

**The benchmark has a milder selection of its own.** A benchmark unit needs at least 3 active and 3 inactive probes, and the dev probes come from reviews of our own explanations. `docs/benchmark.md` states both. An outside explainer's dev score is therefore a score on probes that were written against our explanation. The test split uses fresh probes.

**A prompt is the baseline for a steering claim.** Here prompting has the highest concept-word rate on every set, as it has the highest score in [AxBench](axbench.md). [Does Steering Break Your Model?](does-steering-break-your-model.md) agrees on effect against side effects. This is more support for #5070. The quality row adds a detail: the fluency score must also apply to the prompted text, because prompting can lower it.

**Steering samples use no selected concepts.** `openinterpretability/harness/patching/steering.py` continues the same five neutral prompts for every unit, and no concept list scores them. If a later test scores steered text with words from the explanation, this paper's warning applies. The word list must be fixed before the steering, and units must not be kept because steering worked on them.

**The result gives the NLA baseline a limit.** #8917 would score NLA readings of units in Qwen2.5-0.5B. The paper's NLA test appends the known concept label, so it tests the reconstructor more than the description. The authors say that steering success "does not establish that the original explanation faithfully describes the captured activation". Directions from another prompt's description also steer, at 27.7%. So #8917 should keep its held-out detection score and random-direction null, and not use steering as evidence for a reading. See [Natural Language Autoencoders](natural-language-autoencoders.md).

**It has nothing on single neurons.** Every method steers a residual direction. Its numbers do not transfer to a clamped pole.
