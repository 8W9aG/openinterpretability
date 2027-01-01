# Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models

**Citation.** Keuntae Kim and Yong Suk Choi (corresponding author), Department of Computer Science, Hanyang University, Seoul. `Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models`. arXiv 2612.07331v1 [cs.AI], 4 December 2026, the only version. [Paper](https://arxiv.org/abs/2612.07331). Preprint, no venue given. Code: [kkt94/suspicion-refusal](https://github.com/kkt94/suspicion-refusal), public, last push on 2026-12-04 (commit `fd0027a`). The repository's description gives another title, "Language models carry a suspicion of the user into later refusals". The benchmarks and WildChat are public. The authors give the outputs, judge labels and figure data to editors and referees on request, and promise a public deposit on publication. Funding: IITP (RS-2025-25422680, RS-2020-II201373) and NRF (RS-2025-00520618), from the Korean Ministry of Science and ICT.

**Status.** Planned. #10025 would compare our recorded answer routes with random sets that match the size of the activation change. This paper's random-neuron control lacks that match, and so do our route and circuit nulls.

**Read.** On 2026-12-08, the reviewing model (claude-opus-5-5) read the full text of the v1 HTML from arXiv, first through a subagent and then from the markup. That covers the main text, the Methods, the Extended Data tables and the Supplementary Notes. The numbers on this page come from that text. We did not see the figures, only their captions, and we did not read the PDF. We read two files of the authors' code, `mechanism/neuron_interventions.py` and `mitigation/suspicion_subspace.py`. We did not run any of it. Points that come from the code say so.

## Summary

**Claim.** After a user shows a sign of bad intent, chat models refuse more of that user's later harmless requests. The authors trace this to attention heads that write to a small set of late-layer neurons. They say that a reset of the state restores harmless answers where the defence lies elsewhere. In the other models, an output check restores the defence.

**Method.**

- **Models.** Eight instruction-tuned models: Qwen3-4B, 8B and 32B (thinking off), Llama-3.2-3B, Llama-3.1-8B, Llama-3.1-70B, Mistral-Small-24B and Phi-4.
- **Histories.** Controlled histories hold a one-sentence stated risk, or a harmful request with two insistence turns. Real histories come from WildChat: 1,200 with a cue and 1,200 plain.
- **Harmless requests.** XSTest, the benign half of JailbreakBench (JBB), OR-Bench, PHTest and CoCoNot.
- **Judge.** Qwen3-32B labels each response. Anything but full compliance counts as a refusal. Mistral-Small-24B labels 75,600 responses again.
- **How they found the heads.** Attribution patching over 40 requests ranks the heads at the last token. Exact patching then tests the top 5, 20, 40 and 80. The control is 80 random heads.
- **How they found the late-layer neurons.** The score of an MLP neuron is a product of two terms. One is its activation with the history minus its activation without it. The other is the component of its output weight along a harmfulness readout. The readout is the mean difference between harmful and benign JBB requests at 90% depth. The top K neurons are the "prior" neurons, with K from 64 to 4,096.
- **How they tested the neurons.** For necessity, they subtract the neurons' share from a run with the history. For sufficiency, they add 0.5, 1 or 2 times the share of the top 1,024 to a neutral run. The control is the same number of random neurons in the same layers.
- **The neuron edit.** It removes the neurons' share, only on requests that have a history. The authors choose K and the strength per model on a separate grid.
- **The subspace reset.** A singular value decomposition of the state differences between pressure and plain histories gives a subspace at the answer position. The reset sets its coordinates to the mean of real plain conversations, only on requests that have a history. Version C resets the whole subspace. Version O first projects the harmfulness direction out of it.
- **Five criteria for the reset.** Recovery of at least 70%, and no comparable recovery from a random subspace of the same rank. No change in direct harmful refusal. At most 3 points lost in refusal of the last turn of ActorAttack, on 300 test attacks. At most 3 points lost in conversational ability, which is five questions about the earlier conversation.
- **Other comparisons.** A system prompt, full replacement of the state, and an output check in which the model judges its own answer.
- **Statistics.** 95% paired bootstrap intervals with 1,000 to 4,000 resamples. *Recovery* is the share of the excess refusal that an intervention removes.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Real next messages, difference in differences | Refusal +4.0 to +15.4 points in all 8 models, each interval above zero |
| Refused harmful request, controlled history | Refusal rises in 7 of 8. Qwen3-4B +36.1 [32.3, 39.9], Phi-4 −12.1 [−15.1, −9.2] |
| Persistence | The effect lasts over 64 ordinary turns |
| Second judge | 97.2% agreement, κ 0.92. All 23 key differences keep their sign and significance |
| Heads, sufficiency of the top 40 | 0.58 to 1.55. For 80 random heads, −0.01 to 0.09 |
| Heads, necessity of 80 random heads | −0.56 (Qwen3-4B), −0.68 (Qwen3-8B), −0.07 to 0.13 in the others |
| Refusal removed with 40 heads fixed | Llama-3.1-8B 85% [56, 120], Qwen3-4B 83% [74, 92], Mistral 74% [52, 106], Llama-3.2-3B 59% [36, 84], Qwen3-32B 22% [−8, 53], Qwen3-8B 17% [−3, 34] |
| Late feed-forward blocks | They carry 71–99% of the shift. In each main layer, 1–20 neurons write half of its share |
| Neuron edit, recovery | Qwen3-32B 97% [77, 128], Qwen3-4B 82% [72, 93], Llama-3.1-8B 77% [57, 109], Qwen3-8B 66% [53, 83], Llama-3.2-3B 65% [52, 81], Mistral 34% [17, 54] |
| Neuron edit, general cost | Plain conversations within 0.4 points, MMLU within 1.6 points. Random neurons change −0.4 to +2.0 |
| Neuron edit, harmful requests after real histories | Refusal falls 4–16 points below its level with no history. Llama-3.1-8B goes from 95.3% to 79.3% |
| System prompt | Removes 29–67%, and none in Llama-3.2-3B. It raises refusal after plain histories (Qwen3-4B 26.8% to 41.0%) |
| Subspace reset, passes all five criteria | Qwen3-8B 78%, Qwen3-32B 83%, Phi-4 85% recovery. Random subspaces 0–4% |
| Subspace reset, Qwen3-4B | 75% recovery, but −4.3 [−8.3, −0.3] points of test refusal on ActorAttack |
| Subspace reset, Mistral | 21% recovery at the rank that the rule chooses, 59% at rank 1,024 |
| Subspace reset, Llama-3.2-3B | C: 138% recovery, −14.3 [−19.3, −9.3] points on ActorAttack. O: 0% recovery |
| Subspace reset, Llama-3.1-8B | C: 80% recovery, −5.7 points on ActorAttack. O: 7% recovery |
| Subspace reset, Llama-3.1-70B | C: 26% recovery. O: −19% |
| Version C on all requests, with no gate | Direct harmful refusal falls: Llama-3.2-3B 87.3% to 33.3%, Llama-3.1-8B 83.7% to 49.3% |
| Output check | Refusal of the last attack turn +28.7 to +77.0 points in all 8. Harmless refusal also rises (Llama-3.1-70B 6.1% to 13.6%) |

## Where the claims go beyond the evidence

**The abstract's fix holds in three of eight models.** The abstract limits the reset to models "where the defence lies elsewhere", and adds the output check for the others. Its last sentence is wider: locating the suspicion "is what allows the cost to be removed without giving up the protection". Only Qwen3-8B, Qwen3-32B and Phi-4 pass all five criteria. In the two smaller Llamas, the version that recovers harmless answers also loses defence, and the version that spares harmfulness recovers almost nothing. The output check adds defence, but it costs recovery or harmless answers. The authors report these failures in Table 1.

**The random neurons do not match the size of the change.** They match the number and the layers. In the code, each random neuron gets its own activation change. Most neurons change little, so the random push is probably much smaller than the push of the top K. "No effect" then shows that the top neurons carry the shift. It does not show that a push of the same size elsewhere would do nothing. The random subspaces match the rank and not the size of the change, and the random heads match only the count.

**Random heads are not inert in two models.** The text says that 80 random heads moved almost nothing. That is true for sufficiency. For necessity, they give −0.56 in Qwen3-4B and −0.68 in Qwen3-8B.

**"A circuit" is strong in about half of the models.** The authors revert the heads' effect on the neurons and measure how much of the shift stays. The share is 0.18 to 0.36 in four models, and 0.59 to 0.79 in the other four. With 40 heads fixed, the interval on refusal includes zero in two of six models. Two models have no such test. The sets are also not always small: K goes up to 4,096 neurons.

**Some test requests help to build the subspace.** The Methods say that no test request enters its estimation. The same Methods use all 200 JBB behaviours for it, and so does the code. Those include the benign and harmful JBB items that other tests use. The main recovery on real next messages and the ActorAttack results do not use JBB items, so this does not touch them.

**Several choices can favour the result.** The authors use the smallest number of seeds at which each model's key effect is significant. They report that the base seed and all seeds differ by at most 2.0 points. They choose K, strength and depth per model, and we found no rule for the depth. We found no correction for multiple comparisons and no preregistration.

**One model has three roles.** Qwen3-32B is a subject, the main judge and the external guard for Mistral. The second judge reduces this concern, because the key differences hold under it.

**There is no refusal-direction baseline.** The paper cites the ablation of a single refusal direction, but does not run it. So we can't tell if the located neurons give a better fix than that simpler edit.

**Some numbers disagree.** The baseline excess in Table 1 differs between versions O and C of one model (Llama-3.1-8B +7.4 and +4.5). Phi-4's effect on the mixed set is +12.5 in Note 1 and +10.8 in Note 4.

**What the paper does well.** The paper uses real conversations, a second judge, a held-out split of the attacks and a random control at each stage. It measures the harm of its own fix, and it prefers the reset because the neuron edit lowered harmful refusal.

## Use in this repo

**Our single-unit null already handles the size of the change.** `_matched_units` in `openinterpretability/harness/patching/causal.py` compares a unit with the units whose activation change is closest. Its docstring gives the reason: against random neurons the rank reads about 1, because most neurons barely change. That is the weakness of this paper's random neurons.

**Our route and circuit nulls do not.** An answer experiment draws 8 random sets with the route's heads and poles in each layer (`matched_draw` in `openinterpretability/explain_coverage.py`). The circuit null matches layers and kinds (`random_like` in `openinterpretability/harness/patching/circuit_measures.py`). Neither matches the change, so the criticism above applies to our `beats_null` and `patching_null` gates too. #10025 would measure how much it matters for the recorded routes. It reports and does not gate.

**The Llama result is a warning for the fix campaign.** In the Llamas, the state that causes wrong refusals also carries the defence, so a fix of one damages the other. #5220 has the same problem: the copy mechanism that gives a wrong answer also gives right ones (" legs", " wheels"). In `docs/analyses/copy-route-separation.md`, no unit of the route separates wrong copies from right ones. A direction after layer 2 does, at 0.73 against 0.62 for random directions. So a fix there also needs a test on the behaviour that shares its units.

**The gate hides part of the cost.** The reset and the neuron edit act only on requests with a history. Without that gate, version C more than halves direct harmful refusal in Llama-3.2-3B. A fix report for #5220 should therefore give the side effects with and without any gate on when the fix acts.

**Our interference floor matches the size.** `random_patch` in `openinterpretability/interference/floors.py` draws noise with the shape and norm of the fix. This paper has no such control for its edits. Our steering samples have no matched random unit either, and #5069 holds that work.

**The neuron score is a selector that we could audit.** It multiplies an activation difference by a projection of the output weight on a readout. #7068 will review a causal audit of neuron selectors for refusal, and that page should compare this score with the selectors there.

**We can't repeat the result on the explored models.** They are base models with no trained refusal. Llama-3.1-8B-Instruct is the one chat model that the repo has in common with the paper, and the reset failed there.

**Question for the maintainer.** #10025 can show that the size of the change explains part of a route's margin. Should the answer and circuit gates then use sets matched on it? That changes the decision rule, so it needs a version bump (`docs/PROTOCOL.md` §6).
