# How many neurons does a model use to store someone's birthday?

**Citation.** Adam Pearce and Joshua Batson. "How many neurons does a model use to store someone's birthday?". *Transformer Circuits Thread*, 18 December 2026. [Post](https://transformer-circuits.pub/2026/birthyears/). [Methods](https://transformer-circuits.pub/2026/birthyears/methods.md), "written by Claude" for the post, with replication instructions. The post gives no affiliations, no funding and no code repository. It links its neuron cards and fact lists as data files, and a neuron viewer. The authors "don't publish our random samples". Claude Opus 5.5 wrote the cards' summaries and the viewer's labels.

**Status.** Planned. #15133 would run two of the post's controls on our coverage plan, which picks units by their effect on the answer. The `native-neuron-audit` and `activation-patching-practice` skills now carry one warning each from this post.

**Read.** On 2026-12-20. A `web-fetch` subagent read both pages for this page's author, a model (Claude Opus 5.5). The author then read the source's own text of the post and of the methods in full. We saw the captions and the tables, but not the figures. We did not open the data files or the neuron viewer, and we ran nothing.

## Summary

**Claim.** A model stores the birth years of its most famous people in a way that one neuron can often restore. It spreads the birth years of most other people over dozens or hundreds of neurons, and each of those pushes towards many years. The authors conclude that "there may be an irreducible limit to how much of a model we can understand one neuron at a time".

**Method.**

- **Start from a behaviour.** The authors take facts that the model knows and then look for the neurons. They do this to avoid "streetlight effects", which come from a start at neurons that are easy to read.
- **Model.** Nemotron 3 Ultra, a mixture-of-experts model with 550B parameters and 48 layers. A *neuron* is one hidden unit of a routed expert. Its activation is multiplied by the expert's router weight. The post does not split neurons into poles.
- **People.** 1.79 million people from Wikidata, born from 1000 to 1999. The model knows 768,474 of their birth years. Each digit is then its top token, and the last three digits have a joint probability of at least 0.5. Fame is the number of wiki pages. *Famous* is 100 or more, and *obscure* is 1 to 4.
- **The test.** The prompt is "{name} was born in the year", with the first three digits given. The test sets every routed neuron of layers 34 to 42 to zero, on every token. Then it adds back the person's top k neurons at their original strength. The rank is the activation at the space before the year.
- **Sufficient.** The added neurons undo at least 80% of the fall in the log odds of the last digit. Only people with a fall of at least 1 nat count.
- **Needed.** The k at which half of a group is recovered.
- **Why activation.** A rank by attribution "can artificially select only the 'winners' in constructive interference". The authors call this a Maxwell's Demon effect.
- **Controls.** Random active neurons, the neurons of a stranger, and a wrong year as the target.

**Findings, as the source reports them.**

Neurons needed in Nemotron 3 Ultra, by fame:

| Wiki pages | People scored | One neuron is sufficient | Neurons to recover half |
| --- | --- | --- | --- |
| 100+ | 1,279 | 691 (54%) | 1 |
| 55–99 | 6,151 | 2,344 (38%) | 1.6 |
| 36–54 | 13,342 | 3,015 (23%) | 4 |
| 20–35 | 50,601 | 4,725 (9%) | 17 |
| 10–19 | 144,998 | 5,000 (3%) | 50 |
| 5–9 | 233,130 | 3,370 (1%) | 92 |
| 1–4 | 314,979 | 2,253 (0.7%) | 152 |

We computed the percentages from the counts.

What the choice of ranking does (footnote 7 and the table of choices):

| Ranked by | Famous people recovered by one neuron | Neurons for half of obscure people |
| --- | --- | --- |
| Activation | 54% | 150 |
| Push on the correct year | 62% | 9 |
| The same, with a stranger's neurons | 3% | 15 |
| Push on a wrong year, scored on that year | 3% | 23 |
| Random active neurons | 0% | 31,000 |

Other results:

| Setting | Result |
| --- | --- |
| Remove a famous person's top neuron | The predicted year changes for 13 of 1,279 people (1%) |
| Famous people without their top neuron | The next three neurons recover half of them. Without the top 30, it takes about 2,000 |
| The top neuron's tallest "year" bar is the birth year | 45% of famous people, 4% of obscure people |
| The same, for the sum of the top 300 neurons | 95% and 52% |
| At least two of the top neuron's 20 best passages name the person | 91% of famous people, 11% of 400 obscure people |
| 414 other types of fact | Famous subjects need fewer neurons in 99% of them, with a median ratio of 9.7. One neuron recovers half of the famous answers in 5 types |
| Simulated neurons, up to 1,000 attributes each | 36% of obscure people's years come back, and 69% of famous people's. Real activations give 98% |
| Edit the birth year through the experts' output | The birth answer follows 98% of edits. The high-school graduation year moves too in 61% of cases, the doctorate year in 0% |

**Other models.** Each has its own tuned layers, ablation and ranking. The cells are the neurons that recover half of the famous and half of the obscure people.

| Model | Type | Famous | Obscure |
| --- | --- | --- | --- |
| Nemotron 3 Ultra | experts | 1 | 120 |
| Qwen3.6 35B | experts | 3.7 | 110 |
| Gemma 4 31B | dense | 7.6 | 260 |
| DeepSeek V4 Pro | experts | 37 | 1,600 |
| Mistral Large 4 | experts | 1 | 3,700 |
| Inkling 975B | experts | 61 | 1,900 |
| gpt-oss-120b | experts | 230 | 150 |
| Llama 3.1 405B | dense | 1,400 | 190,000 |

## Where the claims go beyond the evidence

- **The headline model was chosen for the headline.** The methods say: "We chose Ultra from many open models because it had clean localization for famous people." The layers, the prompt, the score and the ranking token were also chosen after seeing results. One neuron recovers half of the famous people in only two of the eight models.
- **"One neuron is sufficient" depends on the zero ablation.** Later norms scale up what is added back, which the methods call "generous". With the residual norms frozen, the share falls from 54% to 29%. With the other neurons patched in from a real person, it falls to 1%. Famous people stay easier to recover in every row of that table.
- **The 150 neurons are an upper figure, not a minimum.** The count depends on the ranking. Rankings that do not use the last digit bring it down to 93, and to 77 with a small trained network. No search for the smallest set is reported.
- **The count is for the last digit only.** The first three digits are given. The authors say that the test "doesn't check that Ultra still knows to say a year, or gets the decade right".
- **Fame may carry a confound.** Obscure years "may also just be more fragile": in earlier runs, random noise broke them first in four models. When obscure people are reweighted to the confidence of famous ones, they still need 87 neurons.
- **The account of storage is a guess.** The post suggests that training hashes each person over many neurons. The methods say: "None of this tests the post's guess about how training stores the years."
- **The "irreducible limit" is a possibility, not a result.** The simulation test bears on it most. It uses attributes fitted by regression, and its scores take the best of several rescalings.
- **No intervals.** The groups are large, so sampling error is small for the main table. The tuned setups of the other models are a larger source of variation. Between tunings, some counts change by several times.

The authors state most of these limits themselves, and in detail. The table of choices is a model of how to report them.

## Use in this repo

- **It limits what one explanation per unit can reach, for facts.** The registry explains poles one at a time. The post agrees with the essays that many neurons are readable. It denies that most of what a model knows sits in such neurons ([`already-clean.md`](already-clean.md), [`neurons-as-an-interpretable-basis.md`](neurons-as-an-interpretable-basis.md)). A true explanation of each neuron in the cloud would still not give the year, because only the sum holds it. That is also a form of Gao's objection ([`not-already-clean.md`](not-already-clean.md)).
- **A REJECTED pole is not evidence of a cloud.** A neuron of the cloud can have a clear trigger, such as names that start with "G", and still push towards many years. Our verdict tests the trigger, not the fact. So a pole can be VERIFIED and belong to a cloud, and a pole can be REJECTED because its claim was poor. The post gives no rate at which cloud neurons would pass our review.
- **The skill now warns about clean examples.** Random draws protect the registry's shares from choosing the clean poles, and the post's streetlight point is the same idea. But a chosen pole has no such protection. `native-neuron-audit` now says that a clean pole for one fact says nothing about how the model stores similar facts.
- **Sufficient and necessary come apart here, and our verdicts treat them differently.** For a unit, both scores are recorded and not gated (`docs/PROTOCOL.md` §4). So redundancy cannot change a unit's verdict. For an answer route, both are gates. The route's `necessity` is at least 0.5, as a share of the cut from ablating every unit. A one-neuron route for a famous person's year would pass sufficiency and fail necessity, and the verdict would be REJECTED. That is right for a claim about how the model produces the answer, because the claim leaves out the backups. `activation-patching-practice` now names this case.
- **Our coverage plan has the bias that the post avoids.** `coverage_plan` (`openinterpretability/explain/explain_coverage.py`) picks units by how much they raise the answer. In the post, such a ranking needs 9 neurons in place of 150, but a stranger's neurons then do it with 15. Our random sets match kind and layer, and nothing selects them on the answer. So they can't show how much of the coverage the selection itself makes. On pythia-70m, the latest records of 198 prompts reach a coverage of 0.9. Their smallest sets that reach it have a median of 90 units, and none has fewer than 3. Both come from `coverage_detail.minimal_units` in `wiki/explanations/`, on 2026-12-20. These sets hold poles and heads and cover whole prompts, so compare them with the post's counts only loosely. #15133 measures it with borrowed activations, a wrong answer and an order that is blind to the answer.
- **Two open issues are near, but neither holds this control.** #14927 prunes for an unlikely token under adversarial ablation. #10025 matches the random sets of answer routes on activation change. Neither builds a set from another prompt's activations.
- **No unit of ours describes a cloud.** A superposition is a direction within one layer, and the post's cloud covers nine. A circuit spans layers, but it is a cluster of direct-effect edges between studied units. The post adds its neurons back at their original values, so it shows a sum and no edges. An answer route can list units in several layers, for one prompt only. The nearest object in the post is its set of 100 year directions, which all nine layers share. Adding back only that part of the top 300 neurons' output undoes a median 91% of the damage for obscure people.
- **An edit to one fact would reach others.** About 100 of a person's top 150 birth-year neurons are also in the top 150 of the high-school or college prompt. The doctorate prompt shares 35. An edit to the birth year moves the high-school year in 61% of cases and the doctorate year in none. So shared neurons predict interference better than shared subject does. This supports the reading in [`knowledge-in-superposition.md`](knowledge-in-superposition.md), and #5238 plans a family × item matrix that would show it.
- **What carries over to our dense models is the direction, not the counts.** Both dense models in the post show the gap, at 31B and 405B parameters. Their counts differ by a factor of hundreds. In Gemma, 57% of famous people keep the right digit even with the neurons ablated. In Llama, 100 of a famous person's neurons recover only 17%. The post tests no model near the registry's sizes, and a small model knows few birth years.
- **Questions for the maintainer.** Should the taxonomy have a unit that spans layers, such as one direction that several layers write? And should an answer experiment say when a route is sufficient but not necessary, in place of a plain REJECTED? Both would change the protocol, so this page opens no issue for them.
