# Push-and-judge at a matched KL, with two judges

Run on 2026-12-10 for issue #8840, with `scripts/push_judge_kl.py`. The replies are in `push-judge-kl.jsonl.gz`. The judges' answers are in `push-judge-kl-answers/`, and the scores are in `push-judge-kl-scores.jsonl`. The first row of each JSONL file is the metadata. The pilot ([`push-judge.md`](push-judge.md), #6032) pushed 36 VERIFIED poles by one constant. Then a random partner changed the text as much as a pole did. This run pushes every unit to the same next-token KL, so that every push disrupts the model by the same amount. It takes all 473 VERIFIED poles of Qwen2.5-0.5B, and it gives the match calls to a second judge.

**Answer.** At a matched KL, the replies of a pole's push agree with its explanation for 86 of 473 poles (18%, 95% interval 15% to 22%). The replies of a random partner's push agree with the same explanation for 17 of 946 partners (1.8%, 1.1% to 2.9%). Fisher's exact p is 1 × 10⁻²⁷. The pole beats both of its partners on match for 152 poles (32%), against a null of 15%. The size of the change still does not separate the poles. The pole beats both partners on effect for 91 poles (19%), against a null of 17%. The two judges agree on the match call for 268 of 284 random items (94%), with Cohen's κ = 0.57 (95% interval 0.37 to 0.77). So the pilot's result holds at a matched KL, on all the poles, and with a second judge. A push census can check a stated reading. It cannot rank units by the size of their effect.

For 283 poles (60%), the first judge gave a match of 0: the push writes nothing like the reading. The second judge also gave less than 2 to all 283. They make the review list in the scores file. Most of these readings describe the input that makes a pole fire. A push toward such a pole need not make the model write that input. So the list is not a list of wrong readings. See *The review list* below.

## Method

- **Units.** Every VERIFIED pole of Qwen2.5-0.5B: 473 on the day of the run, not the 407 that the issue names. Each pole gets 2 random partner poles of its layer, none of them VERIFIED, from seed 8840. That gives 1,419 units in 473 groups.
- **Push.** The script adds a signed offset to the unit's neuron at every token, toward the unit's pole. It does not clamp the neuron. `calibrate_offsets` (`harness/patching/kl_steering.py`) finds each unit's own offset. The offset gives a mean next-token KL of 0.5 nats over the 15 prompts, within 5%. Every unit reached it: the KLs are 0.475 to 0.525. The push goes toward the pole only, at one KL. The maintainer chose this design on the issue, to fit the judge budget.
- **Replies.** 15 fixed prompts: the pilot's 6 and 9 more, with statements, a question and a letter. Each reply has 80 greedy new tokens, in float32 on the GPU. The baseline replies are the same for every unit, so the metadata row holds them once.
- **First judge.** Claude Sonnet (`claude-sonnet-5-5`) judged every unit. One item is one unit. It holds the pole's explanation and the unit's 15 pushed replies. The baseline is given once per batch. The item does not say whether the unit is the pole or a partner. The 1,419 items were shuffled into 24 batches of up to 60, one Sonnet subagent for each batch. The judge scored the pilot's three fields: the effect (0 to 3), the main behaviour, and the match with the explanation (0 to 3).
- **Second judge.** Muse Spark (`external/muse-spark-1.3`, through `open-interpretability ask --agent explanation-judge`) judged two sets, in 18 batches of 30. One set is a seeded random 20% of the items (284 items: 96 poles and 188 partners). Cohen's κ comes from this set only. The other set is every pole with a first-judge match of 0 that is not in the random set (234 poles).
- **Measures.** A match of 2 or more counts as agreement. *Beats its partners* means the pole's score is above both partners' scores, with no ties. The null is the pilot's: the mean over the groups of the chance that one unit of three is the strict maximum. *Drift* is the share of a unit's replies whose first 8 tokens differ from the baseline. The intervals are 95% Wilson intervals.

## Results

**Table 1.** Does the pole beat its two random partners? There are 473 poles.

| Score | Poles that beat both partners | 95% interval | Null |
| --- | --- | --- | --- |
| Effect (judge) | 91 (19%) | 16% to 23% | 17% |
| Drift (no judge) | 27 (6%) | | |
| Match with the explanation (judge) | 152 (32%) | 28% to 36% | 15% |

Drift saturates at this KL. 98% of the replies of both poles and partners differ from the baseline in their first 8 tokens, so drift cannot separate them. The effect scores of the poles and the partners are almost the same now. 15% of poles and 14% of partners get an effect of 3. In the pilot, the same constant was a larger push for a small partner, and the partners got more 3s. The matched KL removes that difference. The match still separates the poles from their partners.

**Table 2.** How many units agree with the explanation (match of 2 or more). The partners are judged against their pole's explanation.

| Units | Agree | 95% interval |
| --- | --- | --- |
| VERIFIED poles | 86 of 473 (18%) | 15% to 22% |
| Random partners | 17 of 946 (1.8%) | 1.1% to 2.9% |

The pilot's best setting of four gave 25% for poles and 3% for partners. Its one setting that is nearest to this run, k = 4 toward the pole, gave 6 of 36 poles (17%) and 1 of 72 partners. This run's rates are near those. By layer, 26 of 169 poles agree in layers 0 to 7 (15%), and 19 of 123 in layers 8 to 15 (15%). In layers 16 to 23, 41 of 181 agree (23%). The partners agree for 1% to 2% in each band.

**Table 3.** The two judges on the random 20% (284 items).

| | First judge (Sonnet) | Second judge (Muse Spark) |
| --- | --- | --- |
| Poles that agree | 18 of 96 | 13 of 96 |
| Partners that agree | 5 of 188 | 4 of 188 |

The judges make the same call (agree or not) on 268 of the 284 items (94%), and give the same match score on 222 (78%). Cohen's κ is 0.57 (95% interval 0.37 to 0.77, `scripts/cohen_kappa.py`). Agreement is rare, so the κ rests on few positive calls: 23 for the first judge and 17 for the second. The second judge is stricter. It also separates the poles from the partners, by about the same ratio.

**Examples.** Pushes toward the pole that both judges scored 2 or more:

- **L19/N4551+, the first token that marks a noun phrase as plural.** "The temperature are 30℃. The temperature are 35℃." and "One brother were very smart". The push makes the verbs plural. The pilot found this pole too.
- **L20/N3061−, the name of a system capability or a software feature.** "there was a function that was supposed to find the square root of a number."
- **L9/N1546+, a word that names a deliberate intent or purpose.** "It is not meant to be cold". "He wanted to help others".
- **L5/N2368+, legal proceedings and institutions.** "He was known for his rebellious ways and was often accused of breaking the law."

**Behaviours.** The first judge's main kind of change for the poles: repetition 177, other 147, topic 94, format 42, broken 9, language 2, none 2. At 80 tokens, a push at this KL often ends in a loop of one phrase. Only 9 poles' replies were broken text.

## The review list

The issue asks for the poles whose push contradicts their reading, to review them again. The rule was: the first judge gives a match of 0, and the second judge gives less than 2. 283 poles meet it. The second judge gave 0 to 271 of them and 1 to 12. So the two judges agree that these pushes write nothing like the reading.

That does not make 283 readings wrong. A VERIFIED reading says when a pole fires. Many readings describe the input: a token, a word class, a context. A push of an input detector changes what the next layers read. It need not make the model write that input. A rough split of the explanations by their words shows this:

| Kind of reading (by keyword) | Poles | Agree (match 2 or more) | Match 0 |
| --- | --- | --- | --- |
| Output: names a prediction, a next token or a lookahead | 120 | 36 (30%) | 59 (49%) |
| Input: names a retrospective or token detector | 174 | 25 (14%) | 112 (64%) |
| Neither | 179 | 25 (14%) | 112 (63%) |

The readings that name an output agree twice as often. Half of them still get a match of 0. So the review list is a list of readings that a push does not support. It is not a list of readings that a push refutes. A reviewer can use it to choose which readings to test again. The first to test are the 59 output readings whose push writes nothing like the output that they name. The list is the `review` field of the first row of `push-judge-kl-scores.jsonl`.

## Limitations

- **One KL, one direction.** Each unit was pushed toward its pole at 0.5 nats only. The pilot found almost all the agreement toward the pole, but another KL can give another rate. A pole whose effect starts at a higher KL counts as no match here.
- **The match favours the poles a little.** As in the pilot, the judges saw only the pole's explanation. A partner's push can fit its own reading, which nobody wrote down, and still score 0 here.
- **The κ rests on few positive calls.** 284 items gave 23 and 17 agreements. The 95% interval of κ is wide, 0.37 to 0.77.
- **One judge saw each item once.** No judge saw an item twice, so the table has no measure of one judge's own consistency.
- **Batch 13 of the second judge ran twice.** In its first run, the Muse session wrote its answer to the wrong file, and the file was then lost. The answer in `second/answer-13.json` is from the second run. The usage records of batches 00, 15 and 16 are missing, because their sessions were stopped after they wrote their answers.
- **The judge prompts are not committed.** They are 12 MB. `batches` and `second` write them again from the rows and the first judge's answers.
