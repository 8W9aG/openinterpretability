# Does pushing a VERIFIED pole make the model write what its explanation says?

Run on 2026-12-03 for issue #6032, with `scripts/push_judge.py`. The replies are in `push-judge.jsonl`. The judges' answers are in `push-judge-answers/`, and the scores are in `push-judge-scores.jsonl`. The first row of each JSONL file is the metadata. *Mapping every neuron in Qwen3-8B* ([review](../literature/mapping-every-neuron-qwen3-8b.md)) pushes a neuron and reads what the model writes. A neuron counts only when it beats random neurons of its layer, pushed as hard. This pilot runs that test on Qwen2.5-0.5B's VERIFIED poles. The registry reads a pole from when it fires. This test reads it from what it makes the model write.

**Answer.** The strength of the change does not separate VERIFIED poles from random ones. Pushes of two and four times a pole's top activation change the text of almost every unit, so the judge's effect score saturates. The direction of the change does separate them. With the pole's push, the replies agree with its explanation for 9 of 36 poles (25%, 95% interval 14% to 41%). With a random partner's push, as hard, the replies agree with the same explanation for 2 of 72 partners (3%, 1% to 10%). Fisher's exact p is 0.0008. Almost all the agreement comes from pushes toward the pole: 10 of the poles' 12 matching settings. So a push census that ranks units by how much the text changes would not rank units for the planner. A census that judges the change against a stated reading could check readings. It needs pushes that are matched by effect, not by size.

## Method

- **Sample.** Qwen2.5-0.5B has 407 VERIFIED poles. A seeded sample takes 36 of them, 1 or 2 from each of the 24 layers. Each pole gets 2 random partner poles from its layer, none of them VERIFIED. That gives 108 units.
- **Push.** The script adds a constant to the unit's neuron at every token of the prompt and of the reply. It does not clamp the neuron. The constant is k times the VERIFIED pole's top activation (`|max_activation|`), with k = 2 and k = 4. Each size is applied toward the unit's pole (`+`) and away from it (`−`). The pole and its two partners get the same constant: they are pushed as hard.
- **Replies.** Six fixed prompts: the five steering prompts of `harness/patching/steering.py` and one question about dinner. Each reply has 32 greedy new tokens, in float32 on the CPU (another job held the GPU). Each unit has a baseline and four pushed settings, so 2,592 pushed replies in total.
- **Judges.** One judge item is one unit at one setting. It holds the pole's explanation, the 6 baseline replies and the 6 pushed replies. It does not say whether the pushed unit is the pole or a partner. The 432 items were shuffled into 6 batches. Each batch went to one Claude Sonnet subagent. Each judge scored three things:
  - the **effect**, from 0 to 3: how much the replies change, in a consistent way.
  - the **behaviour**, from a fixed list: language, topic, persona, format, repetition, broken, other or none.
  - the **match**, from 0 to 3: how well the change agrees with the explanation.
- **Measures.** A unit's effect and match are its best scores over the four settings. A match of 2 or more counts as agreement.
  - **Beats its partners:** the pole's score is above both partners' scores. Ties don't count.
  - **Null:** suppose that the three units are exchangeable. When one unit is on top, each unit is the strict maximum with probability 1/3. When two or three units tie on top, no unit is. The null is the mean of that probability over the 36 groups.
  - **Drift:** a judge-free check. A reply drifts when its first 8 tokens differ from the baseline's. A unit's drift is the share of its 24 pushed replies that drift.
  - **Intervals:** 95% Wilson intervals.

## Results

**Table 1.** Does the pole beat its two random partners? There are 36 poles.

| Score | Poles that beat both partners | 95% interval | Null |
| --- | --- | --- | --- |
| Effect (judge) | 2 (6%) | 2% to 18% | 8% |
| Drift (no judge) | 7 (19%) | 10% to 35% | 24% |
| Match with the explanation (judge) | 12 (33%) | 20% to 50% | 17% |

On effect and drift, the poles do no better than the null. The partners' effect scores are higher, not lower: 29 of 72 partners get an effect of 3, against 8 of 36 poles. Some partners' natural activations are much smaller than the pole's. So the same constant is a larger push for them, and the judges marked more of their replies as broken (9 partners against 2 poles). On match, the poles beat both partners twice as often as the null.

**Table 2.** How many units agree with the explanation (match of 2 or more), at each setting. The partners are judged against their pole's explanation.

| Setting | Poles | Partners | Fisher p |
| --- | --- | --- | --- |
| k = 2, toward the pole | 4 of 36 | 0 of 72 | 0.011 |
| k = 2, away | 0 of 36 | 0 of 72 | 1.0 |
| k = 4, toward the pole | 6 of 36 | 1 of 72 | 0.005 |
| k = 4, away | 2 of 36 | 1 of 72 | 0.26 |
| Best setting | 9 of 36 (25%, 14% to 41%) | 2 of 72 (3%, 1% to 10%) | 0.0008 |

The issue asks how many poles with an effect beyond random also match. Only 2 poles beat their partners on effect, and 1 of the 2 matches (95% interval 9% to 91%). That is too few to estimate a share.

**Examples.** Pushes toward the pole, with the judge's match:

- **L16/N3775−, war and armed conflict (match 3 at k = 4).** "The Battle of Trenchel was a major victory for the British".
- **L3/N4450+, the verb *use* (match 3 at k = 2).** "It can be used to make the computer. It can be used to find the Internet."
- **L19/N4551+, the first plural marker of a noun phrase (match 2 at k = 4).** "The weather are sunny. … The best way to learn are to do it." The push makes the verbs plural.
- **L17/N2515−, the token that closes a slot in laid-out text (match 3 at k = 4).** The replies become runs of padding spaces.

**Behaviours.** The judges' main kinds of change, counted over each unit's settings: for the poles, other 28, format 21, topic 19, repetition 18, broken 2. For the partners: other 56, format 42, repetition 41, topic 22, broken 9, persona 1. No push produced a language change. Qwen2.5-0.5B's pushed text often turns into Chinese exam questions ("答案", "A. … B. …"), and the judges counted that as format, not language.

## Could a push census rank units for the planner?

Not as the post ranks them, by the size of the change. At a push matched by size, a random neuron changes the text as much as a VERIFIED pole does. So a ranking by effect would reward small neurons that break the text, not units that do one thing. Two changes could make it useful:

1. **Match the push by effect, not by size.** `harness/patching/kl_steering.py` already steers a unit to a fixed next-token KL. Pushing every unit to the same KL would compare units at the same disruption.
2. **Judge against a reading.** The match score separates the poles from random ones at about 9 to 1. So a push census can check a VERIFIED reading, and flag a reading whose push writes nothing like it. It cannot find the reading by itself.

## Limitations

- **One judge per item.** Each item had one Sonnet judge, and no item was judged twice. So the scores have no measure of agreement.
- **A small sample.** 36 of 407 poles. The intervals are wide.
- **Short replies.** 32 tokens, and 6 prompts. The post uses 80 tokens and 15 to 30 questions. A persona or a topic may need longer text.
- **The match favours poles a little.** The judges saw only the pole's explanation, so the match asks whether a reply fits that reading. A partner has its own reading, which nobody wrote down. Its replies can fit that reading and still score 0 here. The table measures agreement with the pole's reading, not how clean each unit is.

Follow-up: [`push-judge-kl.md`](push-judge-kl.md) (#8840) pushes all 473 VERIFIED poles at a matched KL, with two judges.
