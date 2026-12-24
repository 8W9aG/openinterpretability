# A subject–verb agreement circuit in Qwen2.5-0.5B

Issue #3225. Arora et al. (arXiv 2601.22594, `docs/literature/neuron-basis-circuits.md`) report that about 100 MLP neurons carry subject–verb agreement in Llama 3.1 8B. This analysis repeats their method on Qwen2.5-0.5B, a registry model, and asks how much of that circuit the registry has studied. Run on 2026-11-14 with `scripts/sva_circuit.py`. The rows are in `sva-circuit.jsonl`. Reported, not gated.

## Method

- **Task.** Four templates, as in the paper. The next token is the verb.

  | Template | Example (clean → corrupted) | The verb agrees with |
  | --- | --- | --- |
  | simple | The senator → The senators | the head noun |
  | across a prepositional phrase | The senator beside the manager → The senators beside the manager | the head noun |
  | across a relative clause | The senator that the manager liked → The senators that the manager liked | the head noun |
  | within a relative clause | The senator that the manager → The senator that the managers | the clause's subject |

  There are 33 nouns (30 regular, plus child, woman and man). Each singular and plural is one token in Qwen2.5's tokenizer, so a clean prompt and its corrupted pair align position by position. The other noun's number is random and the same in both prompts. Half the clean prompts are singular. There are 300 training and 40 held-out pairs per template, with seed 0.
- **Metric.** logit(` is`) − logit(` are`) at the last position, times +1 for a singular clean noun and −1 for a plural one.
- **Units.** All 116,736 MLP neurons (24 layers × 4,864): the input to the down projection, as in `docs/PROTOCOL.md` §1 and in the paper.
- **Attribution.** Integrated gradients, 10 steps, one layer at a time. The input is the corrupted prompt, and the layer's activations go from corrupted to clean. A neuron's attribution is summed over positions and averaged over the 1,200 training pairs. Neurons are ranked by its absolute value. The paper's RelP is not used here (#3582).
- **Scores, on the 160 held-out pairs.** A circuit is the top N neurons. Mean ablation replaces a neuron's activation with its mean over the template's training prompts, clean and corrupted, at each position. *Faithfulness* is (m(circuit only) − m(none)) / (m(all) − m(none)). There, "circuit only" mean-ablates every other neuron, and "none" mean-ablates all of them. *Completeness* is the same ratio with the circuit itself mean-ablated. A perfect circuit has faithfulness 1 and completeness 0. Both are averaged over the four templates. The reference is 3 random sets of N neurons.

## Results

| Neurons | Faithfulness | Completeness | Random: faithfulness | Random: completeness |
| --- | --- | --- | --- | --- |
| 10 | 0.07 | 0.59 | 0.00 | 1.00 |
| 20 | 0.23 | 0.48 | 0.00 | 1.00 |
| 50 | 0.52 | 0.32 | 0.00 | 1.00 |
| 100 | 1.01 | 0.14 | 0.00 | 1.00 |
| 200 | 1.06 | 0.08 | 0.00 | 1.00 |
| 500 | 1.14 | 0.04 | 0.00 | 1.00 |
| 1,000 | 1.13 | 0.03 | 0.00 | 1.00 |
| 2,000 | 1.13 | 0.02 | 0.00 | 0.99 |
| 5,000 | 1.08 | 0.02 | 0.00 | 0.97 |

- **About 100 neurons carry agreement here too.** The top 100, 0.09% of the model's neurons, keep all of the metric (faithfulness 1.01) with every other neuron mean-ablated. Ablating them leaves 14% of it. Random sets of the same size keep none of it, and ablating them changes nothing. That is the paper's result on a model 16 times smaller, with the same attribution method as its integrated-gradients arm.
- **Every template agrees.** At 100 neurons, faithfulness per template is 1.03 (simple), 1.05 (across a prepositional phrase), 0.94 (across a relative clause) and 1.01 (within a relative clause). So one circuit serves agreement across intervening phrases.
- **Faithfulness above 1** means the circuit alone gives a larger logit difference than the whole model. The ablated neurons slightly oppose agreement on average. The paper reports the same overshoot.
- **The circuit sits at the ends of the model.** Of the top 100, 20 are in layer 0 and 59 in layers 16–23, with 21 spread over layers 1–15. A layer-0 neuron reads the noun token itself, which is what the corruption changes. The late neurons are where the number reaches the verb's logits.

## What the registry has on it

| Circuit | Neurons the registry studied (either pole) | VERIFIED | Explanation mentions number or agreement | Expected studied, by chance |
| --- | --- | --- | --- | --- |
| Top 50 | 50 | 30 | 41 | 0.3 |
| Top 100 | 100 | 66 | 78 | 0.7 |
| Top 200 | 101 | 66 | 78 | 1.4 |
| Top 500 | 102 | 66 | 78 | 3.4 |

The table counts all 100 targeted audits (ranks 1–100) and their follow-up attempts, plus records that other draws added on these units, refreshed on 2026-12-14. A unit counts as VERIFIED when any of its records is. Before the targeted audits, the counts were 0, 0, 1 and 1 studied, none VERIFIED and none about number. The last column is what random draws alone would give. Before the audits, the registry had studied 793 of Qwen2.5-0.5B's 116,736 neurons (0.68%). So random draws are expected to find fewer than one of the top 100, and they found none. The one neuron they studied is L23/N2539, at rank 197. It was REJECTED twice. Its explanation is about a token that its left frame licenses as the start of a unit.

So random draws could not say whether the neurons that carry agreement have clean explanations. Random draws are not where task circuits are. They are too few to reach a set of 100 neurons out of 116,736. The circuit is a list of units that are known to matter, so we audited its top 20 as targeted draws.

## Audits of the top 20 (#3656)

On 2026-11-15 we audited the 20 neurons with the largest attribution, ranks 1–20. Each pole is the one whose sign matches the attribution: 19 positive and one negative (rank 13). The pipeline is the registry's standard one, under protocol 0.9:

- Claude Opus 5.5 wrote each hypothesis from a fresh scan, without being told about the circuit.
- Claude Sonnet 5.5 wrote 30 probes per unit: 20 hard negatives and 10 held-out positives.
- The token check repeated until a round changed nothing.
- Two Claude Haiku 5.5 judges scored detection and fuzzing.

The records carry `selection = "attribution"`, so the random-draw statistics leave them out. The table above now counts them (`--refresh`).

| Rank | Unit | Verdict | Failed gates | Explanation, in short |
| --- | --- | --- | --- | --- |
| 1 | L0/N4163+ | VERIFIED | | plural nouns that name groups of people |
| 2 | L20/N4662+ | NEEDS_REVISION | sensitivity, confound | the subject of a clause, when its head is plural |
| 3 | L19/N1274+ | NEEDS_REVISION | lookahead | the last token of a third-person singular subject |
| 4 | L0/N2615+ | NEEDS_REVISION | specificity | a set of verb-derived modifier tokens |
| 5 | L21/N1653+ | VERIFIED | | the last token of a plural subject before its verb |
| 6 | L0/N255+ | NEEDS_REVISION | specificity | a list of tokens |
| 7 | L23/N765+ | NEEDS_REVISION | specificity, counterfactuals | the head of a plural subject |
| 8 | L22/N4567+ | NEEDS_REVISION | specificity, lookahead, confound | a third-person singular subject before its verb |
| 9 | L20/N4213+ | NEEDS_REVISION | sensitivity, confound | a finite verb or auxiliary after a plural subject |
| 10 | L19/N4551+ | NEEDS_REVISION | sensitivity, confound | the token that completes a plural noun |
| 11 | L21/N4413+ | NEEDS_REVISION | specificity, confound | a modal or auxiliary after a singular subject |
| 12 | L0/N2235+ | NEEDS_REVISION | specificity | plural-like word-final pieces such as "ands" |
| 13 | L23/N4102− | NEEDS_REVISION | sensitivity, confound | the last token before a verb that agrees with a plural subject |
| 14 | L16/N4197+ | VERIFIED | | a function word that continues a plural noun phrase |
| 15 | L19/N4688+ | NEEDS_REVISION | lookahead | a singular noun between a plural subject and its verb |
| 16 | L0/N430+ | VERIFIED | | a singular word that names a kind of person, not its plural |
| 17 | L0/N3528+ | VERIFIED | | a list of tokens |
| 18 | L0/N561+ | VERIFIED | | regular -s plural tokens |
| 19 | L0/N3679+ | VERIFIED | | a singular noun that names a person by relationship, not its plural |
| 20 | L22/N1532+ | NEEDS_REVISION | lookahead | a third-person singular subject before its verb |

- **The explanations are about number.** 17 of the 20 explanations match the number pattern of `scripts/sva_circuit.py` (`NUMBER_WORDS`). The other three are token lists. Proposers found grammatical number from the scan alone, with no hint of the task.
- **7 of 20 are VERIFIED** (35%, Wilson 95% interval 18–57%). Of random Qwen2.5-0.5B neuron poles, 30.2% are VERIFIED on first reading (27.1–33.5%, `registry-stats.md`). So the circuit's neurons do about as well. A sample of 20 can't show a difference smaller than about 20 points.
- **The rate depends on the layer.** In layer 0, 5 of 8 verified. In layers 16–23, 2 of 12 verified. The layer-0 units read the noun token itself, and most explanations of them are token detectors. The late units track the subject's number across the clause. That claim is harder to state so that 20 hard negatives and 10 holdouts all agree. The second attempts below closed most of this gap.
- **Four late units failed on lookahead.** These are ranks 3, 8, 15 and 20. Each explanation claimed that the unit prepares the verb. The lookahead check measured each one as retrospective: ablating it changed the next-token distribution little (KL 0.0002–0.003). But the tokens that the ablation moved most are agreeing verbs. For the singular units they are " is", " was" and " has". For rank 15 they are " are", " have" and " were". Ranks 3, 15 and 20 failed no other gate. Ranks 15 and 20 passed 8 of 10 holdouts and 19 or 20 of 20 negatives. A retrospective restatement of these four is the obvious next attempt.
- **Five late units failed sensitivity or the confound baseline.** These are ranks 2, 9, 10, 11 and 13. Four of them passed only 4 of 10 holdouts. For four, probe length alone (a threshold between 8 and 17 tokens) predicted the labels as well as the hypothesis did.

### Limits of the audit

- **The baseline is not matched.** The 30.2% pools all proposers and protocol versions. The same proposer and reviewer verified 47 of 61 random Qwen2.5-0.5B units, under protocols 0.5–0.8. Protocol 0.9 adds the confound and lookahead gates, and only 5 random first readings ran under it. So the right comparison does not exist yet.
- **One reading per unit.** The verdict stability study (`verdict-stability.md`) shows that repeat reviews agree on VERIFIED or not for 82% of pairs. Some of the 13 NEEDS_REVISION verdicts would change on a second reading.
- **The proposer saw scans, not the task.** A proposer told about agreement could write sharper hypotheses. We kept it blind, so that the explanations count as independent evidence of what the neurons do.

## Second attempts (#4058)

The late units failed in two ways, so each got a second attempt on its own record: the planner's `revise` follow-up, which names the failed gates. The pipeline was the same as in the first audits. Ranks 9 and 11 had their second records already, from 2026-11-19, and both stayed NEEDS_REVISION. The other seven ran on 2026-11-22.

| Rank | Unit | First reading | Second reading | Confidence | What changed |
| --- | --- | --- | --- | --- | --- |
| 3 | L19/N1274+ | NEEDS_REVISION (lookahead) | VERIFIED | 0.93 | the claim became retrospective |
| 8 | L22/N4567+ | NEEDS_REVISION (specificity, lookahead, confound) | REJECTED | 0.56 | lookahead passed, but 4 of 20 negatives |
| 15 | L19/N4688+ | NEEDS_REVISION (lookahead) | VERIFIED | 0.82 | the claim became retrospective |
| 20 | L22/N1532+ | NEEDS_REVISION (lookahead) | VERIFIED | 0.88 | retrospective, and only subjects able to act |
| 2 | L20/N4662+ | NEEDS_REVISION (sensitivity, confound) | VERIFIED | 0.95 | plural subjects, strong only in Romance languages |
| 10 | L19/N4551+ | NEEDS_REVISION (sensitivity, confound) | VERIFIED | 0.75 | the first token that marks a phrase plural |
| 13 | L23/N4102− | NEEDS_REVISION (sensitivity, confound) | VERIFIED | 0.82 | French -ent stems and a pronoun after "if" |

- **Six of seven verified.** With the second attempts, 13 of the top 20 are VERIFIED (65%, Wilson 95% interval 43–82%).
- **The layer split closed.** In layers 16–23, 8 of 12 are now VERIFIED (39–86%), against 2 of 12 at first reading. Layer 0 stays at 5 of 8 (31–86%). So the late units were not harder to explain. Their first claims were wrong in a way that one more attempt fixed.
- **Lookahead was the claim, not the unit.** Each of the four lookahead units now passes the lookahead gate as retrospective, and three are VERIFIED. Their weights still promote the agreeing verbs, and the explanations say so. The units read the subject's number. They don't measurably steer the next token on their own.
- **The failed holdouts were a narrower rule.** Each sensitivity unit fires on a narrower set than its first claim said. For example, rank 2 fires weakly on English plural subjects, which were all of its earlier failed holdouts. Rank 10 fires on the first token that marks plurality, so "laws" fires and "these laws" doesn't.
- **Rank 8 failed specificity.** Its proposer found that the unit is active on a text's first token alone, and most negatives start with an ordinary first token. Its earlier lookahead failure is gone.
- **Second attempts select.** A unit got a second attempt because its first failed, and the proposer saw the failed probes. So 13 of 20 is a rate after two attempts, not a first-reading rate to set against the 30.2% of random units.

## Does the explained set carry the signal together? (#6029, #8826)

The VERIFIED neurons of the circuit are explained one by one. Here we score them as one set, with the circuit's own test. The mean ablation, the 160 held-out pairs and the seed are the same as for the curve above. We score the set at three cuts of the audited top 100: the top 20, the top 50 and the top 100. Run on 2026-12-14 with `scripts/sva_circuit.py --explained`, after the neuron rows were refreshed on the same day. The rows are the `explained` rows of `sva-circuit.jsonl`, and each row names its cut in `audited`. A second run gave the same file, byte for byte.

At each cut, the explained set is the neurons of that cut with a VERIFIED pole. A neuron counts when any of its records is VERIFIED. The ablation acts on the neuron, so on both poles. Ranks 6 and 13 verified on their negative poles. The sets that the explained set is compared with:

- **Top by attribution:** the top neurons of the curve's ranking, as many as the explained set has.
- **Not VERIFIED:** the neurons of the cut with no VERIFIED pole.
- **Random, matched by layer:** 10 random sets with the same count per layer as the explained set, and none of its neurons.

| Cut | Set | Neurons | Faithfulness | Completeness |
| --- | --- | --- | --- | --- |
| Top 20 | Explained | 14 | 0.16 | 0.63 |
| | Top 14 by attribution | 14 | 0.14 | 0.54 |
| | Not VERIFIED | 6 | 0.02 | 0.76 |
| | Whole cut (from the curve) | 20 | 0.23 | 0.48 |
| | Random, matched by layer | 14 | 0.00 (−0.0005 to 0.0007) | 1.00 (0.999 to 1.001) |
| Top 50 | Explained | 30 | 0.29 | 0.56 |
| | Top 30 by attribution | 30 | 0.38 | 0.38 |
| | Not VERIFIED | 20 | 0.04 | 0.69 |
| | Whole cut (from the curve) | 50 | 0.52 | 0.32 |
| | Random, matched by layer | 30 | 0.00 (−0.001 to 0.001) | 1.00 (0.998 to 1.002) |
| Top 100 | Explained | 66 | 0.57 | 0.34 |
| | Top 66 by attribution | 66 | 0.77 | 0.22 |
| | Not VERIFIED | 34 | 0.07 | 0.66 |
| | Whole cut (from the curve) | 100 | 1.01 | 0.14 |
| | Random, matched by layer | 66 | 0.00 (−0.002 to 0.002) | 1.00 (0.996 to 1.006) |

- **The explained share grows with the number of explained neurons.** With 14, 30 and 66 explained neurons, the set alone keeps 16%, 29% and 57% of the metric. Ablated, it removes 37%, 45% and 66%. So the 66 VERIFIED neurons of the top 100 carry more than half of the agreement signal by themselves. By ablation, they carry two thirds of it.
- **The explained set is real circuit, not chance.** At every cut, the 10 matched random sets keep at most 0.2% of the metric, and ablated they change it by at most 0.6%. Every template agrees. At the top 100, faithfulness per template is 0.50 (simple) and 0.63 (across a prepositional phrase). It is 0.55 across a relative clause and 0.58 within one.
- **In the top 20, the explained set does as well as the top neurons by attribution.** It keeps more of the metric (0.16 against 0.14) and removes less (37% against 46%). The two sets share 8 of 14 neurons.
- **At the wider cuts, the top neurons by attribution carry more.** At the top 50, the top 30 keep 38% against the explained set's 29%. At the top 100, the top 66 keep 77% against 57%, and remove 78% against 66%. The explained set shares 18 of 30 and 40 of 66 neurons with them. So the units that are not VERIFIED include some of the strongest neurons of the circuit. Kept alone, these units carry little (2%, 4% and 7%). Their effect shows only together with the rest of the circuit.
- **The sets are not additive.** At the top 100, the explained 66 keep 57% and the other 34 keep 7%, but together they keep 101%. Ablated, they remove 66% and 34%, but together 87%. So the neurons depend on each other in the circuit, and partly stand in for each other. The same is true at the top 20 and the top 50.
- **The explained set spreads over the layers.** In the top 100, it has 14 neurons in layer 0, 15 in layers 1–15 and 37 in layers 16–23.
- **Changes from the run of 2026-12-03.** That run scored the top 20 only, with 13 VERIFIED neurons: faithfulness 0.13 and completeness 0.64. Rank 6 has verified since then, on its negative pole, so the top-20 set now has 14 neurons. Its rows are replaced.
- **Limits.** One seed of pairs, as for the curve, so there is no interval over pairs. Only the random sets have a spread. The VERIFIED units are the ones that verified after up to several attempts, so the explained set is not a random sample of the circuit. A unit that is not VERIFIED can still have a true explanation that failed a gate.

## Audits of ranks 21–100 (#6011)

Ranks 21–100 were audited so that the layer split rests on 100 units, not 20. Each targeted audit studied the pole whose sign matches the attribution, with `selection = "attribution"`. All 100 top units now have records, refreshed on 2026-12-14 (`scripts/sva_circuit.py --refresh`).

### Counts by layer for all 100

| Layer band | Units | First reading VERIFIED | Any attempt VERIFIED | Wilson 95% interval (any) | Mentions number | Mean attempts |
| --- | --- | --- | --- | --- | --- | --- |
| Layer 0 | 20 | 10 (50%) | 14 (70%) | 48–85% | 14 (70%) | 1.70 |
| Layers 1–15 | 21 | 4 (19%) | 15 (71%) | 50–86% | 17 (81%) | 2.67 |
| Layers 16–23 | 59 | 17 (29%) | 37 (63%) | 50–74% | 47 (80%) | 2.32 |
| All 100 | 100 | 31 (31%) | 66 (66%) | 56–75% | 78 (78%) | 2.27 |

- **66 of 100 units are VERIFIED** (66%, Wilson 95% interval 56–75%). Sixty-five verified on the attributed pole, and rank 6 (`L0/N255`) verified on its negative pole. Across ranks 21–100 alone, 52 of 80 are VERIFIED (65%, interval 54–75%). That is 8 of 12 in layer 0, 15 of 21 in layers 1–15 and 29 of 47 in layers 16–23.
- **The layer gap appears at first reading and closes with revisions.** On the attributed pole's first reading, layer 0 verified 10 of 20 (50%, interval 30–70%). Layers 1–15 verified 4 of 21 (19%, 8–40%), and layers 16–23 verified 17 of 59 (29%, 19–41%). Across all attempts, the three bands match within sampling error (70%, 71% and 63%). Deeper layers took more attempts on average (2.67 and 2.32 against 1.70 in layer 0).
- **78 of 100 explanations match the number pattern** (`NUMBER_WORDS`). Layer 0 has 14 of 20 (70%), layers 1–15 have 17 of 21 (81%) and layers 16–23 have 47 of 59 (80%). Across ranks 21–100 alone, 59 of 80 match (74%).

Per-layer counts for all 100 (VERIFIED / total, and explanations mentioning number):

| Layer | Units | VERIFIED | Mentions number | Layer | Units | VERIFIED | Mentions number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 20 | 14 | 14 | L14 | 2 | 0 | 1 |
| L1 | 1 | 1 | 1 | L15 | 3 | 2 | 3 |
| L3 | 1 | 1 | 0 | L16 | 8 | 6 | 8 |
| L4 | 2 | 1 | 1 | L17 | 7 | 4 | 6 |
| L5 | 1 | 1 | 1 | L18 | 8 | 4 | 8 |
| L6 | 3 | 2 | 2 | L19 | 4 | 3 | 3 |
| L7 | 2 | 2 | 2 | L20 | 5 | 3 | 5 |
| L9 | 4 | 3 | 4 | L21 | 7 | 6 | 4 |
| L11 | 1 | 1 | 1 | L22 | 8 | 6 | 8 |
| L13 | 1 | 1 | 1 | L23 | 12 | 5 | 5 |

Layers 2, 8, 10 and 12 have no neurons in the top 100.

### Early batch: ranks 21–25

Ranks 21–25 were the first five audited under protocol 0.10 on the shared weekly corpus for Qwen2.5-0.5B (`mixed-v8`, week 2026-W49):

| Rank | Unit | Verdict | Failed gates | Explanation, in short |
| --- | --- | --- | --- | --- |
| 21 | L20/N4712+ | NEEDS_REVISION | counterfactuals, lookahead | the stem of a finite verb with a singular subject |
| 22 | L16/N360+ | REJECTED | sensitivity, counterfactuals, confound | a finite main verb right after its subject |
| 23 | L23/N729+ | NEEDS_REVISION | sensitivity, confound | the first piece of a word that the tokenizer splits |
| 24 | L0/N4371+ | NEEDS_REVISION | specificity | a token list led by ' limit' and ' License' |
| 25 | L18/N3643− | NEEDS_REVISION | specificity, counterfactuals | a singular noun that "he" would refer back to |

- **No unit of ranks 21–25 verified at first reading.** Ranks 1–20 had 7 of 20. Five units can't show a difference: 0 of 5 has a Wilson 95% interval of 0–43%.
- **Three explanations match the number pattern** (`NUMBER_WORDS`). Rank 21 claims singular agreement on the verb, and rank 25 claims a singular masculine antecedent. Rank 22 matches only because its explanation quotes the "are" of "Here are". Rank 21 failed the lookahead gate, as four late units of the top 20 did at first reading. Its claim was lookahead, and the check measured the unit as retrospective.
- **The rest are not about number.** Rank 22 claims a verb slot, rank 23 a word split, and rank 24 a token list.

## Ranking by the sum of per-pair absolute scores (#8880)

AtP\* takes the absolute value of each prompt pair's estimate before it averages over pairs (its Equation 5, `docs/literature/atp-star.md`). Then effects of opposite sign on different pairs don't cancel. The ranking above sums signed scores over the 1,200 training pairs, and then takes the absolute value of the sum. We ranked the neurons by the mean of each pair's absolute score (summed over positions) instead. It came from the same integrated-gradient pass, on 2026-12-24 with `scripts/sva_per_pair.py`. The held-out pairs, the mean activations and the random sets are those of the first table. The rows are the `per_pair` rows of `sva-circuit.jsonl`. Reported, not gated. No rule changes.

| Neurons | Faithfulness: signed | Faithfulness: per-pair \|score\| | Completeness: signed | Completeness: per-pair \|score\| | Shared with signed top set | Random: faithfulness | Random: completeness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.07 | 0.07 | 0.59 | 0.59 | 10 | 0.00 | 1.00 |
| 20 | 0.23 | 0.25 | 0.48 | 0.48 | 19 | 0.00 | 1.00 |
| 50 | 0.52 | 0.67 | 0.32 | 0.29 | 45 | 0.00 | 1.00 |
| 100 | 1.01 | 0.96 | 0.13 | 0.15 | 87 | 0.00 | 1.00 |
| 200 | 1.06 | 1.02 | 0.08 | 0.08 | 156 | 0.00 | 1.00 |
| 500 | 1.14 | 1.02 | 0.04 | 0.03 | 342 | 0.00 | 1.00 |
| 1,000 | 1.13 | 0.88 | 0.03 | 0.03 | 590 | 0.00 | 1.00 |
| 2,000 | 1.13 | 0.85 | 0.02 | 0.02 | 1,070 | 0.00 | 0.99 |
| 5,000 | 1.08 | 1.08 | 0.02 | 0.02 | 2,534 | 0.00 | 0.97 |

- **The two rankings pick almost the same neurons at the sizes that matter.** 87 of the top 100 are shared, and 156 of the top 200. Both curves keep all of the metric at 100 neurons (faithfulness 1.01 and 0.96), and both leave the random sets at 0.00.
- **The per-pair ranking is better at 50 neurons and not above it.** Faithfulness is 0.67 against 0.52 there, and completeness 0.29 against 0.32. At 100 to 500 neurons the two are within 0.12 of each other, and the signed ranking is higher at 500 (1.14 against 1.02). At 1,000 and 2,000 the per-pair sets are lower (0.88 and 0.85 against 1.13). So cancellation across pairs does not cost the signed ranking at these sizes. The paper's reason for the absolute value is a ranking over single pairs and over many components, which this circuit task is not.
- **Completeness is the same.** It differs by at most 0.03 at every size.

This is one model, one run and one seed, with no intervals. A difference of 0.1 to 0.2 in faithfulness may be inside the spread between draws of the 160 held-out pairs.

## Limits

- **One model, one run, one seed.** There are no intervals. With 40 held-out pairs per template, the circuit scores are means over 160 prompts.
- **Integrated gradients, not RelP.** The paper finds RelP better at small N. A better attribution could reach faithfulness 1 with fewer neurons.
- **Neurons, not neuron–position pairs.** A circuit neuron is kept or ablated at every position. A circuit over positions could be smaller.
- **The metric is one verb pair.** ` is` against ` are`. Other verbs aren't tested, so a neuron that is specific to that pair would look like an agreement neuron.
- **Tokens differ between the prompts.** The corruption changes the noun token, so the layer-0 neurons carry the token's identity, not only its number. The paper's templates have the same property.
- **No figure.** The environment has no plotting library, so the curves are in the table above.

## Follow-ups

- Audit the circuit's top neurons with the registry's protocol, as targeted draws (#3656, done above).
- Restate the four lookahead failures as retrospective (#4058, done above), and audit ranks 21–100 (#6011, done above).
- Score the VERIFIED set together (#6029), and again over the audited top 100 (#8826), both done above.
- Use the circuit as the ground truth for grammatical number as a labelled concept (#3224).
- Repeat with RelP once #3582 has it.
