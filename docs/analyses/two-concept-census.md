# Do claims fail because they name one concept of two?

Run on 2026-12-03 for issue #3216, with `scripts/two_concept_census.py`. The rows are in `two-concept-census.jsonl`, one per experiment record. The hand labels are in `two-concept-labels.jsonl`, one row per labelled record. `set` names the sample, and the agent agent-980f6c4e (Claude Opus 5.5) labelled them. Reported, not gated.

**Registry read:** commit `5376a5057` (2026-12-03), 5,405 records.

The question: a pole can have two unrelated concepts, and the context selects which one applies (for example marine things and golf things). Issue #3216 asks if the protocol must allow such a claim. The maintainer chose to measure first. How many REJECTED and NEEDS_REVISION records fail because the claim names only one of the two concepts? And how do claims that name two concepts do today?

## Method

- **Data.** Every record in `wiki/experiments/`: 1,518 VERIFIED, 2,594 NEEDS_REVISION and 1,293 REJECTED. No model ran.
- **Failure shape.** The script reads the specificity and sensitivity gates of each failed record. "Too narrow" means that specificity failed and sensitivity passed: the unit fired on hard negatives that the claim excludes. A second concept that the claim does not name fails in this shape. A failed hard negative is "strong" when its activation is at least 0.5 of the record's `max_activation`.
- **Sample of too-narrow failures.** The script's pool is the too-narrow records with two or more strong failed hard negatives. The agent took 20 of them at random (seed 3216). For each, it read the claim and the strong failed probes, and gave one of four labels:
  - The failed probes share a second, unrelated concept.
  - They fit one broader concept.
  - The token fires whatever the context.
  - They share no pattern.
- **Claims that name two concepts.** A regular expression (`TWO_CONCEPT` in the script) finds claims with words such as "two jobs" or "polysemantic". The agent read all 117 hits and gave each one of four labels:
  - The claim names two or more jobs.
  - It names two concepts and the context that selects each.
  - It names a second job only to leave it out.
  - The hit is false.
- **Repairs.** Some units have a failed record right before their first VERIFIED record. For each, the script compares the claim form of the two records: one concept or two, by the regular expression.

## Results

| Measure | Count |
| --- | --- |
| Failed records | 3,887 |
| Too narrow (specificity failed, sensitivity passed) | 2,238 |
| Too narrow, with two or more strong failed hard negatives | 1,346 |
| Of 20 sampled from those, an unnamed unrelated second concept | 0 |
| Of the 20, one broader concept | 11 |
| Of the 20, the token fires whatever the context | 6 |
| Of the 20, no shared pattern | 3 |
| Claims that name two or more jobs (hand-checked) | 63 |
| Of those, VERIFIED | 20 (32%) |
| All records, VERIFIED | 1,518 (28%) |
| Claims that name two concepts and the context that selects each | 7 (4 VERIFIED) |
| Repairs that added a second concept (one → two) | 10 of 367 |
| Repairs that dropped one (two → one) | 8 of 367 |

- **Failures from a missed second concept are rare.** Most failed claims are too narrow. But in the sample of 20, the strong misfires never shared a second, unrelated concept. With 0 of 20, the upper 95% bound is about 15% of the 1,346 records (rule of three). Two causes are common. Often the claim is narrower than one broader concept. Or the claim says that the context gates a token, but the token fires in any context.
- **Two-concept claims already pass.** The protocol does not forbid them, and they do not do worse. Of the 63 claims that name two or more jobs, 32% got a VERIFIED verdict, against 28% for all records. The proposer writes the claim, and the reviewer writes probes for each job.
- **The issue's case occurs, and it passes.** Seven records claim two unrelated concepts with the context that selects each. Four of them got a VERIFIED verdict. Two examples:
  - `EleutherAI--pythia-70m/L5/N896-positive` claims cars and driving, and music. Its first record was NEEDS_REVISION. One failed hard negative was the golf sense of "drive" ("He hit a long drive down the fairway"). Its third record got a VERIFIED verdict.
  - `EleutherAI--pythia-70m/L1/N706-positive` claims physical sites (parking lot, bus stop) when the sentence describes a place, and a set of word-completing pieces. It got a VERIFIED verdict at specificity 0.90 and sensitivity 1.0.
- **Repairs seldom add a second concept.** Of 367 units that went from a failed record to VERIFIED, 10 added a second concept and 8 dropped one.

## What it means for #3216

The numbers do not support a schema change (option 2 on the issue). A missed second concept causes few failures, and two-concept claims pass under today's rules. So the change is guidance only (option 1). The proposer may claim two concepts when it states the context that selects each. The reviewer then writes holdouts and hard negatives for each concept. It also writes a probe in which the context selects the other concept. The N896 golf probe is an example of that probe.

## Limits

- **The sample is small.** 20 records give a wide bound. A sample of 100 would bring the bound under 3%.
- **The screen is lexical.** It misses claims that join two concepts without its words. An example is N896's VERIFIED claim, "the cars-and-driving and music-instruments/genres word field". So 63 is a lower bound.
- **One agent labelled.** No second labeller checked the labels.
- **The records do not keep per-token activations of probes.** So a label reads the probe text, not the token that fired.
