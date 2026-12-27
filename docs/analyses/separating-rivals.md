# Do corrupted prompts that separate a rival route change an answer verdict?

Run on 2026-12-24 for issue #15122, with `scripts/separating_rivals.py`. The rows are in `separating-rivals.jsonl`. An answer experiment patches its route from corrupted prompts. The claim and a rival route can predict the same new answer on such a prompt, and then the patch does not tell them apart. The reviewer now names the strongest rival, and writes at least one corrupted prompt on which the two predict different answers. This page reviews the three VERIFIED claims again with such prompts.

**Answer.** Two of the three verdicts change, from VERIFIED to REJECTED: " sky" and " days" on pythia-70m. The rival does not cause either change. On both separating prompts, the model gives the claim's answer, and the patched route moves towards it and away from the rival's. The third claim, " ball" on Qwen2.5-0.5B, stays VERIFIED, but its rival is still open. The model gives the rival's answer on its separating prompt. It also does so on the prompt that #15122 proposes, and that prompt would reject the claim.

## Method

- **Claims.** The three claims with a VERIFIED record under `wiki/answers/`. The records of " sky" and " days" used answer rule 1.0, and the record of " ball" used rule 1.1.
- **Reviewers.** One fresh `answer-reviewer` agent (claude-sonnet-5-6) for each claim. It saw the claim and no measure. It wrote 23 or 24 prompts and 3 corrupted prompts, one of them separating.
- **The prompt of the issue.** #15122 proposes one separating prompt for " ball". It is measured in a second set for that claim, with the prompts and two corrupted prompts of the recorded reviewer. Its author knew the record, so it is not blind.
- **Rule.** Every set is judged under the current rule, 1.2. Each run keeps the record's own seed, so the random sets are the same. On the proposer's corrupted prompt, each route's share equals the recorded one.
- **No record.** These runs write nothing to the registry. The recorded verdicts stand.

## Results

| Claim | Prompt set | Verdict now | Failed gates |
| --- | --- | --- | --- |
| " sky" | New reviewer | REJECTED | `patching_null` |
| " days" | New reviewer | REJECTED | `patching`, `probes` (17 of 23) |
| " ball" | New reviewer | VERIFIED | none |
| " ball" | Prompt of #15122 | REJECTED | `patching`, `patching_null` |

**Table 1.** Each claim under rule 1.2 with its new prompts.

| Claim | Separating prompt | Claim predicts | Rival predicts | Model gives | Claim's answer after the patch | Rival's answer after the patch |
| --- | --- | --- | --- | --- | --- | --- |
| " sky" | The fish rises in the | " water" | " sky" | " water" | +2.01 | −2.25 |
| " days" | A week has seven nights and a year has twelve | " nights" | " months" | " nights" | +6.20 | −0.78 |
| " ball" | Mary has a blue ball and John has a red kite. John has a red | " kite" | " ball" | " ball" | +6.85 | −0.35 |
| " ball" (#15122) | Mary has a blue ball and John has a red kite. Mary has a red | " kite" | " ball" | " ball" | +5.16 | −0.18 |

**Table 2.** The change in each predicted answer's log-probability, in nats, when the route is patched from the separating prompt.

- **" sky" fails for an older reason.** Random sets already move the answer too much on the proposer's own prompt. The 75th percentile of their share is 0.143, and the limit is 0.1. Rule 1.0 gated the mean, so the record passed. With these random sets, rule 1.1 rejects it whoever the reviewer is. The level on the three new prompts is higher still, from 0.24 to 0.50.
- **" days" fails on the new prompts, but not to the rival.** The route carries 0.42 of the gap from the separating prompt, and 0.35 from "A week has seven days and a year has a". The limit is 0.5. Yet after the patch from the separating prompt, the model's top token is " nights", as the claim predicts. The claim's copy survives this rival. The route is not complete enough for the gate, and the claim gets 6 of 23 prompts wrong.
- **" ball" passes, and its rival stays.** The patch raises " kite" by 6.85 nats, but " kite" starts at −9.42. The top token stays " ball". The model also gives " ball" on the separating prompt itself. So the prompt can't show that the route follows the colour. The claim allows for this. It says that the first-listed object dominates when the cued object does not come first.

## Under answer rule 1.3

The maintainer chose both changes that this page names (#15476). Answer rule 1.3 leaves a separating prompt out of the patching gates when the model does not give the claim's answer on it. It also adds the gate `separation`: on a separating prompt that the model follows, the patch must raise the claim's answer more than the rival's. Table 3 judges the same stored measures under rule 1.3. No model ran again.

| Claim | Prompt set | Rule 1.2 | Rule 1.3 | Failed gates under 1.3 |
| --- | --- | --- | --- | --- |
| " sky" | New reviewer | REJECTED | REJECTED | `patching_null` |
| " days" | New reviewer | REJECTED | REJECTED | `patching`, `probes` |
| " ball" | New reviewer | VERIFIED | NEEDS_REVISION | `separation` |
| " ball" | Prompt of #15122 | REJECTED | NEEDS_REVISION | `separation` |

**Table 3.** Each prompt set under both rules.

The two sets for " ball" now give the same verdict for the same reason: the route carries the answer, and the rival is still open. The other two claims pass `separation`, and fail the gates that they failed before.

## Limits

- **One reviewer for each claim.** Another reviewer can name another rival, and can write a prompt with another verdict. The two sets for " ball" show it.
- **A small gap makes a share unstable.** On the two separating prompts of " ball", the answer's log-probability falls by only 0.65 and 0.39 nats. The share divides by that fall. The rejection with the prompt of #15122 rests on such a share, 0.46.
- **The gates measure the original answer only.** They can reject a claim on a prompt where the model does not give the claim's answer. Such a prompt says little about the route. The new reading shows when that happens, but no gate uses it.

## What this meant for the rule

The reading adds information that the verdict lacks. It clears " sky" and " days" of their named rivals, and it shows that the pass of " ball" does not rule out its rival. A rule can use it in two ways. It can leave a separating prompt out of the gates when the model does not give the claim's answer there. It can also require the patched run to favour the claim's answer over the rival's. Either change needs a new `ANSWER_PROTOCOL_VERSION`. The maintainer chose both, as rule 1.3.
