# Claude Haiku in place of Muse as the reviewer

Run on 2026-12-14 for issue #13183, with `scripts/reprobe_verdicts.py`. The sample is in `haiku-reviewer/sample.json`, the Haiku probe sets are in `haiku-reviewer/probes/`, and the rows are in `haiku-reviewer.jsonl`, one per record. Reported, not gated.

The question: Meta deprecates Muse (`muse-spark-1.3-contributor`) on or about 2026-12-16, and the maintainer chose Claude Haiku 5.5 as the default reviewer in its place (#13183). On units with a known verdict, are Haiku's probe sets worse than Muse's at keeping a verdict, or at the label checks?

## Method

- **Records.** The 30 Pythia-70m records of the #10661 sample (`reprobe-verdicts/sample.json`): 18 VERIFIED and 12 REJECTED. Each is a pole's newest record that Muse reviewed under protocol 0.10 or 0.11. `haiku-reviewer/sample.json` is that sample with the other models' records left out.
- **Haiku probe sets.** For each record, `review --audit-file <record> --emit-prompt` wrote today's reviewer prompt. A Claude Code session answered it through the loop's own path, `ask --provider haiku --agent neuron-reviewer`. Then one token-check round followed, `review --check-probes` and a new `ask` session for the check prompt, as `draw_review.py` does it. All 60 sessions used claude-haiku-5-5 only. Claude Code put their cost at $0.94 in total, about $0.03 for each probe set with its check.
- **Muse probe sets.** The new Muse sets of #10661 (`reprobe-verdicts/probes/`), for the same records. Muse wrote them from the prompt of 2026-12-09 and had one token-check round.
- **Decision.** `reprobe_verdicts.py measure` runs the review's own decision, `evaluate_submission`, with the record's submission, policy and reviewer name, in the revision and dtype that the record pins. It runs once on the record's own probes (the control) and once on the Haiku set. The comparison is paired: each record has a Haiku set and a Muse set.
- **Interval.** Wilson 95%. Paired differences use a two-sided sign test on the records where the two reviewers disagree.

## Results

**All 30 controls reproduce the recorded status.**

| Recorded | Same status on the Haiku set | Same status on the Muse set | Haiku's other outcomes |
| --- | --- | --- | --- |
| VERIFIED | 11 / 18 = 61% [39%, 80%] | 9 / 18 = 50% | 7 NEEDS_REVISION |
| REJECTED | 6 / 12 = 50% [25%, 75%] | 6 / 12 = 50% | 5 NEEDS_REVISION, 1 VERIFIED |

- **The two reviewers are not different on this sample.** They disagree on hold-or-not for 14 of 30 records. In 8, Haiku's set keeps the verdict and Muse's doesn't, and in 6 the opposite (sign test p = 0.79). For the VERIFIED records the split is 6 to 4 (p = 0.75). The 14 disagreements are about as many as the 15 records where Muse's new set changed Muse's own recorded verdict (`reprobe-verdicts.md`).
- **One REJECTED record became VERIFIED on the Haiku set.** It is `EleutherAI--pythia-70m/L1/N92-positive`. Its specificity on the Haiku set is exactly at the gate (margin 0.0), and its sensitivity is 0.2 above it. On the Muse set the record failed specificity by 0.3. Muse turned no REJECTED record of 20 into VERIFIED in #10661. One in 12 is not evidence that Haiku is softer, but it is the outcome to watch.
- **Haiku's hard negatives break explanations a little less often.** Of the gate failures on the new sets, specificity fails in 14 Haiku sets and 18 Muse sets, and `beats_confound_baseline` in 11 and 15. Sensitivity fails in 4 Haiku and 3 Muse sets. These counts overlap the same records, and the differences are within the noise above.
- **Haiku wrote enough distinct hard negatives every time.** `enough_hard_negatives` failed in 3 Muse sets and in no Haiku set.
- **Label checks.** The token check flagged from 4 to 20 of each Haiku set's 30 labels for a full check, and a Haiku session answered each check. 28 sets kept 30 probes after the check, and 2 kept 29.
- **One answer file was not valid JSON.** After the token check, one Haiku set (`EleutherAI--pythia-70m-L2-N1238-positive`) ended with a stray `</content>` line. This analysis removed that line before the decision. In the loop, `review --probes` would refuse the file, so the run stops. It would not record a wrong verdict.

## A bug that this comparison found

The first Haiku session wrote its probes with Sonnet. `providers.claude_env` set the model names (`ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_*_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`) only for a profile with a `base_url`. The `haiku` profile has none, so the `neuron-reviewer` subagent used the `model: sonnet` of its frontmatter, and `ask` still printed `external/claude-haiku-5-5`. The fix sets the model names for every profile. Each probe set above came after the fix. No record that names `external/claude-haiku-5-5` as its reviewer landed between #13312 and the fix.

## What it means

On 30 Pythia-70m records, Haiku's probe sets keep or break the recorded verdicts as often as Muse's do. Its sets pass the label and hard-negative checks. This sample doesn't show Haiku to be a worse reviewer than Muse, so it can take Muse's place. The one REJECTED-to-VERIFIED change, at a gate's edge, is a reason to keep measuring Haiku's reviews after the change.

## Limits

- **Small sample, one model.** 30 records, all Pythia-70m. A difference of 20 points in hold rate would not show at this size.
- **Different prompts and dates.** Muse's sets answered the prompt of 2026-12-09, Haiku's the prompt of 2026-12-14. The decision uses each record's own policy, so the gates are the same.
- **One set per record and reviewer.** The reviewers' own rerun noise is about as large as the differences here (`verdict-stability.md`).
- **Cost from Claude Code.** The cost is Claude Code's own figure from each session's result. The token files that `ask` writes are not reliable for this run. Five sessions ran at once in one folder, and `ask` also wrote each check session's usage to other probe sets' usage files.
