# Injection recovery at real pole strengths

Run on 2026-12-25 for issue #15660, part of #9046, with `scripts/injection_recovery.py plan --real-strengths`. One row per unit is in `injection-recovery-real-strengths.jsonl`, and the counts are in `injection-recovery-real-strengths.json`. Reported, not gated.

The question: does the completeness of `injection-recovery.md` (#3565) change when the synthetic units fire at the strengths of real neurons? Part A gave each active token a strength between 0.5 and 1.5. It also added half-normal noise. `real-pole-strengths.md` (#9046, step 1) measured how strong the real GPT-2 poles are. In this run each synthetic unit draws its active strengths from the histogram of one real GPT-2 pole. There is no jitter and no noise.

## Method

The method is that of `injection-recovery.md`. Only the strengths differ.

- **The plan.** Same design as Part A: 16 synthetic units (5 lexical, 5 contextual, 4 conjunctive, 2 polysemantic) and 4 real draws, shuffled under opaque names `u00`–`u19`. The plan stayed outside the repository. Each synthetic unit has a real GPT-2 pole as its source, so its strengths follow that pole's histogram. The number of labelled tokens in the scan corpus runs from 54 to 16,777 of 228,247.
- **Pipeline.** One `neuron-proposer` (`claude-opus-5-6`), one `neuron-reviewer` (`claude-sonnet-5-5`), one round of the probe-token check, the decision rule of `null_calibration.review_probes`, and one blind `explanation-judge` (`claude-haiku-5-5`) for each synthetic unit. The real units were not judged.

## Result

**16 of 16 synthetic units were VERIFIED (100%, 95% Wilson interval 80.6–100), and 14 of them with an explanation that names the rule (87.5%, 64.0–96.5).** Part A had 15 of 16 and 14 of 16. The judge rated 14 explanations *match*, 2 *partial* and 0 *miss*. Of the 4 real draws, 1 was VERIFIED and 3 got NEEDS_REVISION, as in Part A.

| Group | Units | VERIFIED | VERIFIED with a *match* |
| --- | --- | --- | --- |
| all synthetic | 16 | 16 (100%, 80.6–100) | 14 (87.5%, 64.0–96.5) |
| lexical | 5 | 5 (100%, 56.6–100) | 4 (80.0%, 37.6–96.4) |
| contextual | 5 | 5 (100%, 56.6–100) | 5 (100%, 56.6–100) |
| conjunctive (AND) | 4 | 4 (100%, 51.0–100) | 4 (100%, 51.0–100) |
| polysemantic (OR) | 2 | 2 (100%, 34.2–100) | 1 (50.0%, 9.5–90.5) |
| sparser half | 8 | 8 (100%, 67.6–100) | 8 (100%, 67.6–100) |
| denser half | 8 | 8 (100%, 67.6–100) | 6 (75.0%, 40.9–92.9) |

The full breakdown by noise level and by number of conditions is in the JSON file. The noise level has no meaning here, because the strengths come from the pole's histogram.

### What changed against Part A

- **The one failure of Part A did not recur.** u16 of Part A, "any token inside double quotation marks", failed on four reviewer probes that were labelled inactive after the closing quote. In this run the same rule (u16) was VERIFIED. The review step is the same, so this is a difference of the reviewer's probes, not of the strengths. One unit can't separate the two.
- **Real strengths did not make recovery harder.** With 16 units the data can't show a small change. A drop of 20 points or more is unlikely: the lower bound of the interval is 80.6%.
- **The two *partial* ratings.** u18 (digit tokens) is explained as "any token that contains a digit", wider than the rule, which needs a token of digits only. u19 (after a title, or inside round brackets) names only the bracket half. Part A had the same kind of miss. The review tests the stated hypothesis, so VERIFIED does not show that the explanation is complete.

### The real draws

u14 was VERIFIED. u03, u10 and u17 got NEEDS_REVISION, all on `specificity` (0.5, 0.55 and 0.65), and u03 and u10 also on `beats_confound_baseline`. These are random unstudied neurons, so no rule is known. Their outcomes are not part of the completeness.

## Deviations and limits

- **Probes cut to 30.** Seven reviewers (u05, u06, u07, u09, u11, u15, u17) wrote 31 probes, over the schema's limit of 30. I removed the last probe of each. It was a hard negative with `expected_active: False`. u14 and u19 have 19 hard negatives and 11 holdouts, not 20 and 10.
- **One round of the probe-token check.** Part A allowed 3. The loop's runner uses one (`TOKEN_CHECK_ROUNDS`). Reviewers rewrote probes in 12 units after that round, and the rewrites of u03, u06, u13, u17 and u19 were not checked again.
- **The proposers could not run `open-interpretability measure`.** They measured only through `scripts/measure_unit.py`, so most units have no `drafts_considered`. The proposer of u17 ran a short Python script to compute scores. All readings of the unit still came from `measure_unit.py`.
- **GPT-2 only.** The issue also asks for pythia-70m and Qwen2.5-0.5B. Those runs, and the corrected rate with its uncertainty (#15661), come next.
- **Small counts.** Sixteen units give intervals about 20 points wide. The run shows that real strengths don't break the pipeline for these 16 rules. It does not give a rate for real neurons, which are not rules.

## Reproduce

```bash
uv run python scripts/injection_recovery.py plan --real-strengths
uv run python scripts/injection_recovery.py scan
# each step after the scan as in injection-recovery.md: proposers, submit, reviewers,
# the probe-token check, measure, judge-prompts and the judges
uv run python scripts/injection_recovery.py report > docs/analyses/injection-recovery-real-strengths.jsonl
uv run python scripts/injection_recovery.py summary > docs/analyses/injection-recovery-real-strengths.json
```
