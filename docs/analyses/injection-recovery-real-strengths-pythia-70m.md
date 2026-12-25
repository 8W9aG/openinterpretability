# Injection recovery at real pole strengths on pythia-70m

Run on 2026-12-25 for issue #15660, part of #9046, with `scripts/injection_recovery.py plan --real-strengths --model EleutherAI/pythia-70m`. One row per unit is in `injection-recovery-real-strengths-pythia-70m.jsonl`, and the counts are in `injection-recovery-real-strengths-pythia-70m.json`. Reported, not gated.

This is the second model of the run that `injection-recovery-real-strengths.md` started on GPT-2. The method is the same. Each synthetic unit draws its active strengths from the histogram of one real pythia-70m pole. There is no jitter and no noise.

## Method

- **The plan.** 16 synthetic units (5 lexical, 5 contextual, 4 conjunctive, 2 polysemantic) and 4 real draws, shuffled under opaque names `u00`–`u19`. The units are hosted in pythia-70m (6 layers). The number of labelled tokens in the scan corpus runs from 57 to 15,589 of 216,749.
- **Pipeline.** One `neuron-proposer` (`claude-opus-5-6`), one `neuron-reviewer` (`claude-sonnet-5-5`), one round of the probe-token check, the decision rule of `null_calibration.review_probes`, and one blind `explanation-judge` (`claude-haiku-5-5`) for each synthetic unit. The real units were not judged.

## Result

**12 of 16 synthetic units were VERIFIED (75.0%, 95% Wilson interval 50.5–89.8), and 9 of them with an explanation that names the rule (56.2%, 33.2–76.9).** On GPT-2 the same run gave 16 of 16 and 14 of 16. The judge rated 12 explanations *match*, 4 *partial* and 0 *miss*. Of the 4 real draws, 3 were VERIFIED and 1 (u09) got NEEDS_REVISION.

| Group | Units | VERIFIED | VERIFIED with a *match* |
| --- | --- | --- | --- |
| all synthetic | 16 | 12 (75.0%, 50.5–89.8) | 9 (56.2%, 33.2–76.9) |
| lexical | 5 | 4 (80.0%, 37.6–96.4) | 3 (60.0%, 23.1–88.2) |
| contextual | 5 | 3 (60.0%, 23.1–88.2) | 3 (60.0%, 23.1–88.2) |
| conjunctive (AND) | 4 | 3 (75.0%, 30.1–95.4) | 2 (50.0%, 15.0–85.0) |
| polysemantic (OR) | 2 | 2 (100%, 34.2–100) | 1 (50.0%, 9.5–90.5) |
| sparser half | 8 | 5 (62.5%, 30.6–86.3) | 4 (50.0%, 21.5–78.5) |
| denser half | 8 | 7 (87.5%, 52.9–97.8) | 5 (62.5%, 30.6–86.3) |

The denser half does better than the sparser half, but not by a margin that 16 units can show (Fisher one-sided p = 0.28). The full breakdown by noise level and by number of conditions is in the JSON file. The noise level has no meaning here, because the strengths come from the pole's histogram.

### The four failures

All four failed the `specificity` gate and only that gate, except u15, which also failed `beats_confound_baseline`. Their sensitivity was 1.0.

| Unit | Rule | Specificity | Judge |
| --- | --- | --- | --- |
| u03 | any token inside double quotes | 0.78 | match |
| u12 | digits after a comma inside an open round bracket | 0.69 | match |
| u15 | a closing round or square bracket | 0.37 | match |
| u18 | the token after Mr, Mrs, Ms or Dr | 0.50 | partial |

Three of the four explanations name the rule. The proposer found the rule, but its explanation also predicted activity on texts where the unit is silent. u15 and u18 each claim a weak background activity on ordinary passages of about 12 or more words. The reviewer's negatives did not show that background. I did not test why. u18 is the sparsest unit of the run (0.03% of tokens).

### The four *partial* ratings

- u01 (digit tokens): the explanation says "any text containing a digit character", wider than the rule, which needs a token of digits only.
- u08 (after a title, or inside round brackets): names only the round-bracket half.
- u17 (a number inside round brackets): limits spelled-out numbers to one to twelve.
- u18: see above.

The review tests the stated hypothesis, so VERIFIED does not show that the explanation is complete. The same kind of miss occurred on GPT-2.

### The real draws

u02, u14 and u19 were VERIFIED. u09 got NEEDS_REVISION on `specificity` (0.75). u14 had a self-check specificity of 0.63 when its proposer wrote it, which is below the gate, and still passed the reviewer's probes. These are random unstudied neurons, so no rule is known. Their outcomes are not part of the completeness.

## Deviations and limits

- **The blinding leaked in the proposers' tool.** `scripts/measure_unit.py` picks the study from a directory name, and its comment named the study type. Several proposers said that they saw it. They could not see the plan, so they did not know which units are synthetic. This PR changes the comment to a neutral one. The comment for the earlier studies had the same leak, and the GPT-2 run has it too.
- **The plan path.** The plan and the unit files were kept in a folder named for this study, so that `measure_unit.py` could resolve the study. The default plan path of the tools was overwritten for this run and restored after it.
- **Probes cut to 30.** Seven reviewers (u00, u03, u04, u11, u16, u17, u18) wrote 31 probes, over the schema's limit of 30. I removed the last probe of each. It was a hard negative with `expected_active: False`. The probe-token check of u01 added a 31st probe, and I removed it the same way.
- **19 hard negatives and 11 holdouts.** u12, u14 and u15 have this split, not 20 and 10.
- **One round of the probe-token check.** Part A allowed 3. The loop's runner uses one (`TOKEN_CHECK_ROUNDS`). Reviewers rewrote probes in 9 units after that round (u01, u02, u03, u09, u10, u14, u16, u17, u19), and those rewrites were not checked again.
- **The proposers could not run `open-interpretability measure`.** They measured only through `scripts/measure_unit.py`, so most units have no `drafts_considered`. For u03 and u07 the proposers saw that this script and the harness gave different numbers.
- **Small counts.** Sixteen units give intervals about 35 points wide at this rate. The run does not give a rate for real neurons, which are not rules.
- **Left to do.** The Qwen2.5-0.5B run (#15660), then the corrected rate with its uncertainty (#15661).

## Reproduce

```bash
uv run python scripts/injection_recovery.py plan --real-strengths --model EleutherAI/pythia-70m
uv run python scripts/injection_recovery.py scan
# each step after the scan as in injection-recovery.md: proposers, submit, reviewers,
# the probe-token check, measure, judge-prompts and the judges
uv run python scripts/injection_recovery.py report > docs/analyses/injection-recovery-real-strengths-pythia-70m.jsonl
uv run python scripts/injection_recovery.py summary > docs/analyses/injection-recovery-real-strengths-pythia-70m.json
```
