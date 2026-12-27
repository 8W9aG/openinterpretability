# Injection recovery at real pole strengths on Qwen2.5-0.5B

Run on 2026-12-25 for issue #15660, part of #9046, with `scripts/injection_recovery.py plan --real-strengths --model Qwen/Qwen2.5-0.5B`. One row per unit is in `injection-recovery-real-strengths-qwen2.5-0.5b.jsonl`, and the counts are in `injection-recovery-real-strengths-qwen2.5-0.5b.json`. Reported, not gated.

This is the third model of the run that `injection-recovery-real-strengths.md` started on GPT-2, after `injection-recovery-real-strengths-pythia-70m.md`. The method is the same. Each synthetic unit draws its active strengths from the histogram of one real Qwen2.5-0.5B pole. There is no jitter and no noise.

## Method

- **The plan.** 16 synthetic units (5 lexical, 5 contextual, 4 conjunctive, 2 polysemantic) and 4 real draws, shuffled under opaque names `u00`–`u19`. The units are hosted in Qwen2.5-0.5B (24 layers). The scan ran on a GPU.
- **Pipeline.** One `neuron-proposer` (`claude-opus-5-6`), one `neuron-reviewer` (`claude-sonnet-5-5`), one round of the probe-token check, the decision rule of `null_calibration.review_probes`, and one blind `explanation-judge` (`claude-haiku-5-5`) for each synthetic unit. The real units were not judged.

## Result

**All 16 synthetic units were VERIFIED (100%, 95% Wilson interval 80.6–100), and 13 of them with an explanation that names the rule (81.2%, 57.0–93.4).** On GPT-2 the same run gave 16 of 16 and 14 of 16. On pythia-70m it gave 12 of 16 and 9 of 16. The judge rated 13 explanations *match*, 3 *partial* and 0 *miss*. Of the 4 real draws, 3 were VERIFIED and 1 (u14) got NEEDS_REVISION.

| Group | Units | VERIFIED | VERIFIED with a *match* |
| --- | --- | --- | --- |
| all synthetic | 16 | 16 (100%, 80.6–100) | 13 (81.2%, 57.0–93.4) |
| lexical | 5 | 5 (100%, 56.6–100) | 4 (80.0%, 37.6–96.4) |
| contextual | 5 | 5 (100%, 56.6–100) | 4 (80.0%, 37.6–96.4) |
| conjunctive (AND) | 4 | 4 (100%, 51.0–100) | 4 (100%, 51.0–100) |
| polysemantic (OR) | 2 | 2 (100%, 34.2–100) | 1 (50.0%, 9.5–90.5) |
| sparser half | 8 | 8 (100%, 67.6–100) | 8 (100%, 67.6–100) |
| denser half | 8 | 8 (100%, 67.6–100) | 5 (62.5%, 30.6–86.3) |

No unit failed, so there is no difference by density to test (Fisher p = 1.0). The full breakdown by noise level and by number of conditions is in the JSON file. The noise level has no meaning here, because the strengths come from the pole's histogram.

### The three *partial* ratings

- u08 (the token after a comma): the explanation adds exclusions that the rule does not have. It predicts no activity after a comma that sits on a closing quote or bracket, and after a full-width comma.
- u18 (digit tokens): the explanation says that any text with a digit character fires, and it counts digits glued to letters (mp3, H2O, x1). The rule needs a token of digits only.
- u19 (a title or an open round bracket): it names only the round-bracket half. It also adds an exclusion for one-token fused arguments such as f(x).

The review tests the stated hypothesis, so VERIFIED does not show that the explanation is complete. The same kind of miss occurred on GPT-2 and pythia-70m.

### The real draws

u03, u10 and u17 were VERIFIED. u14 got NEEDS_REVISION on `lookahead_consistent`, with a sensitivity of 0.7. These are random unstudied neurons, so no rule is known. Their outcomes are not part of the completeness.

## Deviations and limits

- **The blinding leaked in the proposers' tool.** `scripts/measure_unit.py` picks the study from a directory name, and its docstring and its study table still name the study as an injection-recovery study. Several proposers (among them u02, u04, u13 and u19) said that they read it. They could not see the plan, so they did not know which units are synthetic. The pythia-70m run had the same leak.
- **The plan path and the old run.** The plan and the unit files sit under the study folder `exchange/p3565`. The pythia-70m run's files were moved aside first, because the scan skipped units that already had evidence. The scan ran past the foreground time limit of the tool, was stopped at 12 of 20 units, and was run again. It resumes at the units without evidence, so every unit has one scan.
- **Probes cut to 30.** Ten reviewers (u00, u01, u05, u06, u07, u11, u12, u13, u15, u18) wrote 31 or 32 probes, over the schema's limit of 30. I removed the last probes with `expected_active: False` until 30 were left (2 for u00, 1 for each other unit).
- **One round of the probe-token check.** Part A allowed 3. The loop's runner uses one (`TOKEN_CHECK_ROUNDS`). Reviewers rewrote probes in 12 units after that round (u00, u06, u09, u10, u11, u12, u13, u14, u15, u16, u17, u19). Those rewrites were not checked again.
- **The proposers could not run `open-interpretability measure`.** They measured only through `scripts/measure_unit.py`, so most units have no `drafts_considered`.
- **Small counts.** Sixteen units give intervals about 20 points wide at a rate of 100%. The run does not give a rate for real neurons, which are not rules.
- **Left to do.** The corrected rate with its uncertainty (#15661).

## Reproduce

```bash
uv run python scripts/injection_recovery.py plan --real-strengths --model Qwen/Qwen2.5-0.5B
uv run python scripts/injection_recovery.py scan
# each step after the scan as in injection-recovery.md: proposers, submit, reviewers,
# the probe-token check, measure, judge-prompts and the judges
uv run python scripts/injection_recovery.py report > docs/analyses/injection-recovery-real-strengths-qwen2.5-0.5b.jsonl
uv run python scripts/injection_recovery.py summary > docs/analyses/injection-recovery-real-strengths-qwen2.5-0.5b.json
```
