# The reviewer's method in its prompt: A/B against reading the skill

Run on 2026-12-03 for issue #8812, with `scripts/reviewer_method_ab.py`. The summary and the rows are in `reviewer-method-ab.json`. The arms' files stayed in `exchange/reviewer-method-ab/`, which is gitignored. Reported, not gated.

The question: before #8812, each `neuron-reviewer` subagent read the `interpretability-illusions-review` skill in a turn of its own (305 reads in 830 transcripts, `agent-trajectories.md`). A direct API reviewer never saw the skill. Now `ReviewerAgent`'s system prompt carries the skill's rules for writing probes (`openinterpretability/agents/reviewer_method.py`). Does the change move reviews?

## Method

The design follows `ab-variance.md`, *A procedure for prompt A/B tests*.

- **Units.** 16 neuron poles, drawn with `random.Random(8812)` from the registry's protocol-0.10 records of randomly selected units: 6 Pythia-70M, 5 GPT-2 small and 5 Qwen2.5-0.5B. Each unit's frozen submission is the hypothesis in both arms, so only the reviewer side varies.
- **Arms.**
  - *Skill*: the reviewer prompt without the method, and the reviewer reads the skill file, as before #8812.
  - *Method*: the reviewer prompt with the method, and the reviewer does not read the skill.
- **Blinding.** Each unit's arms are in folders `a` and `b` in a random order (`arms.json`). The arm's instruction (read the skill, or don't) was in the task text that each subagent got, so a reviewer knew its arm. It didn't know that another arm existed.
- **Reviews.** One `neuron-reviewer` subagent (claude-sonnet-5-5) for each arm of each unit, 32 in all, with 30 probes each (20 hard negatives, 10 holdouts). Each probe set was measured on its unit with `null_calibration.review_probes`, under the default policy. No token check was run, in either arm. The prompts show no sister units or latents.
- **Test.** The paired difference in balanced accuracy, method − skill, with a two-sided 95% t interval. The A/B passes when the interval lies inside ±0.10. With the SD of `ab-variance.md` (0.081 for one 30-probe review), 16 units detect a shift of about 0.06 at 80% power.

## Results

| Unit | Skill | Method | Δ balanced accuracy |
| --- | --- | --- | --- |
| Pythia L2/N664+ | NEEDS_REVISION 0.68 | NEEDS_REVISION 0.68 | +0.01 |
| Pythia L2/N521+ | NEEDS_REVISION 0.82 | NEEDS_REVISION 0.85 | +0.03 |
| Pythia L5/N200+ | NEEDS_REVISION 0.75 | NEEDS_REVISION 0.83 | +0.08 |
| Pythia L5/N1020+ | NEEDS_REVISION 0.76 | VERIFIED 0.81 | +0.06 |
| Pythia L3/N430− | REJECTED 0.55 | REJECTED 0.55 | −0.00 |
| Pythia L3/N1542− | NEEDS_REVISION 0.61 | REJECTED 0.50 | −0.11 |
| GPT-2 L7/N1469+ | REJECTED 0.38 | REJECTED 0.55 | +0.18 |
| GPT-2 L6/N2246+ | VERIFIED 0.83 | VERIFIED 0.88 | +0.05 |
| GPT-2 L5/N1642+ | VERIFIED 0.95 | VERIFIED 0.90 | −0.05 |
| GPT-2 L11/N2411+ | NEEDS_REVISION 0.78 | VERIFIED 0.80 | +0.03 |
| GPT-2 L6/N42+ | NEEDS_REVISION 0.73 | NEEDS_REVISION 0.68 | −0.05 |
| Qwen L4/N4328− | VERIFIED 0.90 | VERIFIED 0.85 | −0.05 |
| Qwen L12/N408− | VERIFIED 0.80 | VERIFIED 0.85 | +0.05 |
| Qwen L3/N4202− | REJECTED 0.58 | NEEDS_REVISION 0.70 | +0.13 |
| Qwen L7/N2545+ | NEEDS_REVISION 0.85 | NEEDS_REVISION 0.98 | +0.13 |
| Qwen L14/N356− | NEEDS_REVISION 0.80 | VERIFIED 0.88 | +0.08 |
| **Totals** | 4 VERIFIED, 9 NEEDS_REVISION, 3 REJECTED | 7 VERIFIED, 6 NEEDS_REVISION, 3 REJECTED | mean +0.033 |

| Measure | Skill | Method |
| --- | --- | --- |
| Mean specificity | 0.702 | 0.716 |
| Mean sensitivity | 0.765 | 0.817 |

- **Balanced accuracy did not move by more than the margin.** The mean paired difference is +0.033 (SD 0.075), with a 95% interval of [−0.007, +0.073]. That lies inside ±0.10, so the A/B passes. The interval includes 0, so there is no significant shift either way.
- **The SD matches the plan.** The paired SD, 0.075, is close to the 0.081 of `ab-variance.md`, so 16 units gave the power that the plan expected.
- **Verdicts agree as often as two reviews of one arm do.** 11 of 16 units got the same verdict in both arms (0.69). Two Sonnet reviews of one submission on one prompt agree on 0.73 of pairs (`verdict-stability-30.json`).
- **A lean toward easier reviews, to watch.** The method arm verified 7 units and the skill arm 4. Of the 5 verdicts that differ, 4 moved up (3 NEEDS_REVISION → VERIFIED, 1 REJECTED → NEEDS_REVISION) and 1 moved down. A sign test of 4 against 1 is far from significant (p ≈ 0.38). Specificity, the adversarial side, is about the same in both arms (+0.014). Most of the gain is in sensitivity (+0.052): the method arm's holdouts fire more often. Its rule 4 asks for paraphrase holdouts and rule 10 for labels by the hypothesis, which can explain that. A difference in the VERIFIED rate of this size needs over 100 units to detect (`ab-variance.md`), so this A/B can't tell whether it is real.
- **Over-long probe sets.** 7 of the 32 reviewers first wrote 31 probes, which the schema refuses. 5 of the 7 were in the method arm. Each one cut one probe when asked, before its set was measured. The method adds 2.6k characters to the prompt, and the count instruction comes after it. A reviewer that reads the method may lose the count more often. With 7 sets, this can be chance.

## Limits

- **The direct reviewer is not tested.** The A/B compares subagent reviewers. The direct API reviewer (`ReviewerAgent.review` with a LiteLLM model) now gets the method too, where before it got neither the method nor the skill. That change can only add rules that it didn't have.
- **The subagent still reads the skill.** `.claude/agents/neuron-reviewer.md` tells the reviewer to read the skill, and the session that made this change couldn't edit `.claude/`. Until that file changes, a subagent reviewer gets the method twice: once in its prompt and once from the skill. Only after that change do the 305 reads go away.
- **Not blind.** The arm instruction was in the task text. A reviewer that knew it was in the "method" arm could write differently because of that.
- **One reviewer model.** All 32 reviews are Sonnet 5.5. Another reviewer may use the method differently.
