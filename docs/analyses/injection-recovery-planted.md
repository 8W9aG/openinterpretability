# Injection recovery: planted neurons with the causal gates

Run on 2026-12-25 for issue #9045, part B of #3565, with `scripts/injection_planted.py`. One row per unit is in `injection-recovery-planted.jsonl`, and the counts are in `injection-recovery-planted.json`. Reported, not gated.

The question: what is the probability that the pipeline gives VERIFIED to a real GPT-2 small neuron with a planted feature of a known kind? Part A (`injection-recovery.md`) used synthetic units. A synthetic unit has no weights, so the causal gates could not apply to it. A planted neuron has weights. So here the review is the full review, with the causal readouts.

## Method

- **A plant is an edit of a real neuron.** The script reuses the planting of #3201 (`ground_truth_helpers.fit_plants`). The neuron's input column becomes a logistic probe for a label rule, fitted on the scan corpus. The edit stays in the model for the whole run, so every step reads the edited model.
- **The output write is the neuron's own.** The script scales the neuron's down-projection row by a gain from 0 to 1. It picks the largest gain with a loss change under 0.005 nats on 60 documents. Every plant kept the gain 1.0. The largest loss change of one plant was 0.0002 nats. All seven plants together changed the loss by 0.0002 nats. So the edit does not break the model, and the plant writes what the host neuron wrote before.
- **The gate of #3201.** A plant counts only if its probe has precision and recall of at least 0.8 at 0.25 of its maximum, on odd documents. Nine rules were fitted, and seven passed. The animals rule (precision 0.86, recall 0.79) and the colours-or-body rule (recall 0.65) failed, and were dropped. Only the seven kept plants are in the completeness. #3201's rules that need context were not planted (`after_title`, `in_quotes`, `line_start`), because a rank-one edit of the input weights cannot follow them.
- **The design, fixed before any agent ran (seed 9045).**

  | Kind | Plants |
  | --- | --- |
  | single word class | months, weekdays, colours, numbers (one to twelve), closing brackets |
  | polysemantic (OR) | weekdays or drinks |
  | deeper layer | months, in layer 11 |

  - **Real draws.** 4 random unstudied GPT-2 neurons were mixed in under the same names. Their outcomes are reported apart, and they are not part of the completeness.
  - **Blinding.** The 11 units were shuffled under opaque names (`u00`–`u10`). The plan stayed in the cache directory, outside the repository. Reviewers saw only the submission. Proposers measured only through `scripts/measure_unit.py`.
- **The proposers were not fully blind to the design.** My first edit of `scripts/measure_unit.py` named the "planted neurons" in a comment. All 11 proposers read it, and 8 of them said so. I changed the comment and posted a Deviation on the issue (#9045). The proposers therefore knew that some units held plants. They did not know which, or what rules. The reviewers and the judges did not see the comment.
- **Pipeline.** Each unit got:
  - one `neuron-proposer` (Claude Opus 5.6, `claude-opus-5-6`).
  - one `neuron-reviewer` (Claude Sonnet 5.5, `claude-sonnet-5-5`), writing up to 30 probes.
  - one round of the probe-token check (`open-interpretability review --check-probes`), which is the number of rounds that the loop's runner uses (`TOKEN_CHECK_ROUNDS`). Part A allowed 3. Four reviewers first wrote 31 probes, over the limit of 30, and removed one.
  - the full review, `evaluate_submission(..., wire=False)`. It measures the probes and the counterfactuals, and it reads the causal sufficiency and necessity. The sufficiency and necessity scores are recorded and not gated (`docs/PROTOCOL.md`). So "completeness by gate" counts the gates in the review's `metrics.gates`. Wiring is left out.
- **Recovery, judged blind.** A judge (the `explanation-judge` agent, which ran as `claude-haiku-5-5`) got each explanation and the plant's rule, but not the verdict. It rated each pair *match*, *partial* or *miss*. Only the seven plants were judged.

## Result

**4 of 7 plants were VERIFIED (57.1%, 95% Wilson interval 25.0–84.2), and 2 of them with an explanation that names the rule exactly (28.6%, 8.2–64.1).** Part A had 15 of 16 for synthetic units.

| Unit | Plant | Layer | Outcome | Failed gate | Specificity | Sensitivity | Judge |
| --- | --- | --- | --- | --- | --- | --- | --- |
| u01 | months | 0 | VERIFIED | none | 1.0 | 1.0 | partial |
| u02 | weekdays or drinks | 9 | NEEDS_REVISION | `lookahead_consistent` | 0.9 | 0.8 | partial |
| u03 | colours | 2 | VERIFIED | none | 1.0 | 1.0 | match |
| u05 | months, deep | 11 | NEEDS_REVISION | `lookahead_consistent` | 1.0 | 0.9 | partial |
| u06 | weekdays | 1 | NEEDS_REVISION | `lookahead_consistent` | 1.0 | 1.0 | match |
| u07 | numbers | 3 | VERIFIED | none | 1.0 | 1.0 | partial |
| u09 | closing brackets | 5 | VERIFIED | none | 1.0 | 1.0 | match |

The judge rated 3 explanations *match*, 4 *partial* and 0 *miss*. Every plant was found: no proposer named a wrong rule.

### Completeness by gate

Each of the seven plants passed every gate but one. The count of plants that passed each gate:

| Gate | Passed (of 7) |
| --- | --- |
| `enough_hard_negatives`, `enough_holdouts` | 7 |
| `specificity`, `sensitivity` | 7 |
| `counterfactual_reproduction` | 7 |
| `independent_review` | 7 |
| `beats_confound_baseline` | 7 |
| `not_default_on` | 7 |
| `lookahead_consistent` | 4 |

**The one gate that failed plants was `lookahead_consistent`, and it failed three of them (u02, u05, u06).** Each proposer claimed a *detector*, a unit that reads the current token. In each case the measured change of the next-token distribution when the unit is ablated was above the KL threshold of 0.001 (0.0013 to 0.0016). The gate reads that as a unit with an effect on the output, and the claim says that it has none. Here the cause is the method. A plant keeps the host neuron's output write, so a plant that fires on weekdays writes whatever the host wrote. The probes pass for these units, and the explanations are right. The three failures say that a detector claim is not enough when the host's output has an effect. They do not say that the explanations are wrong. Without this gate, 7 of 7 plants would have been VERIFIED.

### Causal scores

Sufficiency and necessity are not gated. The seven plants had sufficiency from 0.94 to 1.0 and necessity from 0.91 to 1.0. The two scores were 1.0 for weekdays or drinks, numbers and brackets. A rank-one probe is a clean feature, and a causal readout of it is clean too. The four real draws had lower scores: sufficiency from 0.72 to 0.81 and necessity from 0.66 to 0.84.

### The real draws

2 of the 4 real draws were VERIFIED, and 2 got NEEDS_REVISION with a failed `specificity` (0.5 and 0.7). Part A had 1 of 4. These are not a rate for the registry. They only show that the pipeline does not give VERIFIED to everything that it is shown.

### What VERIFIED missed

- **Extra claims about weak cases.** The judge rated four explanations *partial*, and three of them are VERIFIED or fail only the lookahead gate. The explanations of both month plants (u01, u05) say that the lowercase modal "may" fires. The plant's rule is the month name, and the rule helper does not label "may". The explanation of the numbers plant (u07) says that eleven to nineteen fire weakly, but the rule covers one to twelve. The explanation of weekdays or drinks (u02) limits the drinks to a few words and marks the others inactive. The reviewers wrote probes that test the stated claim. So a claim that goes past the rule can pass.
- **Judges differ in strictness.** The judge of u05 said that *match* would also be defensible. One judge ran for each unit. The ratings are one reading.

## Limits

- **Seven plants.** Every interval is wide. The result says that the pipeline finds clean, single-word plants when the host's output is quiet. It is not a rate to quote for the registry.
- **P1 and P2 are not tested here.** The pre-registered predictions of #3565 were about conditions and sparsity. A rank-one plant cannot make a contextual or a conjunctive rule. All seven plants are single-token rules or an OR of two. The plants' active shares run from 0.02% to 0.5% of the scan tokens, which is too narrow to test sparsity.
- **The output gain stayed at 1.0.** No plant needed a smaller gain. So the plants write what the host wrote, and this is why `lookahead_consistent` failed some of them. A plant with a gain of 0 would have no effect on the output at all. The study did not test other gains.
- **The proposers were not fully blind** (see *Method*).
- **One proposer, one reviewer and one judge per unit, and one token-check round.** Verdict stability (`verdict-stability.md`) shows that repeated reviews of one submission often disagree. The judge ran as Claude Haiku 5.5, a smaller model than the one in part A.
- **The planted rule list is short.** The rules that need context were not planted (see *Method*). Part A covers them with programs.

## Reproduce

```bash
uv run python scripts/injection_planted.py plan      # fit, edit and gate the plants; the plan goes to the cache, outside the repo
uv run python scripts/injection_planted.py scan
# a neuron-proposer answers each exchange/p9045/uXX/ev.prompt.md, measuring with scripts/measure_unit.py
uv run python scripts/injection_planted.py submit --agent-model claude-opus-5-6
# a neuron-reviewer answers each review.prompt.md, then each review.check.prompt.md from
#   uv run open-interpretability review --audit-file uXX/submission.json --check-probes uXX/review.probes.json --wiki-dir ''
uv run python scripts/injection_planted.py measure --agent-model claude-sonnet-5-5
uv run python scripts/injection_planted.py judge-prompts
# a judge answers each judge.prompt.md with judgement.json
uv run python scripts/injection_planted.py report > docs/analyses/injection-recovery-planted.jsonl
uv run python scripts/injection_planted.py summary > docs/analyses/injection-recovery-planted.json
```

The plants, the host neurons and the design come from seed 9045. The agents' answers are not reproducible.
