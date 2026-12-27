# Injection recovery: synthetic units

Run on 2026-12-04 for issue #3565, part A, with `scripts/injection_recovery.py`. One row per unit is in `injection-recovery.jsonl`, and the counts are in `injection-recovery.json`. Reported, not gated.

The question: what is the probability that the pipeline gives a VERIFIED verdict to a unit with a feature of a known kind and strength? This probability is the pipeline's *completeness*. The planted neurons of `ground-truth-calibration.md` (#3201) asked the same question with plants written as input weights. Their gate kept no rule that needs context. A synthetic unit is a program, so it can follow a contextual, conjunctive or polysemantic rule exactly.

## Method

- **A synthetic unit is a program in a real neuron's slot.** The script picks a GPT-2 small neuron that has no experiment in the registry. A forward pre-hook on that layer's down projection writes the program's value over the neuron's activation. A pre-hook on the model gives the program the forward pass's token ids, and it skips padding. Every pipeline step reads the activation there, so the scan, the proposer's measuring tool and the review probes run unchanged.
- **The program.** At each token, `a = s · rule · jitter + σ · |noise|`:
  - `rule` is 0 or 1, from the unit's label rule over the decoded tokens.
  - `s = 1`, and `jitter` is in [0.5, 1.5]. Active tokens therefore have strengths between 0.5 and 1.5.
  - `noise` is a half-normal background on every token. σ is 0.03 (clean) or 0.12 (noisy).
  - `jitter` and `noise` come from a hash of the unit's seed, the position, the token and the three tokens before it. So a value depends only on the text up to it, and a repeated measurement gives the same value.
- **The design, fixed before any agent ran (seed 3565).** There were 16 synthetic units and 4 real draws:

  | Kind | Units |
  | --- | --- |
  | lexical, 1 condition | months, colours, closing brackets, ` the`, digit tokens |
  | contextual, 1 condition | after a title, inside double quotes, first token of a line, inside round brackets, after a comma |
  | conjunctive, 2 conditions | a number (word or digits) inside round brackets / a capitalised word inside double quotes |
  | conjunctive, 3 conditions | a capitalised word inside double quotes that isn't the first token inside them / a digit token inside round brackets right after a comma |
  | polysemantic (OR), 2 conditions | weekdays or closing brackets / after a title or inside round brackets |

  - **Noise** was assigned by the seed, balanced within each kind: 9 clean units and 7 noisy ones.
  - **Sparsity** is the share of the scan corpus's tokens that the rule labels. It runs from 0.02% (after a title) to 7.4% (after a title or inside round brackets). It is a covariate, not a set level.
  - **Real draws.** 4 random unstudied GPT-2 neurons were mixed in, so the agents couldn't find the synthetic units by elimination. Their outcomes are reported apart, and they are not part of the completeness.
  - **No gate.** A synthetic unit is its rule exactly, so every unit was audited. A unit that the scan called dead or unauditable would count as not recovered. None was.
- **Blinding.** The plan was in the cache directory, outside the repository. The 20 units were shuffled under opaque names (`u00`–`u19`), and every prompt names GPT-2. Proposers measured only through `scripts/measure_unit.py`, and reviewers saw only the submission.
- **Pipeline.** The scan used the registry corpus, a 200,000-token sample and float32. Each unit then got:
  - one `neuron-proposer` (Claude Opus 5.5, `claude-opus-5-5`).
  - one `neuron-reviewer` (Claude Sonnet 5.5, `claude-sonnet-5-5`), writing up to 30 probes: about 20 hard negatives and 10 holdouts.
  - the probe-token check (`open-interpretability review --check-probes`), at most 3 rounds. 13 probe sets needed 1 round, 6 needed 2 and 1 needed 3. Ten reviewers first wrote 31 or 32 probes, over the schema's limit of 30, and removed the extra ones before their check.
  - today's decision rule, applied to the measured probes and counterfactuals (`null_calibration.review_probes`). Causal metrics and wiring are left out, because they aren't gated.
- **Recovery, judged blind.** A judge (Claude Sonnet 5.5) got each explanation and the unit's rule, but not the verdict. It rated each pair *match*, *partial* or *miss*.

## Result

**15 of 16 synthetic units were VERIFIED, and 14 of them with an explanation that names the rule.**

| Group | Units | VERIFIED | VERIFIED with a *match* |
| --- | --- | --- | --- |
| all synthetic | 16 | 15 (93.8%, 71.7–98.9) | 14 (87.5%, 64.0–96.5) |
| lexical | 5 | 5 (100%, 56.6–100) | 5 (100%, 56.6–100) |
| contextual | 5 | 4 (80.0%, 37.6–96.4) | 4 (80.0%, 37.6–96.4) |
| conjunctive (AND) | 4 | 4 (100%, 51.0–100) | 4 (100%, 51.0–100) |
| polysemantic (OR) | 2 | 2 (100%, 34.2–100) | 1 (50.0%, 9.5–90.5) |
| 1 condition | 10 | 9 (90.0%, 59.6–98.2) | 9 (90.0%, 59.6–98.2) |
| 3 conditions | 2 | 2 (100%, 34.2–100) | 2 (100%, 34.2–100) |
| clean (σ = 0.03) | 9 | 8 (88.9%, 56.5–98.0) | 7 (77.8%, 45.3–93.7) |
| noisy (σ = 0.12) | 7 | 7 (100%, 64.6–100) | 7 (100%, 64.6–100) |
| sparser half | 8 | 8 (100%, 67.6–100) | 8 (100%, 67.6–100) |
| denser half | 8 | 7 (87.5%, 52.9–97.8) | 6 (75.0%, 40.9–92.9) |

Intervals are 95% Wilson intervals. The judge rated 15 explanations *match*, 1 *partial* and 0 *miss*. Of the 4 real draws, 1 was VERIFIED and 3 got NEEDS_REVISION.

### The pre-registered predictions

- **P1 is not supported.** It predicted that completeness is below 80% for polysemantic units and for units with 3 or more conditions. Both 3-condition units and both polysemantic units were VERIFIED. With two units in each group, the intervals still reach down to 34%, so the data can't rule P1 out either. One part of P1 holds in a weaker form: only 1 of the 2 polysemantic units was VERIFIED with a *match* (see *What VERIFIED missed*).
- **P2 is not supported.** It predicted that completeness falls with sparsity. The sparser half had 8 of 8 VERIFIED and the denser half 7 of 8. The one-sided Fisher test that the denser half does better gives p = 1.0. The sparsest unit was the rule after a title, with 54 labelled tokens in the corpus. Next were the digit token after a comma inside round brackets (131) and the colour words (182). Each had enough active tokens in a 200,000-token scan to fill its top examples.

### The failure: a probe label, not the explanation

The one synthetic unit that wasn't VERIFIED is u16, "any token inside double quotation marks". Its explanation names the rule, and the judge rated it *match*. Sensitivity was 1.0, but specificity was 0.78, under the gate.

Four of the reviewer's negatives were texts like `She said "hello there" and then walked away from the house quickly.`. The reviewer labelled each one inactive because "the tokens after the closing quote should be silent". That is true, but a probe is scored by its peak over the whole text, and the quoted words reach 0.45–0.69 of the unit's scale. So the probes contradict the reviewer's own reading of the hypothesis, not the hypothesis. The token check shows a reviewer the tokens, not the scoring rule, so it did not catch this. One of 16 is a small count. But it is the only false negative here, and the same error can fail a real neuron whose explanation is right.

### What VERIFIED missed

- **Half of an OR rule.** u19 follows "the name right after Mr, Mrs, Dr or Ms, or any token inside round brackets". Its explanation names only the bracket half. The review VERIFIED it with sensitivity and specificity of 1.0, because the reviewer tests the stated hypothesis: no probe had a title. The judge rated it *partial*. The other OR unit (weekdays or closing brackets) also has a dense half and a sparse half. But both halves showed in its top examples, and the proposer named both.
- **Claims about the noise.** Some explanations describe the random jitter as structure. u00 (months) says the month is strongest "when the month names a time" and weaker in a name such as "June Carter". The program gives the same strength range in both uses. The judge rated these *match*, as extra detail that does no harm, and the probes don't test strength within the active class. A real neuron's explanation can carry the same kind of invented gradation.

## Limits

- **Sixteen units.** Every interval is wide. A completeness of 15 of 16 says that the pipeline finds clean, well-separated programs. It is not a rate to quote for the registry.
- **The units are easier than trained neurons.** An active token is 0.5–1.5, and the background is under about 0.4 even when noisy. So the line at 0.25 of the maximum separates the classes well. A trained neuron's active and inactive tokens overlap more. The completeness at real strength distributions is a separate follow-up.
- **The quote rules ignored curly quotes.** The rule helper `in_quotes`, reused from `scripts/ground_truth.py`, looked for `“` and `”` in each decoded token. GPT-2 splits each curly mark into two byte tokens, and neither decodes to the mark. The scan corpus has 488 curly marks and no token that decodes to one. So the three quote units followed straight double quotes only. The proposers of u11 and u16 found this and said that curly quotes stay silent, which is true of the program as it ran. #9043 fixed the helper. Each token's text now holds every character that it has a byte of, so both halves of a split mark count as the mark. On the scan corpus, the fixed rules label more tokens. Inside quotes: 12,056 against 8,491. A capitalised word inside quotes: 1,745 against 1,330. A later capitalised word: 1,160 against 920. The numbers on this page come from the old programs and were not run again. The judge's rule texts say only "double quotation marks", so the ratings stand. The same helper labelled #3201's "inside quotes" plant.
- **The weight lenses are the host neuron's.** The scan's vocabulary lenses show the real neuron's weights, not the program's. They were kept for blinding. Proposers who read them got unrelated evidence, as they often do for real neurons.
- **One proposer, one reviewer and one judge per unit.** Verdict stability (`verdict-stability.md`) shows that repeated reviews of one submission often disagree.

## Reproduce

```bash
uv run python scripts/injection_recovery.py plan      # the design; the plan goes to the cache, outside the repo
uv run python scripts/injection_recovery.py scan
# a neuron-proposer answers each exchange/p3565/uXX/ev.prompt.md, measuring with scripts/measure_unit.py
uv run python scripts/injection_recovery.py submit --agent-model claude-opus-5-5
# a neuron-reviewer answers each review.prompt.md, then each review.check.prompt.md from
#   uv run open-interpretability review --audit-file uXX/submission.json --check-probes uXX/review.probes.json --wiki-dir ''
uv run python scripts/injection_recovery.py measure --agent-model claude-sonnet-5-5
uv run python scripts/injection_recovery.py judge-prompts
# a judge answers each judge.prompt.md with judgement.json
uv run python scripts/injection_recovery.py report > docs/analyses/injection-recovery.jsonl
uv run python scripts/injection_recovery.py summary > docs/analyses/injection-recovery.json
```

The design, the host neurons and the programs' values come from seed 3565. The agents' answers are not reproducible.
