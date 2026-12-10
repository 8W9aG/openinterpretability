# The proposer's measure step and broad-unit prompt: A/B

Run on 2026-12-04 for issue #9159, read with `scripts/proposer_measure_ab.py`. The summary and the rows are in `proposer-measure-ab.json`. The arms' records stayed in their own worktrees, so none is in the registry. The worktrees and the session transcripts are not kept, so the JSON holds every number on this page. Reported, not gated.

The question: do #8945 and #8946 together raise the share of VERIFIED experiments?

- **#8945** lets the proposer measure its own near misses with `open-interpretability measure`.
- **#8946** makes the prompt state the activation line, the unit's active share and weak-band snippets. The prompt also calls a unit broad at an active share of 3% or more.

They target the `specificity` gate. Since 2026-11-20, 79% of experiments that failed to verify failed that gate.

## Method

- **Units.** 15 pythia-70m neuron poles, drawn uniformly (layer, neuron, pole) with `random.Random(0)`. The draw left out units with a record and units on the priority list.
- **Arms.** Each arm is a worktree with its own environment and its own `wiki/`.
  - *Old*: commit `6aa5fc4bf`, the last before #8960. The proposer can't measure text, and the prompt doesn't state the line.
  - *New*: main after #8945 and #8946.
- **Runs.** One `open-interpretability claude-session --driver claude-haiku-5-5` per arm and unit. Each session followed `choose-next-experiment`, *Proposer and reviewer without API keys*, steps 1–9. Every subagent ran on `claude-haiku-5-5`: the proposer, the reviewer and both judges.
  - Two sessions ran at a time, in blocks of two units. The arm that ran first alternated by block, and the second arm reused the first arm's cached scan.
  - The runner ran a session again once when it wrote no record.
- **Measures.**
  - VERIFIED per arm, with the exact McNemar test on the discordant pairs.
  - The paired difference (new − old) in specificity and in sensitivity, with a 95% percentile bootstrap interval (10,000 draws, seed 0).
  - The failed gates per arm, and each failed hard negative's peak as a fraction of the unit's maximum.
  - For the new arm, the proposers' `measure` calls, read from the session transcripts.

## Results

**Six of the 15 units were default-on, in both arms.** All six were negative poles, active on 54–76% of the scan's tokens. The protocol's limit is 50% (`max_active_share`), so each audit stopped at the scan and wrote a stop record. That is the registry's usual rate: of the random pythia-70m negative-pole draws, 478 stopped as default-on and 81 became experiments (86%). So a draw of a random pythia-70m negative pole is mostly a stop. The A/B has 9 pairs.

| Unit | Active share | Old | New | Specificity, old → new | Sensitivity, old → new | `measure` calls (new) |
| --- | --- | --- | --- | --- | --- | --- |
| L3/N1722+ | 4.2% | VERIFIED | VERIFIED | 0.80 → 0.80 | 0.90 → 1.00 | 3 |
| L4/N894+ | 1.4% | NEEDS_REVISION | VERIFIED | 0.95 → 0.90 | 0.80 → 0.90 | 1 |
| L2/N572+ | 0.9% | NEEDS_REVISION | NEEDS_REVISION | 0.75 → 0.65 | 1.00 → 1.00 | 4 |
| L4/N1026+ | 2.6% | REJECTED | REJECTED | 0.00 → 0.05 | 0.90 → 1.00 | 0 |
| L2/N404+ | 0.9% | NEEDS_REVISION | NEEDS_REVISION | 0.70 → 0.75 | 0.80 → 1.00 | 2 |
| L3/N1295+ | 7.6% | NEEDS_REVISION | REJECTED | 0.79 → 0.63 | 0.56 → 0.22 | 0 |
| L4/N1066+ | 1.1% | NEEDS_REVISION | NEEDS_REVISION | 0.55 → 0.60 | 0.90 → 0.90 | 1 |
| L4/N57+ | 11.8% | NEEDS_REVISION | NEEDS_REVISION | 0.60 → 0.45 | 0.80 → 1.00 | 3 |
| L5/N1633+ | 0.3% | VERIFIED | VERIFIED | 1.00 → 0.95 | 0.90 → 0.80 | 2 (one failed) |

- **VERIFIED:** 2 of 9 in the old arm, and 3 of 9 in the new arm. One pair is discordant, in favour of the new arm (L4/N894+, which failed only `counterfactual_reproduction` in the old arm). McNemar p = 1.0.
- **Specificity:** 3 of 9 pass in each arm. The mean paired difference is −0.04 (95% interval −0.09 to +0.01). The new arm doesn't raise specificity here.
- **Sensitivity:** the mean paired difference is +0.03 (−0.08 to +0.12).
- **Failed gates:**

  | Gate | Old | New |
  | --- | --- | --- |
  | `specificity` | 6 | 6 |
  | `counterfactual_reproduction` | 4 | 3 |
  | `beats_confound_baseline` | 3 | 3 |
  | `sensitivity` | 1 | 1 |

- **Failed hard negatives:** 57 in the old arm and 64 in the new arm. Below 0.4 × max, in the weak band, are 16 old and 27 new.
- **Cost:** $0.70 for the old arm and $0.73 for the new arm, all Haiku.

## Why the new arm didn't raise specificity

These readings come from the new arm's files and transcripts. This analysis made no new model call.

- **The proposer measured in 7 of the 9 units, and its measurements found the counterexamples.**
  - On L2/N572+, its own texts showed `if (callbacks != null) {` at 0.64 × max, `while (ok) {` at 0.49 and `try {` at 0.44. All were above the line.
  - Its claim still says the unit fires on the `{` after a parameter list, and leaves out control-flow braces. Its last round measured 7 texts, of which 2 were active.
  - The reviewer's seven failed hard negatives are those classes: `if`, `else if`, `while`, `for`, `try` and `switch` braces (0.40–0.73), and an object literal at 0.27.
- **L2/N404+ is the same.** The proposer measured "Our team won 7–0" at 0.52 and "a long walk" at 0.56. The reviewer's failed hard negatives include "The score was 7–0" at 0.41 and "a long run" at 0.45.
- **So the measure step finds the near misses that fire, but the claim doesn't take them in.** The proposer treats a fired near miss as noise, or drops it from its next round. It doesn't widen the claim or name the class as an exception.
- **The broad-unit rule fired on three units:** L3/N1722+ at 4.2%, L3/N1295+ at 7.6% and L4/N57+ at 11.8%.
  - On L4/N57+, the claim said "broad unit, weakly active across expository prose". The reviewer then wrote narrative sentences with the focus adverbs as hard negatives. 8 of its 11 failures are in the weak band (0.26–0.39 × max).
  - The claim said what the weak band holds, but not in a way that the reviewer's labels follow. The gate counts any text above 0.25 × max as active, and the claim's "weakly active" didn't name which texts.
  - On L3/N1295+, the new session wrote its files to `exchange/`, not to the unit's folder. Its proposer didn't run `measure`.
- **L4/N1026+ fails in both arms for one reason.** Every hard negative peaks at about 0.62 × max (19 of 20 in the new arm). That points to a token or position that any text has, not to the claim. It isn't followed up here.

## Limits

- **Size.** There are 9 pairs, which detects only a large change. The one discordant pair and the specificity difference are within noise.
- **Models.** Haiku ran everything, and the proposer and reviewer were the same model, so every review is a self-review. Other models may use the measure step differently.
- **Probes.** Each arm had its own reviewer and its own probes, which adds noise to each paired difference (`ab-variance.md`).
- **The weak-band sample.** The new arm also carried the sampled weak-band windows (#9072), which merged before the run. So the new arm tests #8945, #8946 and #9072 together.

## Next

A proposer that measures a near miss above the line should have to account for it. Either the claim covers it, or the claim names it as an exception. A step before submission could enforce this: the proposer submits its measured texts with labels by its final claim, and the harness measures them again. #9205 holds that change.
