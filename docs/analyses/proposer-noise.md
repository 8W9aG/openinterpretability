# The proposer's own noise in prompt A/B tests

Run on 2026-12-11 for issue #5766, with `scripts/proposer_noise.py`. The summary and the rows are in `proposer-noise.json`. The units' files stayed in `exchange/proposer-noise/`, which is gitignored. Reported, not gated.

The question: `ab-variance.md` measured the reviewer side of a prompt A/B test's noise. With the hypotheses held fixed, one 30-probe review per arm gives a paired SD of 0.081. When both sides varied (`prompt-trim-ab.md`), the paired SD was about 0.14. No study had repeated proposals of one unit, so the proposer's own share was known only from that gap. How much do the hypotheses of one proposer prompt vary on one unit, and how many units does a proposer-prompt A/B test need?

## Method

- **Units.** 20 neuron poles, drawn with `random.Random(5766)` from the registry's protocol-0.11 records of randomly selected units: 10 GPT-2 small and 10 Qwen2.5-0.5B poles.
- **Evidence.** One `audit --evidence-out` scan of each unit on `corpus.jsonl`, with 512-token windows. The other two proposers got a copy of that evidence, and the same prompt with their own folder in its paths. So the three proposers of a unit saw identical evidence.
- **Proposals.** Three `neuron-proposer` subagents (claude-opus-5-5) for each unit, each in a private folder, on the same prompt. Each hypothesis became a submission with `audit --evidence --hypothesis`.
- **Shared probes.** The reviewer side is held fixed with the protocol's rival readings (`core/analysis/rivals.py`, #3197). For proposal K, one `neuron-reviewer` subagent (claude-sonnet-5-5) got submission K with the other two proposals as its rival readings, and wrote 30 probes. Each probe carries a label for all three hypotheses. So each unit has 90 probes, and each of its hypotheses is scored on all 90.
- **Proposer SD.** σ_p is the pooled within-unit SD of the pooled-probe balanced accuracy. Its 95% interval is the chi-square interval for its degrees of freedom.
- **Units needed.** As in `ab-variance.md`: n = ((1.96 + 0.84) × SD / 0.05)², for a two-sided 5% test at 80% power. With one shared probe set, the paired SD of a proposer-prompt A/B is √2·σ_p. With a separate 30-probe review for each arm, the reviewer's 0.081 adds: √(2σ_p² + 0.081²).
- **Both sides vary.** Each hypothesis also has its own review: the 30 probes written against it, with its own verdict. The pooled SD of that score is the noise of a design in which the proposer and the reviewer both vary, as in `prompt-trim-ab.md`.

## Results

| Unit | Verdicts on own reviews | Pooled balanced accuracy | Range |
| --- | --- | --- | --- |
| GPT-2 L0/N397+ | NR NR NR | 0.75, 0.70, 0.69 | 0.06 |
| GPT-2 L9/N330+ | NR V NR | 0.81, 0.68, 0.79 | 0.14 |
| GPT-2 L4/N1625+ | V V V | 0.88, 0.85, 0.90 | 0.05 |
| GPT-2 L6/N2856- | NR V NR | 0.77, 0.80, 0.81 | 0.04 |
| GPT-2 L6/N864+ | NR V V | 0.73, 0.83, 0.80 | 0.10 |
| GPT-2 L9/N528+ | V NR V | 0.92, 0.81, 0.81 | 0.11 |
| GPT-2 L8/N1275+ | NR NR NR | 0.82, 0.79, 0.86 | 0.07 |
| GPT-2 L8/N2450+ | NR V NR | 0.78, 0.82, 0.78 | 0.04 |
| GPT-2 L0/N2979+ | NR NR NR | 0.57, 0.74, 0.73 | 0.17 |
| GPT-2 L5/N296+ | V V V | 0.84, 0.84, 0.85 | 0.01 |
| Qwen L20/N564+ | NR V NR | 0.73, 0.74, 0.73 | 0.01 |
| Qwen L4/N2326+ | NR NR V | 0.80, 0.79, 0.85 | 0.07 |
| Qwen L0/N4065+ | NR NR NR | 0.78, 0.88, 0.83 | 0.10 |
| Qwen L20/N2830+ | V V V | 0.85, 0.82, 0.79 | 0.06 |
| Qwen L22/N3887+ | NR V V | 0.81, 0.77, 0.76 | 0.04 |
| Qwen L16/N3904- | V NR NR | 0.89, 0.72, 0.67 | 0.22 |
| Qwen L9/N618- | NR NR V | 0.78, 0.79, 0.81 | 0.03 |
| Qwen L11/N2755+ | V V V | 0.90, 0.79, 0.92 | 0.12 |
| Qwen L6/N3619- | V NR V | 0.77, 0.77, 0.80 | 0.03 |
| Qwen L12/N396+ | V V V | 0.88, 0.73, 0.83 | 0.15 |

V is VERIFIED and NR is NEEDS_REVISION, each on the hypothesis's own review. The balanced accuracies are on the unit's pooled probes (90, or 89 for Qwen L16/N3904-), in the order of the proposals.

| Measure | Value | Units to detect a 0.05 shift |
| --- | --- | --- |
| σ_p, one proposal on shared probes | 0.052 (df 40, 95% interval 0.043 to 0.067) | |
| Proposer-prompt A/B, one shared probe set | 0.074 | 18 |
| Proposer-prompt A/B, one 30-probe review per arm | 0.109 | 38 |
| Both sides vary, own review (paired) | 0.091 | 27 |
| Reviewer only, one 30-probe review per arm (`ab-variance.md`) | 0.081 | 21 |

- **σ_p = 0.052** (df 40, 95% interval 0.043 to 0.067). Three proposals of one unit on one prompt differ by 0.08 in balanced accuracy on average, from highest to lowest.
- **The proposer varies as much as the units do.** The SD of the units' mean scores is 0.050, about the same as σ_p. So one proposal is a poor estimate of how well a proposer can explain a unit. A proposer-prompt A/B must pair its arms on the same units.
- **A shared probe set halves the cost.** Scoring both arms' hypotheses on one probe set gives a paired SD of 0.074, so 18 units detect a 0.05 shift. With a separate 30-probe review for each arm, the SD is 0.109 and the test needs 38 units.
- **Both sides together are below 0.14.** With each hypothesis on its own review, the SD of one score is 0.064, which is a paired SD of 0.091. That is less than the 0.14 of `prompt-trim-ab.md`. Three reasons can add up to the gap. That A/B had 8 units, so its SD has a wide interval. Its arms changed the prompt, so a real arm effect can add to the spread. And here, each review saw the same three readings as rivals, so reviews of one unit may be more alike than independent reviews.
- **The verdict is noisier than the score.** Each unit has 3 pairs of proposals, 60 in all. 63% of the pairs got the same verdict (VERIFIED or not) on their own reviews. Of the 60 own reviews, 30 were VERIFIED, 30 NEEDS_REVISION and none REJECTED. 4 units had no VERIFIED proposal, and 5 had three.
- **The two models are alike.** σ_p is 0.050 for GPT-2 small and 0.054 for Qwen2.5-0.5B, each with df 20.

## What it changes in a proposer-prompt A/B

Measure both arms' hypotheses on one shared probe set, with each arm's hypothesis as the other's rival reading, as here. Then 18 units detect a 0.05 shift, against 38 with a separate review for each arm. The update is in `ab-variance.md`, *A procedure for prompt A/B tests*.

## Limits

- **20 units.** σ_p has 40 degrees of freedom, so its interval runs from about 20% below it to 30% above it. The unit counts are estimates.
- **One proposer and one prompt.** All proposals are Opus 5.5 on the protocol-0.11 proposer prompt. Another proposer, or a longer prompt, may vary more.
- **Some probe sets were cut to 30.** 19 of the 60 reviews had 31 probes, more than `ProbeSet` allows. The study kept the first 30 of each. The cut is the same for all three hypotheses of a unit, so the comparison within a unit stays paired.
- **Rivals in every review.** Each reviewer saw all three proposals. This is what lets one probe set score them all, but it is not how a normal review runs. The shared probes may target the differences between the readings more than a normal review would.
- **Proposers' self-checks varied.** Some proposers skipped the disagreement check of their prompt, or ran it in-sample. Early proposers waited on a busy model worker, so later units ran locally. This is part of the proposer's noise in practice, but it may differ from a quiet run.
