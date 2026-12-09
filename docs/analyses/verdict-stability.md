# Verdict stability

Run on 2026-11-13 for issue #3196, with `scripts/verdict_stability.py`. The numbers are in `verdict-stability.json`. Every registry-wide claim rests on single verdicts. The question: if the same reviewer reviews the same submission again, with the same prompt, how often does the verdict change? And which part of a verdict's variance is that noise?

## Method

- **Submissions.** The reviewer crossover's 30 (`reviewer-crossover.md`): random protocol-0.8 native neuron poles, 10 each from deepseek-flash, muse-spark-1.3 and Claude Opus 5.5 as proposer.
- **Reviews.** The crossover already had one review of each by Sonnet, Opus and Haiku. Two more `neuron-reviewer` subagents on Claude Sonnet 5.5 reviewed each submission, on the identical prompt that the crossover's Sonnet reviewer got, with 20 probes each. So each submission has three Sonnet reviews that differ only by chance.
- **Measurement.** Every probe set is measured on its unit under protocol 0.8 by the crossover's `review_probes`, so the numbers compare with the crossover's.
- **Variance.** Balanced accuracy is split four ways. *Same-reviewer noise* is the pooled variance among each submission's three Sonnet reviews. The crossover's two-way ANOVA (submission × reviewer, one review per cell) gives the submission and reviewer parts and a residual. The *interaction* is that residual less the same-reviewer noise.

## Results

### Agreement between reviews by one reviewer

| | Pairs that agree | Fleiss' κ | All three agree |
| --- | --- | --- | --- |
| Status (VERIFIED, NEEDS_REVISION, REJECTED) | 67% | 0.47 | 50% of submissions |
| VERIFIED or not | 82% | 0.61 | — |

- **Of 30 submissions, 14 got at least one VERIFIED review. Only 6 got three.** A majority, two of three, verifies 12.
- **Two gates cause the flips.** `specificity` changes between two reviews in 20% of pairs, and `beats_confound_baseline` in 16%. `sensitivity` changes in 4%. The other six gates never change: they depend on the submission, not on the probes.

### Where balanced accuracy's variance comes from

| Part | Share |
| --- | --- |
| Submission | 60% |
| Same-reviewer noise | 21% |
| Reviewer model | 11% |
| Reviewer × submission | 9% |

- **The submission is most of it.** That is the part a verdict should measure.
- **Most of the crossover's unexplained residual is noise.** About 70% of it is a reviewer disagreeing with itself, and 30% is a reviewer model reacting to a particular submission.
- **The noise is twice the reviewer effect.** Which probes one review happens to write moves a verdict more than which model writes them.

## Limits

- **30 submissions.** The results above are for Sonnet. *Opus and Haiku reviewers* below repeats the study with the other two models.
- **Three reviews per submission.** The noise estimate has wide uncertainty, about ±35% of its value.
- **Specificity's flips come with the hard negatives.** A review writes about 13 of 20 probes as hard negatives. One failed negative moves specificity by about 0.08, and the gate is at 0.80, so a single probe can flip it.

## What this means

- **A single verdict is a noisy measurement.** About one review in five would flip VERIFIED-or-not if repeated. Registry rates from single verdicts carry that noise, as `registry-stats.md` found when it compared later readings with the first.
- **Fix the specificity gate's noise first.** Options, in order of cost:
  - more hard negatives per review (for example 20 negatives and 10 holdouts), so one probe moves specificity less.
  - a margin or interval rule on specificity, instead of a hard 0.80 line.
  - a majority over two or three independent reviews before VERIFIED, which costs two or three times as much review.
- **The second and third change the decision rule,** so they would need a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). The first changes only how many probes a review asks for. Issue #3509 chose it, measured below.

## 30 probes a review (issue #3509)

Run on 2026-11-13. The same 30 submissions, each reviewed twice more by Sonnet (`claude-sonnet-5-5`, `neuron-reviewer`). Each prompt asked for 30 probes: 20 hard negatives and 10 positive holdouts. Both reviews were measured under today's policy. The rows are in `verdict-stability-30.json`.

    uv run python scripts/verdict_stability.py prepare --probes 30 --arms sonnet30,sonnet30b
    uv run python scripts/verdict_stability.py measure --agent-model external/claude-sonnet-5-5 --arms sonnet30,sonnet30b
    uv run python scripts/verdict_stability.py report --arms sonnet30,sonnet30b --out docs/analyses/verdict-stability-30.json

| Measure | 20 probes (3 reviews) | 30 probes (2 reviews) |
| --- | --- | --- |
| VERIFIED-or-not, agreement over pairs | 0.82 | 0.90 |
| Fleiss' κ on VERIFIED | 0.61 | 0.79 |
| `specificity` flip rate | 20% | 7% |
| `beats_confound_baseline` flip rate | 16% | 3% |
| `sensitivity` flip rate | 4% | 7% |
| Same-reviewer variance of balanced accuracy | 0.0055 | 0.0032 |
| Same-reviewer variance of specificity | 0.0067 | 0.0049 |
| VERIFIED per review, mean | 10.7 | 11.5 |

- **Repeated reviews agree more.** One review in ten flips VERIFIED-or-not, against one in five with 20 probes. The noise in balanced accuracy falls by 42%.
- **The flips left the specificity gate.** It flips in 7% of pairs, against 20%. One failed negative now moves specificity by 0.05, not about 0.08.
- **The rule is no stricter.** About as many reviews end VERIFIED. Mean sensitivity is a little lower (0.73 against 0.79), with 10 holdouts in place of about 7.

**Limits.** 30 submissions and two reviews each, so the gain in agreement has a wide interval. One pair of 20-probe reviews also agreed at 0.90. 14 of the 60 reviews first wrote 31 or 32 probes, all extra hard negatives. Each reviewer was asked to drop its weakest extra negatives, with no activations shown. Two reviews wrote 19 negatives and 11 holdouts, and were kept.

**Adopted.** `open-interpretability review` asks for 30 probes, split 20 and 10. `ReviewPolicy` is unchanged, so `PROTOCOL_VERSION` stays 0.8. Older records keep their 20-probe reviews and are not re-reviewed.

## Opus and Haiku reviewers (issue #3795)

Run on 2026-12-08. The question: is the noise above only Sonnet's? Opus 5.5 and Haiku 5.5 each reviewed the same 30 submissions twice more, with 20 probes a review. With the crossover's review, each model then has three reviews per submission, as Sonnet has.

**Answer.** No. VERIFIED-or-not flips between two reviews in 18% of pairs for Sonnet, 18% for Opus and 13% for Haiku. Same-reviewer noise is 21%, 22% and 27% of balanced accuracy's variance. The intervals overlap widely, so 30 submissions can't rank the three models.

| Reviewer | Flip rate, VERIFIED or not | Noise share | Same-reviewer variance |
| --- | --- | --- | --- |
| Sonnet 5.5 | 18% (9–29%) | 21% (15–30%) | 0.0055 (0.0040–0.0082) |
| Opus 5.5 | 18% (9–29%) | 22% (12–34%) | 0.0058 (0.0032–0.0090) |
| Haiku 5.5 | 13% (4–24%) | 27% (16–40%) | 0.0072 (0.0046–0.0101) |

The brackets are 95% intervals. The rows are in `verdict-stability-models.jsonl`, one for each submission, and the report is in `verdict-stability-models.json`. The last command needs only files in the repository:

    uv run python scripts/verdict_stability.py measure --agent-model external/claude-opus-5-5 --arms opus2,opus3
    uv run python scripts/verdict_stability.py measure --agent-model external/claude-haiku-5-5 --arms haiku2,haiku3
    uv run python scripts/verdict_stability.py store --out docs/analyses/verdict-stability-models.jsonl
    uv run python scripts/verdict_stability.py models --out docs/analyses/verdict-stability-models.json

### How it was done

- **Same prompt, same measurement.** The prompts come from the crossover's own code (commit `f530f7651`), and only the answer path differs. The measurement is the code of the Sonnet study (commit `5a73565f8`, protocol 0.8). That code gave all 30 results of the crossover's `original` arm again, identical in every field.
- **Isolated reviewers.** The transcripts show that each of the 120 reviewers ran the model it was meant to run. Each read only its prompt and the review method, and its own answer file.
- **Probe counts.** Seven Haiku reviewers wrote 19 or 21 probes. Each was asked to add or drop one, before any measurement.
- **Definitions.** The flip rate is the share of review pairs of one submission that differ on VERIFIED-or-not. The noise share is the one in *Where balanced accuracy's variance comes from*, with each model's own noise. The submission and reviewer parts come from the crossover, so they are the same for all three.
- **Intervals.** They come from 10,000 bootstrap samples of the submissions. Sonnet's repeat reviews were not kept, only their totals. Its flips per submission follow from those totals. Its noise interval is the chi-square one (60 degrees of freedom), and its noise share holds the other parts fixed. So Sonnet's noise intervals are too narrow to compare directly with the other two.

### What else the reviews show

- **Haiku's lower flip rate is not better agreement.** Haiku verifies less: 18 of its 90 reviews, against 28 for Opus and 32 for Sonnet. Rarer VERIFIED verdicts leave fewer pairs to differ. Fleiss' κ allows for that, and is 0.58 for Haiku, 0.59 for Opus and 0.61 for Sonnet.
- **The `sensitivity` gate flips more.** It changes in 16% of Opus pairs and 13% of Haiku pairs, against 4% for Sonnet. `specificity` changes in 18% and 13%, against 20%.

### The first Opus review is not like the later two

The crossover's reviews date from about five weeks before the new ones. The plan compared their means, and those agree. The first review's balanced accuracy differs by +0.007 for Opus (−0.032 to +0.050). For Haiku it differs by −0.012 (−0.052 to +0.031). But the two new Opus reviews agree with each other much better than with the first. The numbers below are for the two new reviews alone:

| Reviewer | Flip rate | Noise share | Same-reviewer variance | p |
| --- | --- | --- | --- | --- |
| Opus 5.5 | 10% (0–23%) | 9% (5–14%) | 0.0025 (0.0015–0.0036) | 0.0006 |
| Haiku 5.5 | 10% (0–23%) | 20% (11–32%) | 0.0054 (0.0031–0.0083) | 0.10 |

- **What p is.** It is the chance that two reviews agree this well if the first review is like the others. Each of 10,000 draws leaves out one of the three reviews at random per submission. This test, and the flip rate and noise share in this table, were added after the results were seen. The variance of the two new reviews was planned.
- **For Opus, something other than chance changed.** The three-review numbers mix run-to-run noise with that change. The reviewer agent's definition changed between the dates. Its settings, or the model behind the name, may have changed too. This study can't separate them. Issue #10144 asks which it is.
- **So Opus may be steadier than the main table says.** Two reviews from one day share about 9% noise. Two reviews from different months are closer to the main table, and the registry's reviews come from many dates.
- **Sonnet can't be checked this way,** because its rows are lost.

### Limits

- **20 probes a review.** Today's reviews have 30, and Sonnet's noise fell by 42% with them (the section above). These numbers compare the models with each other. They are not the noise of today's reviews.
- **No token check.** Today's reviewers see how their probes split into tokens. These reviewers didn't, as in the crossover.
- **One family.** All three reviewers are Claude models.
