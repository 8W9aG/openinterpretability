# The reviewer's token check after one round

Run on 2026-12-26 for issue #12840, from the records in `wiki/experiments`. Reported, not gated.

The question: #12827 cut the reviewer's token check from up to 3 rounds to 1, to cut Muse spend. It merged at 2026-12-12T01:19:30Z. Did the VERIFIED rate of Muse reviews fall, and how many Muse output tokens does a review use now?

## Method

- **Records.** Each record's `verdict` names its reviewer (`reviewer_agent_model`), its time and its status. The sample holds every record that a Muse model reviewed (`external/muse-spark-1.3` and `external/muse-spark-1.3-contributor`): 5,150 records.
- **Windows.** Before: the 100 Muse reviews that precede the merge. After: the 100 Muse reviews that follow it (2026-12-12 01:21 to 03:20 UTC). The Wilson 95% interval is given for each rate.

## Results

| Window | Reviews | VERIFIED | Rate | 95% interval |
| --- | --- | --- | --- | --- |
| 100 before | 100 | 19 | 19% | [12.5%, 27.8%] |
| 100 after | 100 | 19 | 19% | [12.5%, 27.8%] |
| All Muse before | 4,613 | 921 | 20.0% | [18.8%, 21.1%] |
| All Muse after | 537 | 168 | 31.3% | [27.5%, 35.3%] |

- **The VERIFIED rate did not fall.** The two windows of 100 have the same count, 19. The later reviews have a higher rate, but other changes landed in the same days (more Confirmation reviews, which VERIFIED at a high rate). So this does not show a rise caused by the change. It only shows no fall.
- **No split error shows in the rate.** The cost that #12827 named, a probe that the check rewrote and that no second round checked, would lower the rate. The sample is too small to see a fall of a few points. The interval of each window is about 15 points wide.
- **Muse output tokens per review are not measured.** No record or log in the repository holds them. `docs/muse.md` says that Muse reports a percentage of a weekly allowance, not a token count. The 21,000 tokens per call in #12827 came from a loop slot's own log. The saving from 4 calls to 2 per review is the design's value, not a measurement here.
- **Muse is deprecated.** Haiku replaced it as the default reviewer on about 2026-12-16 (#13183), so Muse produces no new reviews that a larger sample could use.

## What is left

To measure the tokens, a loop slot must write each `ask` call's usage to its log, and a person must read it. This is not worth a change now, because Muse is deprecated. The same question for Haiku is open in no issue.
