# Does an explanation that names each cluster detect better?

Built on 2026-12-04 for issue #8993, with `scripts/head_cluster_explanations.py`. The rows are in `head-cluster-explanations.jsonl`, one for each head. The summary is in `head-cluster-explanations.summary.json`.

**Registry read:** commit `a1a9fe055` (2026-12-04).

## The question

[`head-clusters.md`](head-clusters.md) (#8936) ran a PCA and k-means on a head's Q, K and O at its top (query, key) pairs. 51 of 56 heads with a VERIFIED record split in at least one set. Its prediction P2 is this: for a head that splits, an explanation that names each cluster scores higher on held-out detection than the record's explanation. This page tests P2.

## The method

1. **Heads.** The 51 heads of `head-clusters.jsonl` with a clustered set. The script computes the clusters again on each head's first record, in bfloat16 on the GPU, as in #8936. All 51 heads get the same cluster sizes as the stored rows.
2. **Cluster explanations.** For each head, a proposer (a Claude Code subagent) sees the 3 pairs nearest each cluster's centre. It also sees the set that split and the head's place in the model. It writes one explanation for each cluster. It doesn't see the record's explanation or the record's top examples. The script joins them into one explanation: "The head does one of N things. (1) … (2) …".
3. **Scoring.** A judge scores both explanations for detection on the same held-out windows: those of the head's latest VERIFIED record. The judge is the explanation-judge subagent on Claude Haiku 5.5 (`external/claude-haiku-5-5`). For 28 heads, that judge already scored the record's explanation, so the script reuses its stored answer. For the other 23, another judge scored the record, so the Haiku judge scores the record's explanation again here. The score is the balanced accuracy of the judge's answer against the windows' labels. Each row of the jsonl holds the judge's new answers, so the row and the record's windows give each score again.
4. **Test.** The plan fixed the test before the scoring. It is a one-sided, paired sign-flip permutation test on the mean difference (cluster minus record), with 20,000 flips and seed 0. The data support P2 when the mean is above 0 and p < 0.05. The 95% interval is a bootstrap over heads, with 10,000 resamples. The plan drops a head only if its judge answer is invalid after one retry. No answer was invalid.

## Results

| | Heads | Record | Cluster | Difference | Wins / ties / losses |
| --- | --- | --- | --- | --- | --- |
| pythia-70m | 39 | 0.604 | 0.549 | −0.055 | 9 / 6 / 24 |
| GPT-2 | 8 | 0.610 | 0.515 | −0.095 | 1 / 0 / 7 |
| Qwen2.5-0.5B | 2 | 0.580 | 0.550 | −0.030 | 1 / 0 / 1 |
| Qwen2.5-1.5B | 2 | 0.630 | 0.650 | +0.020 | 1 / 1 / 0 |
| **All** | **51** | **0.605** | **0.547** | **−0.058** | **12 / 7 / 32** |

**Table 1.** Mean detection balanced accuracy on the record's held-out windows. A win is a head where the cluster explanation scores higher.

- **P2 is not supported.** The mean difference is −0.058, with a 95% interval of [−0.087, −0.030] and a permutation p of 0.99995. The cluster explanation scores lower than the record's in 32 of 51 heads.
- **The judge doesn't explain it.** On the 28 heads with a reused answer, the mean difference is −0.060. On the 23 heads judged again, it is −0.055.
- **More clusters don't help.** The mean difference is −0.075 for the 26 heads with 2 clusters, −0.052 for the 12 with 3, and −0.028 for the 13 with 4.

## Why the cluster explanations lose

The largest losses show the pattern. The record's explanation of pythia-70m L0-H1 covers each newline after a short line, and the weaker cases after '.', '?' and ':'. It scores 0.84. The cluster explanation names two narrow contexts, such as the newline after a StackExchange 'A:' marker, and scores 0.50. L1-H5 is similar: the record says "broad previous-token head, weak on most prose, strong after 'how'", and scores 0.78. The clusters name only the strong cases, and score 0.50.

A cluster is a group of the head's strongest pairs. So an explanation of the clusters describes the peaks, and leaves out the broad, weak activity that the record's explanation learned over its rounds. Detection on held-out windows counts that weak activity. Naming the clusters splits the peaks finely, but it doesn't add the part of the behaviour that the windows test most.

## Limits

- **The two sides saw different evidence.** The proposer saw only the 3 pairs nearest each cluster's centre. The record's explanation came from the full top examples and one or more review rounds. The test asks whether cluster explanations alone beat the record, and not whether the clusters add to the record. A second arm, a proposer that sees the record's explanation and splits it by cluster, would test that. #9012 holds it.
- **The clusters depend on the dtype.** In float32, 18 of the 51 heads get other cluster sizes. This test uses the bfloat16 clusters that #8936 showed to the proposer.
- **Most heads are from one model.** 39 of the 51 heads are from pythia-70m. The two Qwen models have 2 heads each, too few to read alone.
- **One judge, one answer.** Each side of each pair has one Haiku answer. By mistake, two judges answered some prompts, and the later answer replaced the earlier one. Each answer that the test uses is one complete judgement.
