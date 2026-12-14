# The scale over a larger scan of one corpus

Issue #3682 continues #3187: how reliable is one verdict? `corpus-stability.md` found that another scan corpus changes VERIFIED-or-not for about 17% of first readings, through the scan's scale. `scale-seed-stability.md` found that another sample seed of the same corpus changes it for about 5%. Both analyses proposed a scale over a larger scan to reduce the change. This analysis tests that proposal. Run on 2026-12-10 with `scripts/corpus_stability.py pooled`. The rows are in `pooled-scale.jsonl`. Reported, not gated.

**Answer.** A scale over a pile-10k scan four times as large changes VERIFIED-or-not for 1 of 40 records, about 5% when weighted to the registry. That record is the one whose stored sample left out its peak document. The larger scan does not bring pile-10k's scale closer to fineweb-edu's: the median distance is the same. The disagreement with fineweb-edu goes from 7 to 6 of 40 records, or from about 17% to 12% when weighted. That one record gives all of the change. So a larger scan removes the sampling noise, but most of the corpus effect stays.

## Method

- **Records.** The same 40 records as `corpus-stability.md` and `scale-seed-stability.md`: first readings of random native neuron poles under protocol 0.8. There are 10 for each pair of model and outcome: GPT-2 small and Qwen2.5-0.5B, VERIFIED and not.
- **The pooled scan.** Each record has its stored scan on pile-10k (`ded48cfc…`, sample seed 0) and the 3 rescans at sample seeds 1, 2 and 3 from `scale-seed-stability.md`. Together they are a scan of pile-10k with four times the token budget. No new scan was made.
- **The pooled scale.** It is the maximum of the 4 scales. The active share and the confound baselines come from the scan that holds that maximum. On a tie, the stored scan is used.
- **Judge again.** As in `corpus-stability.md`: each record's stored probe and counterfactual results went through `review_metrics` and `decide` with the pooled scale and that scan's statistics.
- **The other corpus.** The fineweb-edu scale and verdict of each record come from `corpus-stability.jsonl`. Those scans were not kept, so fineweb-edu stays one scan.
- **Statistics.** The plan on #3682 fixed them before the run. They are the verdict changes from the stored verdict, with Wilson 95% intervals, and the registry weighting of `corpus-stability.md`. They also include the distance between the fineweb-edu scale and each pile-10k scale, as the absolute log ratio. The last is the VERIFIED-or-not disagreement of the fineweb-edu verdict with each pile-10k verdict.

The command, after the seed rescans of `scale-seed-stability.md`:

```bash
uv run python scripts/corpus_stability.py pooled --sample sample.json --scans scans/ \
    --other docs/analyses/corpus-stability.jsonl --out docs/analyses/pooled-scale.jsonl
```

## Results

### The pooled scale against the stored scale

- **Which scan holds the maximum.** The stored scan for 15 records, seed 1 for 22, and seed 2 for 3. For 21 of the 25 records where a rescan holds it, the rescan's maximum is the same as the stored one, within 0.1%.
- **The scale.** The pooled scale is more than 0.1% larger than the stored scale for 4 records: 1.002, 1.08, 1.12 and 1.12 times.
- **The verdict.** VERIFIED-or-not changes for 1 of 40 records (95% CI 0.4–13%), and so does the status. GPT-2 small L8/N1020+ goes from NEEDS_REVISION to VERIFIED, as it did at each seed and with fineweb-edu. No VERIFIED record loses VERIFIED.
- **Weighted to the registry.** The change is in the GPT-2 small cell that is not VERIFIED, as in `scale-seed-stability.md`. So it is about 5% over both models, from one record.

### The corpus effect

| Distance from the fineweb-edu scale, \|log ratio\| | Median | Quartiles |
| --- | --- | --- |
| To the stored pile-10k scale | 0.16 | 0.085–0.25 |
| To the pooled pile-10k scale | 0.16 | 0.088–0.25 |

The pooled scale is nearer to fineweb-edu's for 15 records, farther for 7 and the same for 18. The changes are small, so the quartiles hardly move.

| fineweb-edu verdict against | VERIFIED-or-not disagrees | Weighted | Status disagrees |
| --- | --- | --- | --- |
| The stored pile-10k verdict | 7 of 40 (95% CI 8.7–32%) | 17% | 10 of 40 |
| The pooled pile-10k verdict | 6 of 40 (7.1–29%) | 12% | 9 of 40 |

The record that leaves the disagreement is GPT-2 small L8/N1020+. The other 6 disagree with both pile-10k verdicts. By cell, the disagreement is 2, 1, 3 and 0 records for GPT-2 small VERIFIED, GPT-2 small not VERIFIED, Qwen2.5-0.5B VERIFIED and Qwen2.5-0.5B not VERIFIED. The weighting gives 12% for GPT-2 small and 12% for Qwen2.5-0.5B. The GPT-2 small cell that is not VERIFIED has 215 of the 265 first readings. So the one record moves the weighted rate by 5 points.

## What it means for the question

| Change | VERIFIED-or-not flips | Source |
| --- | --- | --- |
| A pooled scale of 4 seeds, against the stored scale | 5% (weighted, from 1 record) | this analysis |
| Another sample seed, same corpus and probes | 5% (weighted, from 1 record) | `scale-seed-stability.md` |
| Another corpus, against the stored scale | 17% (weighted) | `corpus-stability.md` |
| Another corpus, against the pooled scale | 12% (weighted) | this analysis |
| A rerun by the same reviewer | 18% | `verdict-stability.md` |

A larger scan of the same corpus fixes the case that the seed analysis found: a sample that leaves out the peak document. With the pooled scale, the sample seed can't change the scale, because every seed is in the pool. But it is not a remedy for the corpus effect. The fineweb-edu scale is as far from the pooled pile-10k scale as from the stored one. The corpus effect comes from the corpus's content, not from the sample's size. A scale that varies less between corpora would need to pool the corpora, not the samples of one corpus. Then it is a choice of reference corpus, which the protocol doesn't make.

## Limits

- **40 records.** One record gives all the changes, so the intervals are wide and the weighted rates are not precise.
- **Only pile-10k is pooled.** The fineweb-edu side is one scan. A pooled fineweb-edu scan could move some of its scales, so the remaining corpus effect could be a little smaller.
- **Four samples of one corpus.** Each sample takes 84–95% of the corpus's 500 documents, so the pool reads all or almost all of pile-10k. A scan of more documents than the corpus has is not possible here. A larger corpus could raise the scale more.
- **The hypothesis and probes are fixed,** as in `corpus-stability.md`.
