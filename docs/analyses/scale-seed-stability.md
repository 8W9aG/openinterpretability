# The scale across sample seeds of one corpus

Issue #3682 continues #3187: how reliable is one verdict? `corpus-stability.md` found that another scan corpus changes VERIFIED-or-not for about 17% of first readings, through the scan's scale. A scan with a token budget reads a seeded sample of the corpus's documents (`CorpusSample`, protocol 0.7). So the scale can also change within one corpus, when only the sample seed changes. This analysis measures that. Run on 2026-12-10 with `scripts/corpus_stability.py --sample-seed`. The rows are in `scale-seed-stability.jsonl`. Reported, not gated.

**Answer.** The sample seed changes VERIFIED-or-not for 1 of 40 records at each seed, and the same record changes at every seed. Weighted to the registry, that is about 5% of first readings, against 17% for another corpus. The scale moves much less than between corpora: the median ratio to the stored scale is 1.00, and the quartiles are 1.00 and 1.00.

## Method

- **Records.** The same 40 records as `corpus-stability.md`: first readings of random native neuron poles under protocol 0.8. There are 10 for each pair of model and outcome: GPT-2 small and Qwen2.5-0.5B, VERIFIED and not. The list is the `record` field of `corpus-stability.jsonl`, so the sample doesn't change as the registry grows.
- **Rescan.** Each pole was scanned again on its own corpus, pile-10k (`ded48cfc…`), at sample seeds 1, 2 and 3. The stored scans used seed 0. Each rescan kept the record's token budget and windows.
- **Judge again.** As in `corpus-stability.md`: each record's stored probe and counterfactual results went through `review_metrics` and `decide` with the rescan's scale, threshold, active share and confound baselines.
- **Control.** The same code with each record's own scan gave the stored status for all 40 records, at each seed.
- **Statistics.** The plan on #3682 fixed them before the run. They are the ratio of each rescan's scale to the stored scale, and each record's coefficient of variation over its 4 scales. They also include the verdict changes per seed, with Wilson 95% intervals.

The commands, for each seed `S`:

```bash
jq -r .record docs/analyses/corpus-stability.jsonl | jq -R . | jq -s . > sample.json
uv run python scripts/corpus_stability.py rescan --sample sample.json \
    --corpus corpus.jsonl --scans scans/ --sample-seed S
uv run python scripts/corpus_stability.py judge --sample sample.json --scans scans/ \
    --corpus corpus.jsonl --out seedS.jsonl --sample-seed S
```

## Results

| Seed | VERIFIED-or-not changed | Status changed | Mean change of balanced accuracy |
| --- | --- | --- | --- |
| 1 | 1 of 40 (95% CI 0.4–13%) | 1 (0.4–13%) | 0.006 |
| 2 | 1 of 40 (0.4–13%) | 1 (0.4–13%) | 0.002 |
| 3 | 1 of 40 (0.4–13%) | 2 (1.4–17%) | 0.008 |
| All 120 rescans | 3 (0.9–7.1%) | 4 (1.3–8.3%) | |

- **One record changes at every seed.** GPT-2 small L8/N1020+ is NEEDS_REVISION with its stored scan, and VERIFIED at seeds 1, 2 and 3. Its scale is 1.12 times the stored one at each seed. So the seed-0 sample left out the document with the pole's peak, and every other seed took it. With fineweb-edu, this record also became VERIFIED.
- **One more status changes at one seed.** GPT-2 small L11/N48+ goes from REJECTED to NEEDS_REVISION at seed 3, with a scale 0.93 times the stored one. It made the same change with fineweb-edu.
- **No Qwen2.5-0.5B record changes,** and no VERIFIED record loses VERIFIED.
- **Weighted to the registry.** All the changes are in the GPT-2 small cell that is not VERIFIED. That cell has 215 of the 265 GPT-2 first readings in the registry. So the weighted rate is 1/10 × 215/265 = 8% for GPT-2 small and 0% for Qwen2.5-0.5B. Over both (265 and 159 first readings), it is 5%. One record gives all of it, so this number is not precise.

### The scale

| Rescan scale ÷ stored scale | Median | Quartiles | Range | Within 0.1% |
| --- | --- | --- | --- | --- |
| Another sample seed (120 rescans) | 1.00 | 1.00–1.00 | 0.82–1.12 | 102 of 120 |
| Another corpus (`corpus-stability.md`, 40) | 1.06 | 0.88–1.21 | 0.60–2.29 | not measured |

Each record's coefficient of variation over its 4 scales has a median of 0, an upper quartile of 0.009 and a maximum of 0.084. 28 of 40 records keep their scale within 0.1% at all 3 seeds. The scale is the maximum over the sample. It changes only when the seed adds or drops the document with the peak, and most seeds don't.

## Why the seed changes so little

The token budget, 200,000 tokens, takes most of pile-10k's 500 documents. A GPT-2 small sample takes 422–437 of them, and a Qwen2.5-0.5B sample takes 473–477. So two seeds share most of their documents, and the peak document is usually in both. One record (Qwen2.5-0.5B L7/N4292−) was scanned with no budget. It reads every document at every seed, so it is a second control: its scale didn't change.

This holds for this corpus and this budget. A corpus much larger than the budget gives samples that share fewer documents, and then the seed would move the scale more.

## What it means for the question

| Change | VERIFIED-or-not flips | Source |
| --- | --- | --- |
| Another sample seed, same corpus and probes | 5% (weighted, from 1 record) | this analysis |
| Another corpus, same probes | 17% (weighted) | `corpus-stability.md` |
| A rerun by the same reviewer | 18% | `verdict-stability.md` |

Most of the corpus effect is a change of corpus, not a change of sample. The sample seed adds little noise at this budget. But one record shows the mechanism. Its stored sample leaves out the peak document, so its scale is too low, and every other sample gives another verdict. A scale over a larger or pooled scan, the first part of #3682, would remove that case. `pooled-scale.md` shows that it does, and that it leaves most of the corpus effect.

## Limits

- **40 records, 3 seeds.** All the verdict changes come from 2 records, so the intervals are wide.
- **One corpus and one budget.** Each sample takes 84–95% of the corpus's documents. Another corpus or budget gives a different overlap.
- **The hypothesis and probes are fixed,** as in `corpus-stability.md`. A proposer that saw the new sample's examples could write another hypothesis.
