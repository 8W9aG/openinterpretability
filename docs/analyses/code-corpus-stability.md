# Verdict stability on a code corpus

Issue #3682 continues #3187: how reliable is one verdict? `corpus-stability.md` scanned the same 40 records on fineweb-edu instead of pile-10k. That changed VERIFIED-or-not for about 17% of first readings, through the scan's scale. Its limits said that a corpus less like pile-10k, such as code, could change more. This analysis tests that. Run on 2026-12-10 with `scripts/corpus_stability.py`. The rows are in `code-corpus-stability.jsonl`. Reported, not gated.

**Answer.** On source code, the scale is a median 0.85 times the pile-10k scale, and the change goes one way. 11 of the 20 VERIFIED records lose VERIFIED (55%, 95% CI 34–74%), against 5 of 20 with fineweb-edu. No record that is not VERIFIED becomes VERIFIED. Over all 40 records, VERIFIED-or-not changes for 11 (28%, 16–43%). Weighted to the registry, that is about 15%, because most first readings are not VERIFIED and none of those changed. Each of the 11 records has a code scale of 0.73 times the stored scale or less. So a VERIFIED verdict holds only on a corpus where its pole fires about as strongly as on its own corpus.

## Method

- **Records.** The same 40 records as `corpus-stability.md`: first readings of random native neuron poles under protocol 0.8, all scanned on pile-10k (`ded48cfc…`). There are 10 for each pair of model and outcome: GPT-2 small and Qwen2.5-0.5B, VERIFIED and not.
- **The code corpus.** `open-interpretability corpus --dataset github-code --docs 500 --seed 0 --max-chars 3000`. That is 500 files of `codeparrot/github-code-clean` at commit `c48d40f9`, cut to 3,000 characters, the same size as pile-10k and fineweb-edu (`549de3dd…`).
- **Rescan.** Each pole was scanned on the code corpus with its record's token budget and windows, as in `corpus-stability.md`. The scans ran on the GPU.
- **Judge again.** As in `corpus-stability.md`: each record's stored probe and counterfactual results went through `review_metrics` and `decide` with the code scan's scale, active share and confound baselines.
- **Control.** The same code with each record's own scan gave the stored status for all 39 records that were judged.
- **Statistics.** The plan on #3682 fixed them before the run. They are the scale ratio, the verdict changes with Wilson 95% intervals, and the registry weighting of `corpus-stability.md`. The weights are the registry's first readings on 2026-12-10: 50 VERIFIED and 215 not for GPT-2 small, 63 and 96 for Qwen2.5-0.5B.

```bash
uv run open-interpretability corpus --dataset github-code --docs 500 --seed 0 \
    --max-chars 3000 --out github-code.jsonl
uv run python scripts/corpus_stability.py rescan --sample sample.json \
    --corpus github-code.jsonl --scans scans/
uv run python scripts/corpus_stability.py judge --sample sample.json --scans scans/ \
    --corpus github-code.jsonl --out docs/analyses/code-corpus-stability.jsonl
```

`sample.json` lists the `record` paths of `corpus-stability.jsonl`, in order.

## Results

### One pole is default-on on code

GPT-2 small L6/N328− is active on 57% of the code scan's tokens. So `audit` stops it as default-on (`docs/PROTOCOL.md` §1) and writes no scan. On pile-10k it is REJECTED. On code it can't be audited, so it can't be VERIFIED either. It is counted as no change in VERIFIED-or-not, and it has no row.

### The scale

| Other corpus, scale ÷ pile-10k scale | Median | Quartiles | Range | \|log ratio\|, median |
| --- | --- | --- | --- | --- |
| fineweb-edu (`corpus-stability.md`) | 1.06 | 0.88–1.21 | 0.60–2.29 | 0.16 |
| Code | 0.85 | 0.65–0.99 | 0.32–1.57 | 0.22 |

The code scale is lower for most poles: the median is 0.87 for GPT-2 small and 0.79 for Qwen2.5-0.5B. 4 poles reach less than half their pile-10k maximum on code. The code ratio and the fineweb-edu ratio of a pole are only weakly related (correlation of the log ratios 0.25).

### The verdicts

| Records | VERIFIED-or-not changed | Status changed |
| --- | --- | --- |
| All 40 | 11 (28%, 95% CI 16–43%) | 12 of 39 judged, and 1 stopped |
| GPT-2 small, VERIFIED (10) | 5 | 5 |
| GPT-2 small, not VERIFIED (10) | 0 | 1 of 9, and 1 stopped |
| Qwen2.5-0.5B, VERIFIED (10) | 6 | 6 |
| Qwen2.5-0.5B, not VERIFIED (10) | 0 | 0 |

| Stored → with code | Records |
| --- | --- |
| VERIFIED → VERIFIED | 9 |
| VERIFIED → NEEDS_REVISION | 11 |
| NEEDS_REVISION → NEEDS_REVISION | 12 |
| REJECTED → REJECTED | 6 |
| REJECTED → NEEDS_REVISION | 1 |
| REJECTED → stopped as default-on | 1 |

- **Weighted to the registry.** 9% for GPT-2 small and 24% for Qwen2.5-0.5B, so about 15% over both. That is less than fineweb-edu's 17%, but only because the change is all in the VERIFIED cells, which have the smaller weight. Within VERIFIED records, code changes more than twice as many verdicts as fineweb-edu: 11 of 20 (34–74%) against 5 of 20 (11–47%).
- **A lower scale breaks the counterfactuals.** A counterfactual's Δ is divided by the scale. When the scale is lower, the same raw Δ is larger, and it leaves the tolerance of the predicted Δ. Of the 11 records that lose VERIFIED, 10 fail `counterfactual_reproduction`. 5 also or only fail `specificity`, because a lower threshold makes more hard negatives active. With fineweb-edu, no record failed on counterfactuals: the scale moved both ways and less far.
- **The change follows the scale.** Each record that loses VERIFIED has a code scale of 0.73 times its stored scale or less (0.32–0.73). Of the 9 that keep it, 7 have 0.81 or more, and 2 have 0.69.
- **Balanced accuracy hardly moves.** It changes by 0.011 on average and by a median of 0. The verdicts change at the gates, not in how well the probes separate.
- **The two corpora change different records.** Code and fineweb-edu agree on VERIFIED-or-not for 25 of the 39 judged records. Only 2 records change with both corpora.

## What it means for the question

| Change | VERIFIED-or-not flips | Source |
| --- | --- | --- |
| Another sample seed, same corpus | 5% (weighted, from 1 record) | `scale-seed-stability.md` |
| A pooled scale of 4 seeds | 5% (weighted, from 1 record) | `pooled-scale.md` |
| Another corpus, fineweb-edu | 17% (weighted). 5 of 20 VERIFIED records lose it | `corpus-stability.md` |
| Another corpus, code | 15% (weighted). 11 of 20 VERIFIED records lose it | this analysis |
| A rerun by the same reviewer | 18% | `verdict-stability.md` |

A corpus less like pile-10k does not change more verdicts over the registry's mix, but it changes more VERIFIED verdicts, and always in one direction. A VERIFIED verdict is a claim at the scale of its own corpus. On code, most poles fire less strongly, and then about half of the VERIFIED claims fail their counterfactuals or their specificity. This agrees with `corpus-holdout.md` (#8574): explanations predict less on code, mostly because their poles seldom fire there. A rule that made the scale independent of the corpus would have to choose a reference corpus. A mixed corpus with code in it is one option, but the protocol doesn't make that choice.

## Limits

- **40 records, one code corpus.** The intervals are wide. The code corpus is one sample of one dataset, with many languages and no natural-language documents.
- **One scan per corpus.** The code scans have one sample seed. `scale-seed-stability.md` found that the seed moves the scale much less than the corpus, so this is a small part of the change.
- **The hypothesis and probes are fixed,** as in `corpus-stability.md`. The probes are natural-language text written for a pile-10k hypothesis. Only the scale, the active share and the confound baselines come from code. A proposer that sees the code corpus could write a different hypothesis.
- **One default-on pole.** It has no verdict on code. It is not VERIFIED on pile-10k, so it doesn't change the VERIFIED-or-not count.
