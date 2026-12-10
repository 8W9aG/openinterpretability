# Fresh readings on two scan corpora

Issue #3682 continues #3187: how reliable is one verdict? `corpus-stability.md` kept each hypothesis and its probes fixed and changed only the scan corpus. Its limits said that a proposer that sees the other corpus's top examples could write a different hypothesis. This analysis lets the proposer and the reviewer work again on each corpus. Run on 2026-12-10 with `scripts/free_hypothesis_corpus.py`. The rows are in `free-hypothesis-corpus.jsonl`. Reported, not gated.

**Answer.** Each of 16 units was read twice: once from a pile-10k scan and once from a fineweb-edu scan. The two readings disagree on VERIFIED-or-not for 5 of the 16 units (31%, 95% CI 14–56%). That is not more than two readings of a unit usually disagree: a later reading by another reviewer changes about 33% (`corpus-stability.md`, *What it means for the question*). So this sample shows no corpus effect larger than the noise of a new reading. With 16 units, it can't exclude an effect of about 20 points. In 9 of the 16 units, the two proposers wrote the same idea. A reading that flips is not always a different idea: in 4 of the 5 flips, the two hypotheses share their idea in full or in part.

## Method

- **Units.** 16 records of `corpus-stability.jsonl`: the first 4 in its order for each pair of model and stored outcome. The models are Qwen2.5-0.5B and GPT-2 small, and the outcomes are VERIFIED and not VERIFIED. Each record is a first reading under protocol 0.8, scanned on pile-10k (`ded48cfc…`).
- **Scans.** Each unit was scanned on pile-10k again and on fineweb-edu (`3e64a923…`), with its record's token budget and windows (`open-interpretability audit --evidence-out`). The pile-10k scans gave the stored scale for all 16 units.
- **Proposer.** A `neuron-proposer` subagent (claude-opus-5-5) read each scan's proposer prompt and wrote a hypothesis. It was told not to read the wiki or earlier records of the unit. The prompt itself has the unit's earlier attempts (see *Limits*).
- **Reviewer.** A `neuron-reviewer` subagent (claude-sonnet-5-5) wrote 20 probes for each hypothesis from `open-interpretability review --emit-prompt`. Each reviewer saw one hypothesis only, not the other arm's.
- **Measure.** `review_probes` (`scripts/null_calibration.py`) measured the probes, the counterfactuals and the confound baselines against that arm's scan, and gave the verdict. Causal metrics were not measured, because no gate reads them.
- **Statistics.** The **Deviation** on #3682 fixed them before the run. They are:
  - the VERIFIED-or-not disagreement between the two fresh readings, with a Wilson 95% interval;
  - the same disagreement between the pile-10k fresh reading and the stored reading;
  - the difference of the two, with a paired bootstrap over units (10,000 draws, seed 0).

```bash
uv run python scripts/free_hypothesis_corpus.py select --sample docs/analyses/corpus-stability.jsonl \
    --work work/ --per-cell 4
uv run python scripts/free_hypothesis_corpus.py scan --work work/ --arm pile --corpus pile-10k.jsonl
uv run python scripts/free_hypothesis_corpus.py scan --work work/ --arm fineweb --corpus fineweb.jsonl
# A neuron-proposer answers work/<unit>/<arm>/ev.prompt.md.
uv run python scripts/free_hypothesis_corpus.py submit --work work/ --arm pile \
    --agent-model external/claude-opus-5-5
# A neuron-reviewer answers exchange/free-hypothesis/<unit>-<arm>/review.prompt.md.
uv run python scripts/free_hypothesis_corpus.py measure --work work/ --arm pile \
    --agent-model external/claude-sonnet-5-5
uv run python scripts/free_hypothesis_corpus.py report --work work/ \
    --out docs/analyses/free-hypothesis-corpus.jsonl
```

`submit` and `measure` run once for each arm. `fineweb.jsonl` is rebuilt with `open-interpretability corpus --same-as` on a fineweb-edu record, as in `corpus-stability.md`.

## Results

| Comparison | VERIFIED-or-not differs | Rate (95% CI) |
| --- | --- | --- |
| pile-10k fresh reading against fineweb-edu fresh reading | 5 of 16 | 31% (14–56%) |
| pile-10k fresh reading against stored reading | 10 of 16 | 62% (39–82%) |
| fineweb-edu fresh reading against stored reading | 5 of 16 | 31% (14–56%) |

| Unit group | Stored VERIFIED | pile-10k VERIFIED | fineweb-edu VERIFIED | Fresh readings differ |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B, stored not VERIFIED (4) | 0 | 3 | 2 | 1 |
| Qwen2.5-0.5B, stored VERIFIED (4) | 4 | 4 | 4 | 0 |
| GPT-2 small, stored not VERIFIED (4) | 0 | 3 | 1 | 2 |
| GPT-2 small, stored VERIFIED (4) | 4 | 0 | 2 | 2 |
| All 16 | 8 | 10 | 9 | 5 |

- **The fresh readings agree with each other more than with the stored reading.** The difference is −31 points (paired bootstrap 95% CI −56 to −12). This doesn't show that the corpus matters less than a new reading. Both fresh readings had the stored attempt in their prompt, and the stored reading didn't. See *Limits*.
- **A later reading fixes a failed one.** 6 of the 8 units that were not VERIFIED became VERIFIED on pile-10k. The proposer prompt shows the probes that broke the earlier attempt, and the new hypotheses name them.
- **GPT-2's VERIFIED units lost VERIFIED on pile-10k.** All 4 failed specificity, one also the confound baseline. On fineweb-edu, 2 of the 4 held.
- **Every flip of the fresh readings is at a gate.** In 4 of the 5 flips, the reading that lost VERIFIED failed specificity only: u09 and u10 on fineweb-edu, u12 and u15 on pile-10k. In the fifth (u01), the fineweb-edu reading failed sensitivity and the confound baseline.

### The two hypotheses side by side

One reader (the author of this page) compared each unit's two hypotheses. The reader knew which corpus each came from.

| Same idea | Partly the same | Different |
| --- | --- | --- |
| 9 (u00, u02, u04–u09, u13) | 6 (u03, u10, u11, u12, u14, u15) | 1 (u01) |

- **The same idea, worded again.** For example, u13 is a token detector for the subword 'oph' and a fixed word list on both corpora. u08 fires on 'among' and 'atop' on both.
- **Partly the same.** Each corpus adds or drops a branch. For example, on u10 the pile-10k reading covers computer security, defence and elections. The fineweb-edu reading covers military bodies and network protocols. On u14 the pile-10k reading is about HTML closing tags and Java class names, and the fineweb-edu reading is about function words in running prose.
- **Different.** On u01, the pile-10k reading is a weak detector of nested code syntax. The fineweb-edu reading fires inside fixed formal names, such as 'Bureau of'. These readings flipped: the fineweb-edu one failed sensitivity.
- **Flips and ideas.** Of the 5 flips, 1 is the different unit (u01), 3 are partly the same (u10, u12, u15) and 1 is the same idea (u09). So most of the noise is in the probes and the gates, not in which idea the proposer chose.

## What it means for the question

| Change | VERIFIED-or-not flips | Source |
| --- | --- | --- |
| A rerun of the review by the same reviewer | 18% | `verdict-stability.md` |
| Another corpus, same hypothesis and probes | 17.5% (7 of 40) | `corpus-stability.md` |
| A later reading by another reviewer model, with new probes | 33% (61 of 187 pairs) | `registry-stats.md`, not a random sample |
| Two fresh readings, each on its own corpus | 31% (5 of 16), not weighted | this analysis |

Two fresh readings on different corpora disagree about as often as any two readings do. The corpus changes which examples the proposer sees, and in 7 of 16 units the idea changed in part or in full. But the verdict noise that follows is not larger than the noise of a new reading on the same corpus. A protocol that wants a stable verdict must first reduce the reading noise. Choosing a corpus doesn't help much until then.

## Limits

- **16 units.** The intervals are wide. The sample has as many VERIFIED records as not, and it is not weighted to the registry.
- **Each fresh reading is a later reading.** The proposer prompt (`ev.prompt.md`) shows the unit's earlier attempts from the wiki, with their probes. Both arms saw the same history, so the comparison of the two fresh readings is fair. But the comparison with the stored first reading is not: it mixes the corpus with what a later reading learns. That is why 6 of 8 failed units became VERIFIED.
- **No second reading on the same corpus.** The design compares the fresh readings with the stored one to estimate a new reading's noise. A second fresh reading on pile-10k would estimate it without the history effect. It would cost 16 more proposer and reviewer runs.
- **One reader for the side-by-side, not blind.** The reader knew the corpus of each hypothesis and the verdicts.
- **Not the full audit.** There was no mock reviewer, no causal metrics and no token check of the probes. The registry's audits have these. The verdicts here use the same gates and thresholds.
