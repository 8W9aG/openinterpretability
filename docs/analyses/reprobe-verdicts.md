# Verdicts on a new probe set from the same reviewer

Run on 2026-12-09 for issue #10661, with `scripts/reprobe_verdicts.py`. The sample is in `reprobe-verdicts/sample.json`, the new probe sets are in `reprobe-verdicts/probes/`, and the rows are in `reprobe-verdicts.jsonl`, one per record. Reported, not gated.

The question: on #5556, a new probe set from the same reviewer model rejected 5 of 13 VERIFIED Pythia-70m explanations. It rejected them on the model that the proposer wrote them for. #5556 chose those 13 because they fail at a training checkpoint. On a random sample across models, how often does a VERIFIED verdict hold when the same reviewer writes a new probe set?

## Method

- **Records.** Each pole's newest record that Muse (`external/muse-spark-1.3`) reviewed under protocol 0.10 or 0.11. The pools are 348 VERIFIED and 181 REJECTED records. With seed 10661, the script drew 40 VERIFIED and 20 REJECTED records: 30 from Pythia-70m, 13 from GPT-2, 11 from Qwen2.5-0.5B and 6 from Qwen2.5-1.5B.
- **New probe sets.** For each record, `review --audit-file <record> --emit-prompt` wrote the reviewer prompt. This prompt doesn't contain the record's probes. A new Muse session answered it (`ask --provider muse --agent neuron-reviewer`), and one token-check round followed (`review --check-probes`), as in the original reviews. 59 sets have 30 probes and one has 29.
- **Decision.** The script runs the review's own decision, `evaluate_submission`, with the record's submission, policy and reviewer name, in the model revision and dtype that the record pins. It runs two times: once on the record's own probes (the control, as `reproduce` does) and once on the new set. Everything except the probes is the same in the two runs.
- **Interval.** Wilson 95%.

## Results

**All 60 controls reproduce the recorded status.** So each change below comes from the new probes, not from code changes since the record.

| Recorded | Same status on the new set | 95% CI | Other outcomes |
| --- | --- | --- | --- |
| VERIFIED | 21 / 40 = 52% | 37%–67% | 18 NEEDS_REVISION, 1 REJECTED |
| REJECTED | 13 / 20 = 65% | 43%–82% | 7 NEEDS_REVISION, 0 VERIFIED |

- **Only half of the VERIFIED verdicts hold.** On random submissions, two 30-probe reviews by one reviewer agree on VERIFIED-or-not 90% of the time (`verdict-stability.md`). This is far below that. It is also below the 66% that a *different* reviewer model kept (`probe-hardness.md`). Part of the gap may be selection. A verdict that passed its gates once is more likely than a random one to sit just above them. But the margin on the first set doesn't predict the outcome here.
- **The margin on the first set doesn't predict a hold.** The margin is the smaller of specificity and sensitivity, each minus its gate. 13 of the 40 VERIFIED records sit exactly at a gate (margin 0). Below a margin of 0.1, 11 of 21 hold (52%, 32%–72%). At 0.1 or more, 10 of 19 hold (53%, 32%–73%).
- **Most flips are not near the gate.** Of the 19 VERIFIED records that flip, 13 miss a rate gate on the new set by 0.1 or more. Four miss by 0.05 or less. One misses only `beats_confound_baseline`, and one only `enough_hard_negatives`: Muse wrote near-duplicate hard negatives, so the clusters were too few.
- **The gates that fail are specificity and the confound baseline.** Specificity fails in 11 flips and sensitivity in 6. `beats_confound_baseline` fails in 11, nearly always with a rate gate: when the new probes break the explanation, a trivial rule explains them as well. This matches `verdict-stability.md`, where the same two gates caused most flips.
- **No REJECTED verdict became VERIFIED.** The 7 that changed went to NEEDS_REVISION. In 5, the new set's balanced accuracy was above the rejection line, but the gates still failed. In 2, the new set had too few distinct hard negatives to reject. So a new probe set takes VERIFIED verdicts away much more often than it gives them.
- **By model**, VERIFIED holds for 9 of 18 Pythia-70m, 6 of 9 GPT-2, 4 of 9 Qwen2.5-0.5B and 2 of 4 Qwen2.5-1.5B records. The groups are too small to compare.

## What it means

A VERIFIED verdict today is the outcome of one probe set, and on another set from the same reviewer it holds about half the time. So the registry's VERIFIED count is closer to "passed once" than to "passes". A decision rule that needs two independent probe sets to pass would cut the VERIFIED rate, by about half on this sample. It would need a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). Issue #10730 holds that proposal for the maintainer's decision.

## Limits

- **One reviewer model.** Only Muse records are in the sample. The Sonnet and DeepSeek records (more than half of the VERIFIED records) are not measured.
- **The prompt is today's.** `--emit-prompt` writes today's reviewer prompt. The reviewers of the protocol 0.10 records saw an earlier prompt. The decision uses each record's own policy, so the gates are the same.
- **One new set per record.** With one set, a record's own hold rate is unknown: the 52% is a rate over records.
- **Dtype.** The script decided each record in the dtype that it pins. The last Qwen2.5-1.5B record ran on the GPU in bfloat16, the others on the CPU, because the CPU run in bfloat16 was too slow. Its control reproduces.
