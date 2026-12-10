# Jev's ranking of where a claim and its unit disagree

Run on 2026-12-09 for issue #9221, with `scripts/disagreement_calibration.py`. The numbers are in [`disagreement-ranking.json`](disagreement-ranking.json). Reported, not gated. No model runs, and Jev's answers never enter a gate, a verdict or a record.

`measure --disagreements` shows the proposer the texts where its draft fails. The unit's side is a measurement. The claim's side is Jev's reading of the hypothesis (`jev.predict_labels`). The command gives two lists, the most confident disagreement first:

- **too narrow:** the unit fires, and the claim says inactive. These texts cost specificity, the share of predicted-inactive texts that are inactive.
- **too broad:** the unit is quiet, and the claim says active. These texts cost sensitivity.

Two questions: do the texts at the top of each list fail in a review, and does Jev's reading tell which counterfactual pairs change?

## Method

- **Records.** The newest review of each of 600 neuron poles, drawn at random (seed 0) from the registry's detector claims.
- **Probes.** Their 14,933 measured hard negatives and positive holdouts. The reviewer labelled each one with what the hypothesis predicts. A probe failed when the unit did something else: 3,960 did.
- **Ranking.** `rank_disagreements`, the function that the command uses, ranks each unit's probes from Jev's reading and the measured activity. It never sees the reviewer's label.
- **Control.** As many probes in random order, from the same unit and with the same measured activity. So the control also knows if the unit fired, and the gain is Jev's alone.
- **Pairs.** The 4,370 measured counterfactual pairs of the same submissions. Jev reads each side on its own. The score is the difference between the two probabilities. A pair changed when its observed delta is above the review's absolute tolerance.
- **Cutoffs.** The best balanced accuracy on a grid of 0.05, with 5-fold cross-validation over the units.
- **Intervals.** 95% percentile bootstrap over the units (2,000 draws, seed 0).

```bash
uv run python scripts/disagreement_calibration.py \
    --cache logs/disagreements.jsonl --out docs/analyses/disagreement-ranking.json
```

## Results

**Jev reads the claim well.** Against the reviewer's labels, its AUROC is 0.901. All five folds chose the cutoff 0.65, with a held-out balanced accuracy of 0.827. Its accuracy against activations is much lower (0.62 to 0.65, `experiment-throughput.md`), but that also counts the claims that are wrong. Here the unit is measured, so Jev only has to read the claim.

**The top of each list is mostly real failures.**

| List | Top | Units | Texts listed | Failed the review | Random order | Gain, in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| too narrow | 1 | 481 | 481 | **85.2%** | 39.4% | +45.8 (42.8 to 49.0) |
| too narrow | 3 | 481 | 1,160 | 81.6% | 42.4% | +39.3 (36.8 to 41.8) |
| too narrow | 5 | 481 | 1,573 | 81.1% | 44.6% | +36.6 (34.3 to 38.9) |
| too narrow | 8 | 481 | 1,906 | 81.1% | 46.7% | +34.4 (32.2 to 36.6) |
| too broad | 1 | 493 | 493 | **60.0%** | 15.6% | +44.4 (40.5 to 48.5) |
| too broad | 3 | 493 | 1,161 | 55.8% | 17.0% | +38.8 (35.8 to 41.8) |
| too broad | 5 | 493 | 1,562 | 54.0% | 18.2% | +35.8 (33.2 to 38.5) |
| too broad | 8 | 493 | 1,851 | 50.6% | 18.9% | +31.6 (29.1 to 34.3) |

A unit counts only when its list has a text. Each list has at most 8 texts. The first list shows 58% of the probes that failed because the unit fired. The second shows 72% of those that failed because it stayed quiet.

**The same reading tells which pairs change.** The difference between the two sides has AUROC 0.850. The cutoff 0.25 is best on all units (three folds chose it, and two chose 0.20). The held-out balanced accuracy is 0.774. On a first sample of 100 units, a direct question about each pair did no better (0.829, against 0.850 for the difference). So the command asks one kind of question.

## Decision

- `CLAIM_THRESHOLD = 0.65` and `CHANGE_THRESHOLD = 0.25` in `openinterpretability/agents/jev.py`.
- Both lists ship, with at most 8 texts each. About half of the 8 in the *too broad* list are real failures, so the proposer's prompt says that Jev can misread a claim.
- A pair is marked `keep` when the change that the claim predicts is the measured one, and the pair passes the review's delta check (#9210).

## Limits

- **The texts are the reviewer's.** The proposer's candidates are corpus windows, its own texts and a mock reviewer's probes. Jev can read those better or worse, and corpus windows are longer and less tidy than probes.
- **The reviewer's label is the truth here.** Some labels are wrong (`label-flags.md`), so part of Jev's error is the reviewer's.
- **The pairs were chosen.** A proposer wrote each pair to show its claim, so most of them change (3,116 of 4,370). Pairs that nobody picked can be harder.
- **Finding a failure is not fixing it.** This page can't say if the lists raise the share of VERIFIED verdicts. That needs a paired A/B, as #9875 plans for the near misses.
