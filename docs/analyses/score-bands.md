# VERIFIED explanations across the activation range

**Registry read:** commit `053b98902` (2026-12-03), 5,355 records.

Issue #3222. "Neurons Speak in Ranges" (arXiv 2502.06809, `docs/literature/neurons-speak-in-ranges.md`) finds that a concept often sits in one band of a unit's activations. The review counts a window as active at 0.25 × the scan maximum, so an explanation can pass on the top band of its pole alone. This analysis asks how often the explanation of a VERIFIED pole does not hold in the lower bands. Run on 2026-12-03 with `scripts/score_bands.py`. The rows are in `score-bands.jsonl`. Reported, not gated.

## Method

- **The poles.** The standing VERIFIED record of each neuron pole, errata applied, for every model. 966 of them keep explanation scores in 5 bands. This analysis leaves out the 98 VERIFIED attention heads and features.
- **The bands.** Each review runs `open-interpretability score` on held-out text and keeps the result in the record. It sorts the active windows (peak at or above 0.25 × max) by peak and cuts them into 5 bins of equal count. The judge sees 5 windows from each bin, and as many inactive windows. Over all records the bins split at about 0.28, 0.32, 0.36 and 0.44 × max (`score-by-range.md`). So band 1 is the weak end of the active range, just above the line, and band 5 holds the strongest fifth.
- **Band precision.** For band q, `r_q / (r_q + FPR)`, where `r_q` is the judge's recall in the band and FPR its false positive rate on the inactive windows. It is the precision of the explanation on a balanced set of band-q windows and inactive windows, the set that the record's own design draws. The mean leaves out the poles where `r_q + FPR = 0`.
- **Band failure.** A pole fails band q when `r_q ≤ FPR`. Then the judge flags the band's windows no more often than inactive text. So the explanation doesn't tell that band apart (band precision ≤ 0.5).
- **Failures beyond chance.** A band has 5 windows, so a pole can fail a band by chance. Chance fails the top band as often as the bottom one. The *excess* is the share of poles that fail band 1 but not band 5, minus the reverse share. It estimates the share of poles whose explanation fails the weak end for a reason other than chance.
- **Groups.** By model, and by relative depth: `layer / (layers − 1)`, cut into thirds. The JSONL also has a row for each model and layer. Intervals are 95% bootstrap intervals over poles.

## Results

Detection, band 1 (weakest) against band 5 (strongest):

| Group | Poles | Precision, band 1 | Precision, band 5 | Fail band 1 | Fail band 5 | Excess |
| --- | --- | --- | --- | --- | --- | --- |
| All | 966 | 0.65 | 0.81 | 0.49 (0.46–0.53) | 0.23 | 0.26 (0.22–0.29) |
| pythia-70m | 331 | 0.55 | 0.80 | 0.58 (0.52–0.63) | 0.21 | 0.37 (0.31–0.43) |
| GPT-2 | 229 | 0.64 | 0.81 | 0.47 (0.41–0.54) | 0.19 | 0.28 (0.21–0.35) |
| Qwen2.5-0.5B | 315 | 0.72 | 0.82 | 0.45 (0.39–0.50) | 0.28 | 0.16 (0.10–0.23) |
| Qwen2.5-1.5B | 91 | 0.80 | 0.89 | 0.34 (0.23–0.45) | 0.30 | 0.04 (−0.07–0.14) |
| Early third | 337 | 0.68 | 0.87 | 0.50 (0.45–0.56) | 0.19 | 0.31 (0.26–0.38) |
| Middle third | 301 | 0.61 | 0.77 | 0.51 (0.46–0.57) | 0.28 | 0.23 (0.17–0.30) |
| Late third | 328 | 0.65 | 0.80 | 0.46 (0.41–0.52) | 0.23 | 0.23 (0.18–0.29) |

- **Precision falls in the low bands.** Pooled detection precision goes from 0.81 in band 5 to 0.76, 0.72, 0.68 and 0.65 in bands 4 to 1. Recall goes from 0.51 to 0.31, against a false positive rate of 0.12. The fall is steady across the bands, not a step at the bottom.
- **About a quarter of VERIFIED explanations fail the weak end beyond chance.** Half the poles (0.49) fail band 1, against 0.23 that fail band 5. The excess is 0.26 (0.22–0.29). So for roughly one VERIFIED pole in four, the explanation describes the strong firings and not the weak ones just above the line.
- **Fuzzing agrees.** Fuzzing fails more bands at every level. Its recall is lower (0.20 in band 1, 0.35 in band 5), and its false positive rate is 0.035. Its excess is 0.21 (0.17–0.25), and it is above zero for each model.
- **The smaller models fail more.** The excess is largest in pythia-70m (0.37) and GPT-2 (0.28), smaller in Qwen2.5-0.5B (0.16), and not clear of zero in Qwen2.5-1.5B (0.04, 91 poles). Of the layers with at least 15 poles, pythia-70m layer 0 has the largest excess (0.51, 62 poles).
- **Depth matters less than the model.** The early third has the largest excess (0.31), the middle and late thirds 0.23 each. Their intervals overlap.

## What this means

The 0.25 × max line lets an explanation pass on its pole's strong firings while it misses about a quarter of poles' weak ones. That is the risk that "Neurons Speak in Ranges" raises. It is the same trend that `score-by-range.md` found for all records: recall rises with strength. Here it is limited to VERIFIED poles and set against the false positive rate. The review's probes count a probe as active at the same line, so they don't split a pass by band either. The scores are reported, not gated. A gate on band-1 precision, or a range in the claim itself, would need a protocol change, and this analysis doesn't make one.

## Limits

- **Five windows a band.** A pole's band recall is one of 0, 0.2, 0.4, 0.6, 0.8 and 1, so one pole's failure says little. The excess compares failure rates across poles, and only it removes chance.
- **One false positive rate for all bands.** The inactive windows are not split by strength, so band precision uses the same FPR in each band. Inactive windows just under the line are drawn uniformly (#3595), so they are rare.
- **Mixed judges and protocols.** Each pole's standing record has its own judge and protocol version. Judge levels differ (`score-by-range.md`), so a model's numbers partly reflect which judges scored it.
- **The maximum comes from the scan.** Bands are cut on held-out text, but the line is a share of the scan's maximum.
