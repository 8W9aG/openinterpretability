# Verified rate per model, corrected by completeness at real pole strengths

Run on 2026-12-25 for issue #15661, step 3 of #9046, with `scripts/corrected_verified_rate.py`. The numbers are in `corrected-verified-rate.json`. The script runs no model.

**Question.** What is each model's verified rate, corrected by the completeness of the pipeline at the strengths of real poles?

## Method

- **Observed rate.** For each model, the share of random-arm explore draws with a record that reached VERIFIED, from the draw ledger (`wiki/ledger/`). A draw counts as random when its audit options have no `--selection`, or `--selection random`. A draw that the scan stopped or that has no record is left out, as in the *finished* form of `verified-ppv.md`.
- **Completeness.** The share of synthetic units that were VERIFIED when their strengths came from real poles of the model: `injection-recovery-real-strengths.md` (gpt2), `-pythia-70m.md` and `-qwen2.5-0.5b.md`. Each run has 16 units.
- **Corrected rate** = observed rate / completeness. Both terms are drawn 100,000 times from Jeffreys posteriors, Beta(k + ½, n − k + ½), seed 9046. The interval is the 2.5th to 97.5th percentile of the ratio, so it holds the uncertainty of both terms.

## Result

| Model | Random draws VERIFIED | Observed | Completeness | Corrected (95% interval) |
| --- | --- | --- | --- | --- |
| gpt2 | 20 of 59 | 33.9% | 16 of 16 (100%) | 35.0% (23.4–48.8) |
| pythia-70m | 193 of 887 | 21.8% | 12 of 16 (75%) | 29.3% (23.0–43.5) |
| Qwen2.5-0.5B | 26 of 67 | 38.8% | 16 of 16 (100%) | 40.0% (28.5–53.3) |
| Qwen2.5-1.5B | 47 of 152 | 30.9% | no run | not corrected |

- **The correction is small where the completeness is 100%.** A completeness of 16 of 16 has a Jeffreys posterior median near 0.98, so the corrected rate is about 3% above the observed one. The interval widens, mostly through the observed rate's own sample size (59 and 67 draws).
- **Only pythia-70m moves much,** from 21.8% to 29.3%. Its completeness is 12 of 16 (Wilson 50.5–89.8), so its interval is wide on the completeness side too.
- **The ranking of the models is unchanged,** and all the intervals overlap. The data do not separate the models' true rates.

## Limits

- **Completeness is measured on 16 units per model.** A rate of 100% on 16 units bounds completeness only to about 0.81 from below. A completeness below 1 would raise every corrected rate.
- **The completeness is for synthetic units with one simple rule.** Real poles can be harder. So the corrected rate is a lower bound on the rate of real features that a perfect pipeline would verify, not an estimate of it.
- **Completeness is not the only error.** The false-positive rate (`verified-ppv.md`) goes the other way: some VERIFIED draws have no learned feature. This page corrects for missed features only.
- **Qwen2.5-1.5B has no run.** Its rate stays uncorrected until a run is made for it.
- **The ledger grows,** so a rerun on a later registry gives other observed counts.
