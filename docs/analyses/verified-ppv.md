# What a VERIFIED verdict means: the positive predictive value

Run on 2026-12-04 for issue #3580, section 1, with `scripts/verified_ppv.py`. The numbers are in `verified-ppv.json`. Reported, not gated. The script runs no model.

The question: when the registry says VERIFIED, what is the probability that the unit has the feature that its explanation claims? This probability is the positive predictive value (PPV). In medicine, the meaning of a positive test depends on three numbers, not one:

| Quantity | Here | Source |
| --- | --- | --- |
| **Sensitivity**, P(VERIFIED \| real feature) | 14 of 16 synthetic units VERIFIED with an explanation that names the rule. 15 of 16 VERIFIED. | `injection-recovery.md` (#3565) |
| **False-positive rate (FPR)**, P(VERIFIED \| no learned feature) | 2 of 20 units of a random-init GPT-2 VERIFIED | `untrained-null.md` (#3202) |
| **Prevalence**, the share of units with a real feature | not measured | — |

By Bayes' rule, PPV = sens · prev / (sens · prev + FPR · (1 − prev)).

## Method

- **A curve over the prevalence.** The prevalence is not known, so the PPV is given at prevalences from 0.01 to 0.9.
- **The prevalence that each observed rate implies.** A VERIFIED rate *v* is sens · prev + FPR · (1 − prev). So prev = (*v* − FPR) / (sens − FPR), clipped to [0, 1]. A rate below the FPR implies a prevalence of 0, and then the PPV is 0. Three observed rates are used:
  - **Random draws, all:** 250 VERIFIED of the 1,645 explore draws in the draw ledger (15.2%). A draw that the scan stopped, or that has no record, counts as not VERIFIED.
  - **Random draws, finished:** 250 of the 1,095 explore draws with a record (22.8%).
  - **The untrained null's trained arm:** 9 of 20 GPT-2 units (45%). It ran with the same pipeline, model and date as the FPR's arm.
- **Two forms of the sensitivity.** *match* counts a unit only when it was VERIFIED and the blind judge rated its explanation *match* (14/16). This form answers the question, which is about the claimed feature. *verified* counts every VERIFIED unit (15/16). The two forms differ by less than 0.02 in every PPV below. So the tables show *match* only, and the JSON has both.
- **Two forms of the FPR.** The FPR was measured under protocol 0.8. Protocol 0.9 (#3525) added probe length to the confound baseline, because of the two random-init units that verified. The stored rows don't keep their probes, so they can't be rescored under 0.9 here.
  - **protocol 0.8:** 2/20, as measured.
  - **bound:** 0/20, the case where 0.9's length baseline fails both units. This is not an FPR of 0: its posterior mean is about 2.4%.
- **Intervals.** The sensitivity and the FPR are drawn 100,000 times from their Jeffreys posteriors, Beta(k + ½, n − k + ½), with seed 3580. Each cell gives the median and the 2.5th and 97.5th percentiles of the PPV over the draws. The observed rates have thousands of draws or are fixed inputs, so their own uncertainty is left out.

## Result

### The PPV over the prevalence

| Prevalence | PPV, FPR 2/20 (protocol 0.8) | PPV, FPR bound 0/20 |
| --- | --- | --- |
| 0.01 | 0.07 (0.03–0.29) | 0.43 (0.07–1.00) |
| 0.02 | 0.14 (0.06–0.45) | 0.61 (0.13–1.00) |
| 0.05 | 0.29 (0.13–0.68) | 0.80 (0.27–1.00) |
| 0.1 | 0.47 (0.25–0.82) | 0.89 (0.44–1.00) |
| 0.15 | 0.58 (0.34–0.88) | 0.93 (0.56–1.00) |
| 0.2 | 0.67 (0.42–0.91) | 0.95 (0.64–1.00) |
| 0.3 | 0.77 (0.56–0.95) | 0.97 (0.75–1.00) |
| 0.5 | 0.89 (0.75–0.98) | 0.99 (0.88–1.00) |
| 0.7 | 0.95 (0.87–0.99) | 0.99 (0.94–1.00) |
| 0.9 | 0.99 (0.96–1.00) | 1.00 (0.98–1.00) |

Sensitivity *match* (14/16). Median, with the 95% interval.

### The implied prevalence and the PPV at it

| Observed rate | FPR | Implied prevalence | PPV | Draws with prevalence 0 |
| --- | --- | --- | --- | --- |
| Random draws, all (15.2%) | 2/20 | 0.06 (0–0.16) | 0.34 (0–0.88) | 27% |
| Random draws, all (15.2%) | bound | 0.16 (0.05–0.22) | 0.94 (0.26–1.00) | 1% |
| Random draws, finished (22.8%) | 2/20 | 0.16 (0–0.27) | 0.61 (0–0.93) | 8% |
| Random draws, finished (22.8%) | bound | 0.25 (0.15–0.33) | 0.96 (0.56–1.00) | 0.1% |
| Trained arm (45%) | 2/20 | 0.45 (0.28–0.63) | 0.87 (0.56–0.98) | 0.04% |
| Trained arm (45%) | bound | 0.51 (0.43–0.67) | 0.99 (0.86–1.00) | 0% |

Sensitivity *match*. Median, with the 95% interval.

- **At the registry's own rate, the PPV is not known.** For random draws, the 95% intervals run from 0 to about 0.9. With an FPR of 2/20, a VERIFIED random draw has the claimed feature with probability about 0.34 to 0.61, by the median. With the bound, it is about 0.95.
- **The FPR causes most of the uncertainty, not the sensitivity.** The two FPR forms move the median PPV at the random-draw rates from 0.34 to 0.94. The two sensitivity forms move it by less than 0.01. The registry's VERIFIED rate is only a little above the FPR of 10%. So a small change in the FPR changes the implied prevalence by a large fraction. 20 units can't measure an FPR near 5% precisely enough.
- **The trained arm's rate is far above the FPR.** At 45%, the PPV is at least 0.56 with either FPR. That arm drew GPT-2 units uniformly by layer, ran in one study, and is 20 units. The registry's draws use several models and protocols. Its VERIFIED rate is lower, and is the one that matters for the registry.

### The pre-registered prediction

- **P1 holds.** It predicted that, with FPR ≈ 0.10 and sensitivity ≤ 0.8, the PPV is below 0.7 for each prevalence below 0.2. At sensitivity 0.8, FPR 0.10 and prevalence 0.2, the PPV is 0.16 / 0.24 = 0.67. The PPV rises with the prevalence, so it is lower at each prevalence below 0.2. This follows from Bayes' rule alone. The measured sensitivity, 0.875, is above P1's 0.8, but it gives a median PPV of 0.67 at 0.2 too (first table).
- **P2 is not tested here.** It is about latent class analysis (section 2 of the issue), which needs several tests on the same units. See *What is left*.

## Limits

- **The FPR is not the FPR of a trained neuron with no feature.** The untrained null measures how often the pipeline verifies a unit of a network that learned nothing. A trained neuron with no explainable feature can be harder or easier to verify by mistake. Its activations are larger and more structured, for example. Latent class analysis (#9057) can estimate the FPR without that assumption.
- **The two inputs used different decision rules.** The sensitivity used today's rule, and the FPR used protocol 0.8. The bound shows how much this can matter.
- **The sensitivity is for easy units.** The synthetic units separate their active and inactive tokens better than trained neurons do (`injection-recovery.md`, *Limits*). A lower sensitivity at real strengths lowers the PPV a little, and raises the implied prevalence (#9046).
- **The observed rates mix models and protocols.** The ledger's explore draws cover every configured model, and every protocol since the ledger started. The PPV can differ by model.
- **Small counts, one model, one seed.** The FPR and the sensitivity come from 20 and 16 units, on GPT-2 small only.

## What is left

- **A new FPR under today's protocol, on a second model** (#3794). The result above shows that this number has the most effect on the PPV.
- **Latent class analysis** (section 2 of #3580, now #9057): estimate each test's sensitivity and specificity with no gold standard. It needs several tests on the same units (#3569, #3567, #3578, #3574).
- **Spectrum bias** (section 3 of #3580): #3565 reported the sensitivity by kind, noise and sparsity. Difficult units at real strengths continue in #9045 and #9046.
- **The PPV on the site,** next to the verified rate (#9058).

## Reproduce

```bash
uv run python scripts/verified_ppv.py > docs/analyses/verified-ppv.json
```

The script reads `injection-recovery.json`, `untrained-null.json` and the draw ledger in `wiki/ledger/`. The ledger grows, so a rerun on a later registry gives different observed rates.
