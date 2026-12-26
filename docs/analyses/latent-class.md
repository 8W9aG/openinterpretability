# Latent class analysis of the verdict: sensitivity and specificity with no gold standard

Run on 2026-12-26 for issue #9057, with `scripts/latent_class.py`. The numbers are in `latent-class.json`. Reported, not gated. The script runs no model. It reads [`joint-test-table.jsonl`](joint-test-table.md) (#15706).

The question: when no unit has a known label, how well does the probe verdict tell units with the claimed feature from units without it? [`verified-ppv.md`](verified-ppv.md) (#3580) takes the false-positive rate from the untrained null (2 of 20 random-init units VERIFIED). That assumes that a random-init unit stands for a trained unit with no feature. Prediction P2 of #3580 says that latent class analysis gives the probe a lower specificity than 1 − that rate. The reason: the null has units that are easy to reject.

## Method

- **Model.** Latent class analysis (Hui and Walter, 1980, *Biometrics* 36(1)). Each unit is in one of two hidden classes: it has the feature, or it has not. A test's sensitivity and specificity are the same in every population. The prevalence differs by population. Given the class, the tests are independent, except for the tests that a spec joins into one group. A joined group has free dependence inside a class.
- **Populations.** Four: trained early (78 units), trained late (82), untrained early (18) and untrained late (22). That gives 60 degrees of freedom for 11–14 parameters.
- **Tests.** Each test is a yes or no at a threshold that was fixed in the script before any fit:

  | Test | Positive when | Units positive of 200 |
  | --- | --- | ---: |
  | `probe` | the stored verdict is VERIFIED | 70 |
  | `simulation` | window AUROC of the simulator ≥ 0.6 | 64 |
  | `steering` | lift of the clamped concept rate over the matched control ≥ 0.1 | 24 |
  | `transfer` | detection balanced accuracy on the closest sister pole ≥ 0.6 | 59 |
  | `own_embedding` | embedding AUROC on held-out windows ≥ 0.6 | 57 |
  | `transfer_embedding` | the same on the sister pole ≥ 0.6 | 56 |

- **Dependence.** Simulation, steering and transfer use one judge model, and simulation and transfer share probes. Four specs show how much that matters:
  1. `independent`: probe, simulation, steering, transfer.
  2. `shared judge joined`: simulation and transfer as one group.
  3. `judge-free leaning`: probe, steering, and the two embedding tests (no LLM judge) as one group.
  4. `probe, steering, own embedding`: three tests.
- **Fit and intervals.** EM from 20 random starts. Class 1 is the class with the larger probe-positive rate. The 95% intervals are percentiles of 500 bootstrap fits that resample the units inside each population.
- **The judge consensus (#3574)** is not a test here: it is not stored per unit.

## Result

Specificity of the probe verdict, against the untrained null (1 − 2/20 = 0.90):

| Spec | Probe sensitivity | Probe specificity | 95% interval | Below 0.90 | Interval leaves 0.90 out |
| --- | ---: | ---: | --- | --- | --- |
| independent | 0.54 | **0.73** | 0.65–0.97 | yes | no |
| shared judge joined | 0.56 | **0.73** | 0.66–1.00 | yes | no |
| judge-free leaning | 0.53 | **0.89** | 0.73–1.00 | yes | no |
| probe, steering, own embedding | 0.48 | **0.89** | 0.72–1.00 | yes | no |

All four estimates sit below 0.90, but the 0.90 lies inside every interval. P2 points the right way and is **not supported at 95%**. The size of the gap depends on which tests are in the model. The two specs with the LLM-judged tests give about 0.73. The two with only the judge-free tests and steering give about 0.89, the same as the null. The judge tests share one model. So the lower figure may come from their dependence on each other. It may also be a real weakness of the probe that the judge-free tests cannot see. This analysis cannot decide between them.

For comparison, the untrained arm of the joint table has 5 VERIFIED of 40 units (12.5%). That is a specificity of 0.875 if every untrained unit has no feature.

### Each test, `independent` spec

| Test | Sensitivity (95%) | Specificity (95%) |
| --- | --- | --- |
| probe | 0.54 (0.37–0.77) | 0.73 (0.65–0.97) |
| simulation | 0.72 (0.41–1.00) | 0.84 (0.74–1.00) |
| steering | 0.42 (0.15–0.64) | 1.00 (0.94–1.00) |
| transfer | 0.61 (0.30–1.00) | 0.83 (0.72–0.92) |

The other specs and every interval are in `latent-class.json`. Estimated prevalence of the feature: about 0.35–0.38 in trained units in the independent model, and 0.68–0.88 in the judge-free specs. The untrained populations are pinned at 0 (the lower bound), with upper limits of 0.07–0.47 for the 18- and 22-unit populations.

### Sensitivity to the thresholds

All thresholds moved by −0.05 (steering by −0.025) and by +0.05 (steering by +0.025), with 100 bootstrap fits each (`threshold_sensitivity` in the JSON). The probe's specificity stays below 0.90 in all 8 fits (0.73–0.88 at −0.05, 0.79–0.88 at +0.05). Every interval holds 0.90. The other tests' rates move a lot: the simulation's specificity goes from 0.72 to 0.97 over the range. So the ranking of the tests by quality is not stable.

## Limits

- **Under-identified in practice.** The model fits, but the intervals are wide. A sensitivity interval of 0.30–1.00 for transfer says that the data cannot fix it. With four populations of which two have 18 and 22 units, the untrained prevalences sit at the 0 boundary.
- **Steering has specificity 1.0 and low sensitivity** in every fit. A test that almost never fires on a non-feature gets specificity 1 by construction. This does not say that steering is accurate.
- **Conditional independence is the hard assumption.** Joining the shared-judge pair changed the probe's specificity by 0.01. That is not a proof that no other dependence exists: the probe's own detection test and the simulation draw on the same corpus.
- **The untrained units are only a population with a low prevalence.** The model does not know that they are random-init. Their estimated prevalence is 0 to 0.10, which agrees with that.
- **One model family.** All 200 units are GPT-2 small positive poles (see `joint-test-table.md`).

## Reproduce

```bash
uv run python scripts/latent_class.py --sensitivity > docs/analyses/latent-class.json
```

The run takes about 3.5 minutes on a CPU.
