# Conformal prediction for time-series forecasting: a large-scale empirical study

**Citation.** Valery Manokhin (Independent Researcher), Bek-Myrza Nurmatov (Leuphana University Lüneburg), Prajwal Sreenivas and Lichen Liang (Independent Researcher). "Conformal Prediction for Time-Series Forecasting: A Large-Scale Empirical Study". Version v1, 1 December 2026. Preprint, no venue given. The PDF's first page says "Draft". [Zenodo record](https://doi.org/10.5281/zenodo.24715782), CC BY 4.0. The paper has no code or data link. Its "Data and code availability" section says the methods "are being ported to pyconformal" (`valeman.github.io/pyconformal`). It states no funding.

**Mismatch.** The Zenodo record lists three creators: "Lichen, Liang", "Bek-Myrza, Nurmatov" and "Prajwal, Sreenivas". It omits Manokhin. The PDF lists four authors, with Manokhin first. The author contributions say that Manokhin "initiated the project, conceived its ideas and designed the methodology". They say the other three "ran experiments and validated the implementations". This page takes the authors from the PDF. The same first author wrote four things. They are the Conformal Seasonal Pools method that ranks first and the pyconformal library. They also include the *Awesome Conformal Prediction* list that supplied the candidate methods, and the two books that supply the metric catalogue.

**Status.** Planned. It bears on the conformal line paper (`papers/conformal-line/`), through #6551 and #6552. It has no code in the repo yet.

**Read.** On 2026-12-03, a model (Claude) read the full text of the PDF. A `web-fetch` subagent fetched the file but could not decode it. The model extracted the text with `pdftotext` from the saved copy. It read the abstract, sections 1 to 8, the author contributions and the first part of Appendix A. It did not read Appendices B and C. They hold the comparison of each port and the list of software faults. It did not read the references beyond the ones cited here, or the figures as images. Tables 6 and 7 were read as extracted text. Numbers on this page come from that text.

## Summary

**Claim.** Many conformal methods for time series that appeared since 2021 do not beat plain split conformal prediction. Nearly all of them cover less than they promise. How a benchmark scores failed forecasts can reorder the ranking. A method with no trained model, Conformal Seasonal Pools (CSP), ranks first.

**Method.**

- **Methods.** 33 published methods in 58 configurations, plus 8 non-conformal baselines: 66 configurations.
- **Data.** 50,143 series from 158 public datasets (176 units) from eleven sources. Frequencies run from four seconds to one year. The paper excludes synthetic data.
- **Protocol.** One step ahead from a rolling origin. The last tenth of each series is the test span, at least one horizon and at most twenty. Methods update their state in batches of ten test points. Methods that wrap a point forecaster share one: a ridge regression on lagged values. The paper reports eleven central interval levels, from 98% down to 10%.
- **Metric.** The weighted interval score (WIS) of each method, divided by the WIS of split conformal prediction on the same forecasts, series and steps. This is the relative conformal WIS (rcWIS). It is clipped to [0.01, 100] per unit and combined by geometric mean within four groups of sources, then across groups. The paper's *PFVA* is 1 − rcWIS.
- **Failures.** A missing, infinite or inverted forecast, a refused series or a declined level is scored as a failure. The unit then takes the clipped ratio of 100. The paper does not drop it.
- **Statistics.** 95% percentile intervals from a stratified bootstrap over units (1,000 resamples). The paper states that these are "marginal 95% intervals, one per method, with no adjustment for multiple comparisons". It also reports Holm-adjusted sign tests.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| rcWIS interval below 1 (better than split) | 18 configurations |
| rcWIS interval contains 1 | 8 configurations |
| rcWIS interval above 1 (worse) | 39 configurations |
| Lower rcWIS than split, ignoring intervals | 21 of the 65 other configurations / 44 have a higher one |
| Best methods | CSP_auto_acf 0.757 (interval 0.695–0.821), CSP_auto 0.760, AgACI_EnbPI 0.793, RCI 0.796, EnbPI_Ridge 0.804 |
| Coverage at the 90% level | 65 of 66 configurations below 0.90 / median 0.84, interquartile range 0.80–0.87 / SplitConformal 0.835 |
| Coverage on 105 units with median training length of 1,000 or more | SplitConformal 0.877 / CSP_auto_acf 0.895 / AgACI_EnbPI 0.896 / MultiQT_scaled 0.909 |
| Failures | 24 of 66 configurations fail, refuse or issue infinite intervals on some series / 42 are clean |
| Ranking with failures dropped, not scored | WH_ACP from 64th to 1st / ACI_EnbPI_unclipped from 63rd to 2nd / DtACI_unclipped from 60th to 3rd / Spearman with the headline ranking 0.43 |
| Clipped against unclipped adaptive methods | DtACI 8th, unclipped 60th / BCACI_clip 7th, BCACI 61st / ACI_EnbPI 6th, unclipped 63rd |
| Four implementations of split conformal on the same residuals | rcWIS 1.000 (the authors', interpolated quantile) / 2.463 (exact rank rule, and Nixtla's) / 5.768 (conformalForecast) |
| Same conformal layer, two forecasters | EnbPI 0.804 on ridge, 1.117 on random forest / SPCI 1.185 and 1.629 |
| WeightedConformal and NexCP | 0.974 and 0.970, ahead of SplitConformal by 2.6% and 3.0% |
| Intervals not nested | Eleven methods break nesting on 91–99% of rows. 24 of 66 are nested on every row. Spearman of non-nested share with rcWIS is 0.02 |
| Robustness | Dropping one source group keeps the first two places. Weights by number of series give Spearman 0.756. First place stays CSP_auto_acf in every variant except dropping failures |

The abstract's counts add to 65, not 66. The 66th configuration is split conformal, the reference.

**Where it says the work is limited.** The authors state these limits. It is one step ahead only. It has one point forecaster, a ridge on lags. Methods update in batches of ten, not at every step. Test spans are short, often one or two batches on short series. It uses the authors' own settings, with no tuning. Some methods were written from the paper, because no code exists.

## Where the claims go beyond the evidence

- **The first author's work leads the table.** The top two places go to variants of CSP, a method of the first author. The same author wrote the metric catalogue, the library that will host the methods, and the list that chose them. The paper does not run CSP's own settings against a tuned rival. The authors do report that first place holds in every aggregation variant of Table 8 except dropping failures.
- **"Draft" and no code.** The PDF is marked "Draft". The paper links no code or data, so the 66 runs cannot be repeated yet. It says the ports are "being ported". This page did not read Appendix B, which compares each port with its source.
- **One step, batches of ten, one forecaster.** The paper's own limits section says the batches might hurt the online controllers, and says it did not measure that. Many of the guarantees it tests are long-run ones, over many steps, and its test spans are short.
- **The strict failure rule is a choice.** One non-finite series gives a unit the ratio of 100. The paper shows that a softer rule moves Nixtla_Split from 48th to 24th. It states this as a choice and gives the alternatives.
- **No correction for 66 comparisons.** The "18, 8 and 39" counts come from separate marginal intervals. The paper itself says they "describe the field and are not 18 separate significant findings".
- **Coverage depends on series length.** The paper says "Short histories explain much of this". The under-coverage finding then holds for the short series that dominate its collections, and less for long ones.

## Use in this repo

- **The conformal line paper chose the right default, and the study explains the shortfall.** `papers/conformal-line/` uses split conformal prediction, and finds a 26.2% quiet-fire rate against a 5% bound in Qwen2.5-1.5B on the reviewer's test prompts. The study's findings that split conformal is hard to beat, and that stated coverage fails off the calibration data, agree with that. But the cause differs. The study's shortfall comes from short histories and from time series. The paper's comes from test prompts written to break an explanation, which are not drawn from the corpus. So the study does not predict the paper's numbers. It neither supports nor weakens the choice of split conformal prediction.
- **No method in the study handles that shift.** Its online controllers, such as AgACI_EnbPI, RCI and ACI, gain 15–20% in rcWIS by watching each outcome after a forecast. A verdict has no feedback. A pole's hard negatives arrive once, and nobody reveals whether the line was right. WeightedConformal, which the paper takes from Tibshirani et al. (2019) on covariate shift, gains 2.6%. The study runs it with decaying weights in time, not with a density ratio between corpus and probe text. A weighted line would need the ratio between corpus windows and the reviewer's probes. That is a question for #6551 and #6552, not a result of this study. A comment on #6551 records this.
- **Dropping unmeasured probes: no sign that it flatters a verdict, but the repo does not report how often it happens.** The study's third finding is that averaging over answered cases only ranks the least usable methods first. The repo's rule is different in kind. A probe is unmeasured because of its length and the unit's first-token floor (`docs/PROTOCOL.md`, first-token floor), not because of what the model did. So the dropped probes are not the ones that would have failed. The same filter, `r.measured`, also appears in `openinterpretability/benchmarks/benchmark.py` (`probe_labels`) and `openinterpretability/builder/registry/significance.py`. The study's lesson that carries over is its reporting standard: give the count of refused and missing cells next to every average. The wiki shows each unmeasured probe as "—", but I found no place that states the share of probes left out. The follow-up issue below asks for that count.
- **`best()` in `openinterpretability/core/records/explanation_records.py` skips records with no prompt coverage.** The study warns about ranking only the cases that answered. Here an explanation with no measured coverage drops out of the choice of "best" and is not counted as a failure. This is a smaller case of the same choice. It would matter if many records lack coverage. The follow-up issue covers it.
- **Evaluation design.** The study fixes one protocol and one base model. It divides each score by a simple reference on the same units, as `docs/literature/evaluating-neuron-explanations.md` asks of explanation metrics. Its finding that the implementation can change a score by a factor of two or more fits #7066, where pipeline choices dominate autointerpretability scores. Its reporting list asks for a baseline, both tail-miss rates, the counts of failures, averages over all cells and the version of the implementation. Much of that matches what the repo already stores for a review. The repo has no baseline "floor" for a verdict. That is the same gap as in #6551.
- **Papadopoulos et al. (2002), the origin of split conformal prediction.** The conformal line paper cites Angelopoulos and Bates (2021) for the method. It does not cite the 2002 paper. A literature issue records this (see below).
- **Nothing here changes the decision rule.** No question for the maintainer.
