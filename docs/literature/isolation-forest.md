# Isolation Forest

**Citation.** Fei Tony Liu and Kai Ming Ting (Monash University), and Zhi-Hua Zhou (Nanjing University). "Isolation Forest". In *2008 Eighth IEEE International Conference on Data Mining* (ICDM), pp. 413–422. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17). We read the authors' PDF from Zhou's publication page ([icdm08b.pdf](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)). The paper names no code release and no funding.

**Status.** Used. Analysis 3 of `papers/what-predicts-verification/` (#3536, PR #8361) scores each pole with YDF's isolation forest, as a label-free anomaly score.

**Read.** The PDF, on 2026-12-02. We extracted its text with `pdftotext`. We read the abstract, the introduction and the conclusion in the paper's own words. We also read Section 2, which defines isolation trees, path length and the anomaly score, and Section 4's parameters and defaults. We also read Table 3's numbers. We read the experiments' setup and results (Section 5) in part, and we did not see the figures.

## Summary

**Claim.** Anomalies are "few and different", so random partitions isolate them sooner than normal points. An ensemble of random trees can therefore find anomalies by their short paths, without a profile of normal data or any distance measure. The method runs in linear time with little memory.

**Method.**

- **An isolation tree.** Pick an attribute at random and a split value at random between its minimum and maximum. Recurse until a point is alone, all points are equal, or a height limit is reached.
- **Path length.** $h(x)$ is the number of edges from the root to the node where $x$ ends.
- **The anomaly score.** With $c(n) = 2H(n-1) - 2(n-1)/n$, the average path of an unsuccessful search in a binary search tree, the score is
  $$
  s(x, n) = 2^{-E(h(x)) / c(n)}.
  $$
  A score close to 1 means "definitely" an anomaly. A score much below 0.5 means a normal point. Scores all near 0.5 mean that the sample has no distinct anomaly.
- **Sub-sampling.** Each tree is built on a random sub-sample of $\psi$ points, with a height limit of $\lceil \log_2 \psi \rceil$. Small sub-samples help: they reduce *swamping* (normal points taken for anomalies) and *masking* (clusters of anomalies hiding each other). The defaults are $\psi = 256$ and $t = 100$ trees.
- **Experiments.** Twelve benchmark data sets of 351 to 567,497 points, from Ionosphere to Http. The baselines are ORCA (a distance method), LOF (a density method) and Random Forests, scored by AUC and run time.

**Findings, as the source reports them.**

| Finding | Setting |
| --- | --- |
| A normal point needs twelve random partitions to be isolated, and an anomaly four | One Gaussian sample of 135 points (Figure 1) |
| Path lengths "usually converge well before t = 100" | The default ensemble size |
| AUC 1.00 against ORCA's 0.36 on Http, 0.97 against 0.33 on Mulcross, and 0.88 against 0.83 on ForestCover | Table 3, large data sets |
| AUC 0.67 against ORCA's 0.71 on Pima, and 0.85 against 0.92 on Ionosphere | Table 3, small data sets |
| On Mulcross, a sub-sample of 128 raises the AUC from 0.67 to 0.91 | The swamping and masking example |
| "iForest performs significantly better than … ORCA, LOF and RF in terms of AUC and execution time, especially in large data sets" | The conclusion |

## Where the claims go beyond the evidence

**"Significantly better" has no test.** Table 3 gives one AUC per method and data set, with no intervals or significance test. On two of the small data sets, ORCA's AUC is higher.

**Numeric attributes only.** A split is a random value between an attribute's minimum and maximum. The paper doesn't treat categorical attributes or missing values.

**Anomaly means "few and different".** The method finds points that random axis-parallel splits isolate early. Points that are rare in a mix of attributes, but within each attribute's range, need not be isolated early. The paper's setting is labelled anomaly benchmarks, where that assumption holds.

## Use in this repo

**#8361's description holds.** Analysis 3 says that the isolation forest's anomaly score "is higher for a pole that few random splits are needed to isolate". That is the paper's Section 2: a short expected path gives a score near 1, and a long one a score near 0.

**The repo's use is far from the paper's setting.** #8361 scores about 3,000 poles, with no labelled anomalies, on features that include the model as a category and many missing values. YDF handles both, but the paper doesn't. So the paper supports the score's meaning, not its accuracy on these data. #8361 reports the score's relation to a pass (AUC 0.466) and to the kinds, rather than claiming that it finds anomalies.

**Sub-sampling.** The paper's defaults, $\psi = 256$ and 100 trees, are set for large data sets. #8361 uses YDF's own defaults with 300 trees, and this page doesn't check YDF's sub-sample size.

**No follow-up issue.** The method is used as the paper defines it, and #3536's analysis 3 states its own limits.
