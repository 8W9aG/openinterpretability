# Unsupervised Learning With Random Forest Predictors

**Citation.** Tao Shi (Ortho-Clinical Diagnostics, a Johnson & Johnson company) and Steve Horvath (Departments of Human Genetics and Biostatistics, University of California, Los Angeles). Shi earned his PhD at the same university. "Unsupervised Learning With Random Forest Predictors". *Journal of Computational and Graphical Statistics* 15(1), pp. 118–138, 2006. Received November 2003, revised April 2005. [doi:10.1198/106186006X94072](https://doi.org/10.1198/106186006X94072). The authors' software is an R tutorial that uses the `randomForest` package. The paper names no other code. Shi was a doctoral trainee funded by NSF DGE 9987641.

**Status.** Used. Analysis 3 of `papers/what-predicts-verification/` (#3536) scores each pole with a forest. The forest learns the real poles against a synthetic copy. The analysis cites this paper for the method. The method holds as the paper defines it. The repo's use differs from the paper's in two details. *Use in this repo* lists them.

**Read.** The maintainer attached the publisher's PDF to #8356 on 2026-12-02, because the publisher's site refused automated reads. We extracted its text with `pdftotext` and read it ourselves, with no subagent. We have the paper's own text for all of its sections and its appendix. We did not see the figures, only their captions, so every number below comes from the text and from Table 1.

## Summary

**Claim.** A random forest that tells observed data from synthetic data gives a dissimilarity between unlabelled observations. The authors say that this dissimilarity handles mixed variable types and resists outliers. A monotonic transformation of the variables leaves it unchanged. It selects variables by how dependent they are on other variables. They find it useful for clusters that a simple threshold rule describes.

**Method.**

- **The forest.** Observed data are class 1. Synthetic data are class 2. A random forest of unpruned trees separates them, with the Gini index as the split rule and a bootstrap sample for each tree.
- **The similarity.** Two observations that land in the same terminal node of a tree add one to their similarity. The sum is symmetrised and divided by the number of trees. The dissimilarity is one minus the similarity, restricted to the observed data.
- **Two ways to make synthetic data.** *Addcl1* samples each variable from its own empirical marginal distribution, so the synthetic columns are independent. *Addcl2* samples each variable uniformly between its observed minimum and maximum.
- **Use.** The dissimilarity goes into partitioning around medoids (PAM) clustering and into multidimensional scaling (MDS). The authors judge a clustering by the adjusted Rand index against known labels.
- **Settings.** They use 2,000 trees in a forest and average the similarities of at least eight forests. They keep the default number of variables tried at each split, the square root of the variable count.

**Findings, as the source reports them.**

| Finding | Setting |
| --- | --- |
| Adjusted Rand index 0.93 with Addcl1 and classical MDS, against 0.19 and 0.21 with Addcl2 | Wine data, 13 variables, three cultivars |
| 0.93 with the forest, 0.37 with PAM on the Euclidean distance, and 0.74 on the standardised Euclidean distance | The same data |
| The Addcl1 dissimilarity has a Spearman correlation of 0.90 with the Euclidean distance on standardised ranks, and Addcl2 has 0.48 | The same data |
| Forest clusters separate survival more than Euclidean clusters: logrank p = 4e-9 against p = 0.019 | 307 cancer patients, eight tumour markers |
| A rule with two markers recovers the forest clusters with 9.4% misclassifications | The same patients |
| Addcl1 finds the "L" of two signal variables, and Addcl2 shows four point clouds that do not match it | ExAddcl1, 120 observations, 18 binary noise variables |
| Only Addcl2 finds a binary variable among 19 uniform variables | ExAddcl2, 100 observations |
| With a binary variable that has a high variance, Addcl2 and the Euclidean distance follow it, and Addcl1 follows the two dependent signal variables | ExRule, 300 observations, 10 variables |
| Adjusted Rand index 0.81 at best with Addcl1 at noise level 0.1, and near 0 at the lowest values of `mtry` | Table 1, ExAddcl1 with noise. `mtry` is the number of variables tried at each split |
| Results hold when the proximities of at least five forests are averaged | Figure 8, with 5,000 trees in all |
| An out-of-bag error rate of 50% can go with a strong cluster signal under Addcl1 | Figure 7, in the text |

## Where the claims go beyond the evidence

**The evidence is one application and six small simulations.** The real data are the wine set and one set of 307 patients. The simulations have 100 to 300 observations. The paper has no run on data with many more variables than observations. It still says that the method "easily deals with a large number of variables".

**"Clinically more meaningful" is indirect.** The survival result compares two clusterings by a logrank test. It doesn't show that the forest's clusters are right. The authors call it "indirect empirical evidence". There are no repeats or intervals on the Rand indices, and Table 1 gives one value for each setting.

**The synthetic data decide the result.** The paper says so itself: the dissimilarity "depends strongly on how the synthetic observations are generated". Example ExNull shows that four clean point clouds appear in uniform data when the synthetic data are chosen in an artificial way. So a pattern in a forest dissimilarity is a pattern relative to a chosen reference distribution. It is not a cluster in the Euclidean sense, and the authors say that.

**Addcl1's reference is independence, and so it can only see dependence.** Where variables are independent but form clusters (ExAddcl2), Addcl1 finds nothing. The authors state this and leave the choice to the user's goal. They give no rule to choose before the analysis, beyond "the user should decide".

**The out-of-bag error is a weak guide.** The text finds that the `mtry` with the smallest error is not the one with the best Rand index. The paper offers no other way to choose `mtry` or the number of trees without labels.

**Monte Carlo variation is large.** The text says the dissimilarity "can vary considerably" with the synthetic draw. It recommends averaging at least five forests. It does not report how large the variation is for one forest.

## Use in this repo

**The method in #3536 matches the paper's Addcl1.** `scripts/verify_anomaly.py` builds the synthetic copy by permuting each column on its own, which keeps every marginal and breaks every dependence. That is Addcl1's product of marginals, as the paper defines it. A forest then separates the real poles from the copy. The distance between two poles is the share of trees in which they land in different leaves. The claim in #3536 that the forest "learns the real poles against a synthetic copy whose columns are permuted apart" holds. One note: the paper samples each column from its marginal, and a permutation draws without replacement from the same values. The two give the same marginals.

**Two details differ from the paper's advice.** The script grows one forest of 300 trees on one synthetic draw in each of five folds. The paper used 2,000 trees and averaged at least eight forests. It finds that results hold "as long as the proximities of at least five forests are averaged". It says that the dissimilarity "can vary considerably" with the synthetic draw. So one forest can add noise to the score. The null result on the pass (AUC 0.503, interval 0.476 to 0.529, in #3536's Table 5) could partly come from that noise. The kind result passed a permutation test, so noise alone is unlikely to explain it. Its Cramér's V of 0.191 could still be weaker than it would be with averaging.

**The held-out score is the repo's own, not the paper's.** The paper clusters the observed data with PAM or MDS and uses no held-out points. #3536 measures a new pole's mean distance to its five nearest training poles, to get an outlyingness. That is a use of the paper's distance, not a method that the paper tests. The paper supports the distance and doesn't support the score's meaning.

**Which variables matter follows the paper's reading.** Under Addcl1, the forest weighs a variable by how dependent it is on the others. So a pole is "unusual" here when it breaks the dependence among its own statistics. One example is a high position fit with a low activation share. Under this reading, the top tenth of poles have an odd combination of statistics, not extreme values. A pole with extreme values that its other statistics predict is not unusual. The README of #3536 calls these poles "unusual". The paper's description is the more exact one.

**The ranks-only property helps here.** The paper says that the forest depends on ranks only, so the scale of a statistic doesn't matter. #3536's features differ in scale across models, so this is a reason to prefer the forest distance to a Euclidean one. We have not tested the Euclidean distance on these poles.

**Follow-up.** Averaging forests was a cheap test of the null on the pass. #8444 ran it: five synthetic draws in each fold, and the same four tests. The AUC is 0.496 (interval 0.469 to 0.523) and Cramér's V is 0.173, so the null and the kind result both hold.
