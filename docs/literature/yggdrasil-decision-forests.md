# Yggdrasil Decision Forests: A Fast and Extensible Decision Forests Library

**Citation.** Mathieu Guillame-Bert, Sebastian Bruch, Richard Stotz and Jan Pfeifer. The HTML gives Google (Switzerland) for the first, third and fourth authors, and Pinecone (United States) for Bruch. "Yggdrasil Decision Forests: A Fast and Extensible Decision Forests Library". arXiv 2212.02934v2, 31 May 2023 (v1, 6 December 2022). [Paper](https://arxiv.org/abs/2212.02934). Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '23), [doi:10.1145/3580305.3599933](https://doi.org/10.1145/3580305.3599933). CC BY 4.0. The library is open source, and the paper describes its version 0.2.5.

**Status.** Used. `papers/what-predicts-verification/` (#3536) trains its random forests with YDF's Python package, through `scripts/verify_forest.py` with `uv run --with ydf==0.17.0`. The package stays out of the project's dependencies.

**Read.** The abstract page and the v2 HTML, on 2026-11-30. A model read the text and reported it to us, with short quotes. All of it came back as the paper's own text, appendices and tables included. Numbers that the HTML renders twice, such as "1010" for 10, are read as the single number. We did not see the figures.

## Summary

**Claim.** YDF is a library for training, serving and interpreting decision forests, built on four design principles. On 70 tabular classification datasets it is as accurate as the leading libraries, and its tuned models rank first on average.

**Method.**

- **The library.** In the abstract's words, "a library for the training, serving and interpretation of decision forest models". It is written in C++. Its interfaces are Python (as TensorFlow Decision Forests), the command line, JavaScript, Go and Google Sheets. Its learners include CART, random forests and gradient boosted trees.
- **Design principles.** Section 2 names four: "Simplicity of use", "Safety of use", "Modularity and high level abstraction", and "Integration with other ML libraries".
- **Determinism.** Section 3.11 says that "the YDF training logic is deterministic: The same Learner on the same dataset always returns the same Model". The exception is a change to the pseudo-random number generator. Default hyper-parameters "cannot change" between versions.
- **The benchmark.** 70 small binary and multi-class classification datasets from OpenML, with 150 to 96,320 examples and 5 to 1,777 features. Each learner ran a 10-fold cross-validation with the same folds.
- **The baselines.** XGBoost 1.5.1, scikit-learn 1.0.2, LightGBM 3.0.0.99, TensorFlow's boosted trees 2.9.1 and a linear classifier.
- **Settings.** Each library ran with its defaults (500 trees for all), and with 300 random tuning trials on each fold. A random forest was tuned on its out-of-bag evaluation. Categorical features were one-hot encoded for scikit-learn, XGBoost and TensorFlow's trees. Training used up to 20 threads.
- **Metrics.** Accuracy, AUC for binary tasks, training time and inference latency, summarised as the mean rank over datasets and as pairwise wins and losses.

**Findings, as the text reports them.**

| Finding | Setting |
| --- | --- |
| Mean rank 4.6 (median 4), the best of 16 settings | YDF tuned for log loss, over 70 datasets |
| Mean rank 5.4 | LightGBM tuned for log loss |
| Mean rank 6.8 | YDF's random forest with its benchmark settings |
| 612 wins and 88 losses | Tuned YDF against tuned XGBoost, pairwise over datasets and folds |
| Accuracy difference about 0.5%, standard deviation 1.9% | Tuned YDF against tuned LightGBM |
| Training 4.41 s, inference 0.326 s | YDF random forest with its defaults, mean over folds and datasets |
| Training 7.01 s, inference 0.250 s | scikit-learn random forest with its defaults |
| 1.066 µs per example | YDF's fastest inference engine, on one CPU, Appendix B.4 |

Section 5.5's text gives the tuned YDF's rank as "11" and the benchmark setting's as "44". Table 4 gives 4.6 and 5.7, so the text's numbers look like rendering faults, and we use the table's.

## Where the claims go beyond the evidence

**No intervals, seeds or tests for the benchmark.** The mean ranks and win counts are single numbers. The paper reports no repeats, seeds or significance tests. The only intervals are bootstrap intervals for one example evaluation, on the Adult dataset.

**Small tabular datasets only.** The 70 datasets have at most 96,320 examples. Whether the ranking holds for larger data, regression or ranking tasks is not tested.

**The untuned baselines' losses have an untested explanation.** The authors attribute the overfitting of untuned scikit-learn and XGBoost to "the relatively small size of the datasets and the one-hot encoding of categorical features". They state this as a belief.

**The authors maintain the library.** The paper compares their own library with others. The protocol is stated, and the folds are the same across learners. But the tuning ranges and the choice of datasets are theirs.

The authors note that "No one learner is always better than another learner", and that approximate splitting can cost model quality.

## Use in this repo

**It is the learner behind one paper.** `papers/what-predicts-verification/` uses YDF's random forest, with 300 trees, seed 0 and its other defaults, to predict which attempts on neuron poles pass the review. The paper cites this work for the library and its random forest learner, and nothing else.

**The importances we report are not in this paper.** Our paper reports YDF's out-of-bag importances: the fall in AUC when one feature is shuffled. This paper names variable importance only in general, and shows only structural importances (`NUM_AS_ROOT`, `NUM_NODES`). The coverage review of #3536 found the gap, and our paper now states the importance as the package's output, with no citation.

**Determinism held for training, not for the importances.** The paper says that training is deterministic. Our analysis fits that: two runs gave the same out-of-fold scores. But the out-of-bag importances differed between runs on several threads, so `scripts/verify_forest.py` trains on one thread. The paper's determinism claim covers the model, not the importance's shuffles.

**The dependency stays in a script.** #3536 asked to keep `ydf` out of the package. The script pins `ydf==0.17.0` with `uv run --with`, so the project's lock file doesn't carry it. The library's promise that default hyper-parameters don't change between versions supports that pin. Our defaults are the version's.

**No follow-up issue.** The paper bears on no protocol or code beyond the one analysis.
