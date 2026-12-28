# AlgZoo-432

**Citation.** dei (@parcadei), [AlgZoo-432: Mechanistic Accuracy Estimators & Formal DeepZ Proof](https://github.com/parcadei/deixiv-lab/tree/ff583dff6099742dcffd61ac403755a553df0b9a/benchmarks/algzoo-432), 21 December 2026.
Repository report and code at `ff583df`, no venue given. The [Alignment Research Center](https://github.com/alignment-research-center/alg-zoo) supplies the models.
The report names Lean 4.37.1 for the proof. I found no author affiliation or funding statement in the README.

**Status.** Not applicable. The estimators need a known input distribution. Our reviewers choose prompts to challenge a specific explanation.

**Read.** On 28 December 2026 a web agent retrieved the complete README, code and result files.
I checked the README, prefix construction, hybrid and DeepZ records and Lean proof in the original text. No section came only as a summary.
I could not read the [X post](https://x.com/parcadei/status/2135080266574213611). I did not run the estimators or Lean.

## Summary

**Claim.** A recurrent network must identify the position of the second largest of ten independent standard normal draws.
The author estimates how often it succeeds and compares the error with random sampling at the same cost.

**Method.** The hybrid runs nine steps on fixed inputs and integrates over the last draw exactly for each prefix.
Path A3 groups inputs by sign count and approximates competing output margins from the weights. It runs no input examples.
DeepZ instead bounds the hidden states over regions of input space and splits regions to narrow the accuracy interval.

The reference averages three rotations of a Gauss-Hermite integration rule with six nodes per dimension.
For reference accuracy p and a budget of N forward passes, the sampling baseline has mean squared error p(1 − p)/N.
The author divides each method's mean squared error by the mean baseline error. Ratios below one favour the estimator.

**Findings, as the source reports them.** The first four rows count 5,760 operations per width-16 pass and 1,600 per width-8 pass.

| Models and cost rule | Hybrid ratio | A3 ratio |
| --- | ---: | ---: |
| Six original width-16 networks | 0.289 | 0.670 |
| 50 weight perturbations, seed 2026 | 0.106 | 0.491 |
| 50 blind perturbations, seed 2027 | 0.210 | 0.889 |
| One width-8 network | 0.079 | 2.385 |
| Blind set, skip work on the zero initial state, 5,078 operations | 0.238 | 1.009 |
| Blind set, skip half the ReLU units, 2,624 operations | 0.461 | 1.952 |

DeepZ intervals contain all six original reference values. Their mean width is 0.988 on a scale from zero to one.

## Where the claims go beyond the evidence

**The hybrid uses 720 prefixes.** The README results table says 900. Its scope section says 720.
In `supercharged_estimator.py` the largest value can occupy nine positions and the runner-up can occupy eight others.
Ten points per ordered pair give 9 × 8 × 10 = 720. Exact integration covers only the last draw.

**A3's advantage depends on the cost rule.** The author reports a blind 95% interval of 0.623 to 1.186 under the standard rule.
Even the point estimate crosses one when sampling skips the first multiplication by a zero state.
The author chose refinements on the original six and the 2026 set before the blind test.
Both perturbation sets vary the same example network. A fresh noise seed tests new weights within that family.

**The proof stops at the hidden state.** In `DeepZ.lean`, `deepZ_relu` bounds the error of a linear approximation to a ReLU.
Given valid bounds and a rule that includes each error in the next set, `ten_steps` places the final state in that set.
This theorem does not check the C program or compute the probability that the network picks the runner-up.
The author limits the numerical bounds to real arithmetic and calls the reference an approximation.

## Use in this repo

**The input choice changes the question.** Our [protocol](../PROTOCOL.md) asks for 20 hard negatives and 10 positive holdouts.
A reviewer can target one rival explanation with several similar prompts. We count clusters so that repeats have less influence.
A Gaussian integral gives no weight for each rival reading or prompt cluster.

**Keep the verdict separate from a proof.** VERIFIED records how an explanation fares on those probes and the other protocol checks.
Even an exact bound on the network's task accuracy would leave open which neuron detects the proposed feature. The review suggests no change to the gates.
