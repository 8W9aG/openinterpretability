# Encoded but Not Stated: How Language Models Read Tables

**Citation.** Faraaz Akhtar, Rocio Mexia Diaz, Alex Venetidis, Cameron Crawford, Ifigeneia Kalampouka, Alistair Brownlee and Kyriakos Eleftheriou.
[Encoded but Not Stated: How Language Models Read Tables](https://doi.org/10.21203/rs.3.rs-12164914/v1).
Research Square posted version 1 on 24 December 2026. The manuscript gives 18 December. Preprint, no venue given.
All authors work for Terra Enabling Developers (Terra API), which supplies the wearable data infrastructure. They report no funding.
Claude Opus 5.5 wrote comparison functions in a separate experiment.
The authors offer code, synthetic tasks and aggregate statistics on request. The wearable records remain private.
[UCI](https://archive.ics.uci.edu/) hosts the Beijing air quality and electricity data.

**Status.** Not applicable. The method needs an answer score and a probe for each question. Our neuron audits test which inputs activate a unit.

**Read.** On 28 December 2026 a web agent retrieved the Research Square page and the full PDF.
We had the original text of all sections, tables, captions, declarations and references. No section came only as a summary.
I checked the tables and methods without extracting values from plots or running the code.

## Summary

**Claim.** A linear probe can tell whether the latest value exceeds a reference more reliably than the model answers the question.
The authors use the probe score to change the answer without supplying the test label.

**Method.** The authors draw 15-night tables from 1.32 million nights across 6,263 people.
They compare the difference between Yes and No logits with a logistic probe on the last token's residual stream.
They fit separate probes for each question polarity. Five folds separate participants. Three inner folds select the layer and penalty.
Swapping the last night with an earlier night tests whether the probe needs the target row.

The probe score gives the sign and size of the edit after centring and scaling on training examples.
The steepest edit follows the answer gradient for that prompt after weighting it by the training covariance.
The authors measure length relative to variation within classes. They give three random directions the same length for each item in that metric.
They tune strength on one fifth of participants and score the rest. AUROC measures how often a positive example outranks a negative one.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Table 6, Qwen3-4B, cardiovascular questions, 462 test participants | Answer AUROC 0.706, probe 0.950. The steepest edit gained 0.241 (95% interval 0.208 to 0.275) and beat the best random edit by 0.228. |
| Same probe score, three directions | The probe direction closed 51% of the gap, the difference of class means 97% and the steepest direction 99%. |
| Nine models, cardiovascular and sleep questions, 18 comparisons | The steepest edit closed 92% to 102% of the gap. Its lead over the best random edit ranged from 0.028 to 0.292 AUROC. |
| Labelled events in two models | The edit closed 89% to 102% of the gap. |
| Table 8, Qwen3-4B, 4,378 event prompts, same steering method | The reader that used training labels gained 0.109 AUROC against 0.032 for the best of three random readers. |
| Blend of answer and probe scores, both methods tuned on test participants in 30 comparisons | No edit beat the blend by more than 0.001 AUROC. |
| Same 30 comparisons, tuning on separate development participants | The blend matched or beat every edit. The steepest edit trailed by 0.000 to 0.019 AUROC. |

## Where the claims go beyond the evidence

**The interval covers the gain.** Table 6 uses 1,000 bootstrap samples of participants. The interval compares the edit with the original answer.
It does not give the uncertainty in the lead over the best of three random draws.

**The model need not compute the comparison.** As the authors acknowledge, the probe could combine two quantities that the model stores separately.
The gradient targets the answer directly. The blend achieves much the same ranking without changing an activation.
Neither result shows that the model normally uses that comparison.

## Use in this repo

**Test transfer first.** Step 4 of `sparse-probing-search` keeps candidates whose AUROC stays within about 0.05 on a second source.
That check tests what a reader can recover. It says nothing about which direction can change an answer.

**Separate the direction from the reading.** The five neutral prompts in `neuron-steering-tests` show baseline, ablation and clamps at 1, 2 and 4 times the maximum activation.
Those samples show what the model writes. They supply no unrelated edit of equal size.
For a comparison claim, hold the prompt, layer, token and probe score fixed and vary the direction as in Table 6.
Table 8 varies the reader but does not fix the size of each edit.
To test that distinction, keep the answer direction and absolute size fixed and scramble the signs across items.
This second check asks whether each prompt needs its own reading. A constant push can shift the mean without improving rank.
Check unrelated answers on the same tables for side effects. Table 6 alone cannot establish that specificity.
These checks concern a claim about answer control. They do not change the verdict on an activation explanation.
