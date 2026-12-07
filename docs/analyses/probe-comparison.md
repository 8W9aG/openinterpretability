# Verified poles against linear probes for their concept

This analysis starts the *Linear-probe comparison* item of `TODO.md` (*Analyses per experiment*). The question it asks is whether a VERIFIED pole is the model's representation of its concept, or only part of one. A pole can pass every gate, with its hard negatives silent and its holdouts active. It can still be one of many neurons the concept is spread over. The review cannot tell those cases apart. Linear probes can.

The rows are in `probe-comparison.jsonl`, one per record, written by `open-interpretability probe-compare` and gathered by `scripts/probe_comparison.py report`. It is reported, not gated.

## Method

**Labels.** Each concept is a regular expression over characters (`scripts/probe_comparison.py`), so no label depends on the model. A token is positive when its characters overlap a match. Each rule approximates the record's concept, not its whole explanation. Several explanations list secondary triggers (L4/N3208+ also fires on ' museum'), and no rule marks those.

| Concept | Rule | Records |
| --- | --- | --- |
| `thousands` | every character of a numeral with a thousands separator (`12,500`) | Qwen L17/N1420+ |
| `year` | a year 1500–2029 or its decade (`1960s`), not after a currency sign or separator, or an ordinal century | Qwen L4/N3208+, L13/N3326− |
| `feminine` | a feminine-marked word (she, her, women, mother, queen, Mrs, …) | Qwen L6/N4837+ |
| `street` | a capitalised thoroughfare noun after a word (Street, Avenue, Road, …) | GPT-2 L0/N1923+ |

**Sources.** Probes are trained on the registry's scan corpus (`corpus.jsonl`, 500 Pile documents) and tested on 500 FineWeb-Edu documents (`open-interpretability corpus --dataset fineweb-edu --seed 0`). This is the two-source rule of the `sparse-probing-search` skill: a probe that only fits the Pile's quirks fails the test set. Documents are cut into 128-token windows as a scan cuts them, and each window's first token is dropped. Up to 2,000 positive and 8,000 negative tokens are sampled per split (seed 0 for training, 1 for testing).

**Probes.** Each probe reads the layer's MLP hidden activations (signed, every neuron) or the residual stream after the layer's block:

- *logistic*: standardised features, L2 penalty 1e-3, classes weighted equally, fitted with L-BFGS.
- *mass-mean*: the difference of the class means in raw activation space (Marks & Tegmark, 2023).
- *k-sparse*: logistic probes on the k hidden neurons with the largest standardised class-mean difference on the training tokens (Gurnee et al., 2023). The probes use k = 1, 2, 4, …, 256.

The pole alone is scored as a one-feature probe on its strength. Every threshold is fitted on the training tokens, at the best balanced accuracy (BA), and tested on held-out tokens. The pole is also scored at the protocol's line (0.25 × its recorded scale), which fits nothing. *Rank* is the neuron's position among the layer's by class separation on the training tokens. *Neurons needed* is the smallest k within 0.02 BA of the better dense hidden-layer probe.

**Recall at 1% FPR and intervals (#3537).** Each held-out score also has its recall at a 1% false-positive rate, the metric of `docs/literature/activation-probes-few-positives.md`. The cut is set on the held-out negatives, so nothing is fitted. Each score has a 95% percentile bootstrap interval over 1,000 resamples of the held-out documents. The thresholds stay fixed, so an interval covers the test sample only, not the training. A row with fewer than 50 held-out positives is marked *thin*: there, one miss moves recall by 0.02 or more.

## Results

Held-out (FineWeb-Edu) balanced accuracy with its 95% interval, and AUROC in brackets:

| Pole | Test tokens (+/−) | Pole, fitted | Pole, at line | Rank | Hidden, logistic | Hidden, mass-mean | Residual, mass-mean | Neurons needed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | 456 / 8,000 | 0.87 [0.84, 0.90] (0.93) | 0.78 [0.73, 0.82] | 2 | 0.92 [0.89, 0.95] (1.00) | 0.99 [0.98, 0.99] (1.00) | 0.99 [0.98, 1.00] (1.00) | 32 |
| Qwen L13/N3326− (year) | 2,000 / 8,000 | 0.82 [0.81, 0.84] (0.85) | 0.59 [0.58, 0.61] | 3 | 0.98 [0.97, 0.99] (1.00) | 0.97 [0.97, 0.98] (0.99) | 0.97 [0.96, 0.97] (1.00) | 32 |
| Qwen L4/N3208+ (year) | 2,000 / 8,000 | 0.71 [0.68, 0.74] (0.70) | 0.66 [0.64, 0.68] | 725 | 0.99 [0.98, 0.99] (1.00) | 0.98 [0.98, 0.99] (1.00) | 0.98 [0.97, 0.98] (1.00) | 32 |
| Qwen L17/N1420+ (thousands) | 651 / 8,000 | 0.68 [0.67, 0.70] (0.72) | 0.56 [0.54, 0.57] | 152 | 0.89 [0.87, 0.91] (1.00) | 0.97 [0.96, 0.98] (0.99) | 0.97 [0.96, 0.98] (1.00) | 32 |
| GPT-2 L0/N1923+ (street), *thin* | 15 / 8,000 | 0.93 [0.81, 1.00] (1.00) | 1.00 [1.00, 1.00] | 1 | 0.80 [0.63, 0.95] (1.00) | 1.00 [1.00, 1.00] (1.00) | 0.87 [0.71, 1.00] (1.00) | — |

Recall at a 1% false-positive rate, with its 95% interval. The pole's recall and false-positive rate at the protocol's line are also given:

| Pole | Pole | Pole at line: recall | Pole at line: FPR | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ | 0.70 [0.62, 0.77] | 0.56 [0.47, 0.64] | 0.005 | 1.00 [0.99, 1.00] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] |
| Qwen L13/N3326− | 0.51 [0.47, 0.56] | 0.19 [0.17, 0.21] | 0.001 | 0.99 [0.98, 1.00] | 0.85 [0.80, 0.90] | 0.99 [0.98, 1.00] | 0.82 [0.78, 0.86] |
| Qwen L4/N3208+ | 0.37 [0.32, 0.42] | 0.33 [0.28, 0.37] | 0.008 | 1.00 [0.99, 1.00] | 0.97 [0.95, 0.98] | 0.99 [0.99, 1.00] | 0.94 [0.92, 0.96] |
| Qwen L17/N1420+ | 0.33 [0.30, 0.37] | 0.12 [0.09, 0.14] | 0.002 | 0.95 [0.91, 0.97] | 0.89 [0.82, 0.92] | 0.96 [0.92, 0.98] | 0.86 [0.80, 0.90] |
| GPT-2 L0/N1923+, *thin* | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.002 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

**The Qwen gaps are larger than their intervals.** On every Qwen row, the pole's fitted BA interval lies below the interval of the better dense hidden-layer probe. The gap between the two intervals is 0.08 to 0.26. At a 1% false-positive rate the gap is wider: the pole finds 0.33–0.70 of the positives, and the dense logistic probes find 0.95–1.00. So the reading below does not rest on noise in the held-out sample.

**At its line, a Qwen pole is precise but misses most positives.** Its false-positive rate at the line is at most 0.008, but it catches only 0.12–0.56 of the rule's positives. Part of the miss is the rule being broader than the explanation (*Caveats*).

The k-sparse curves (held-out BA). On the Qwen rows each interval is about ±0.01 to ±0.03 wide, and the values are in `probe-comparison.jsonl`:

| Pole | k = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ | 0.79 | 0.93 | 0.95 | 0.95 | 0.97 | 0.98 | 0.98 | 0.98 |
| Qwen L13/N3326− | 0.85 | 0.87 | 0.92 | 0.94 | 0.96 | 0.97 | 0.97 | 0.98 |
| Qwen L4/N3208+ | 0.82 | 0.84 | 0.93 | 0.94 | 0.96 | 0.97 | 0.98 | 0.99 |
| Qwen L17/N1420+ | 0.81 | 0.83 | 0.89 | 0.91 | 0.94 | 0.97 | 0.95 | 0.92 |

**No verified Qwen pole is its layer's whole representation of its concept.** Every concept is linearly decodable from the layer almost perfectly (AUROC ≥ 0.99), and the best single pole falls well short of that. A random feature map can also give a high readout (Kutluozen, Internò and Klindt, `docs/literature/linear-probe-evidence.md`). But the same probes on a random-init copy of each model reach AUROC 0.50–0.87 only (*Random-init floor*, below). So the trained layers' 0.99 comes from training, not from the probes. The k-sparse curves rise smoothly up to about 32 neurons, which is the signature Gurnee et al. (2023) give for a feature spread over many neurons rather than held by one.

**Rank separates a main carrier from a contributor.** L6/N4837+ and L13/N3326− rank 2nd and 3rd of 4,864. Each is one of the few neurons that best separate its concept, and L6/N4837+ with one partner already reaches 0.93. L4/N3208+ and L17/N1420+ rank 725th and 152nd: a probe for the concept would not pick them. Both explanations are narrower than the rule (below), so this is partly a mismatch of label and claim. Still, it means "verified for years" and "the layer's year neuron" are different claims.

**The same concept in two layers.** The `year` labels test two VERIFIED poles. L4/N3208+ peaks on an early digit and also fires on ' museum'. It covers a small part of what layer 4 knows about years (rank 725). L13/N3326− fires on the whole period expression and ranks 3rd at its layer. The later neuron is the better single read-out, though even there 32 neurons do better.

**The probe's direction is not the pole's.** Every cosine between a dense probe's direction and the pole's basis vector is at most 0.19 on Qwen for mass-mean. For the logistic probes it is at most 0.07. On the residual stream the mass-mean direction's cosine with the pole's signed `w_out` is at most 0.36 (L6/N4837+). The pole's write is a small component of the concept's direction there too. The values are in `probe-comparison.jsonl`.

**GPT-2 L0/N1923+ is the one candidate for a dedicated neuron, but the data is too thin.** It ranks 1st. At the protocol's line it alone catches all 15 held-out ' Street'-type tokens and is active on about 16 of the 8,000 negatives (BA 1.00). Its explanation also claims ' Court' and ' field', which the rule leaves unmarked. The k = 1 probe is the best sparse probe. This fits a layer-0 token detector. But FineWeb-Edu gave only 15 positive tokens (the Pile 27), too few to estimate any probe. The dense logistic probe's 0.80 has the interval [0.63, 0.95], and the pole's fitted 0.93 has [0.81, 1.00]: the two overlap. The recall intervals of [1.00, 1.00] do not mean certainty. Each resample keeps every positive above the cut, so a percentile bootstrap cannot show the doubt. With 15 of 15 caught, a one-sided 95% lower bound on recall is about 0.82 (0.05^(1/15)). A larger thoroughfare-name corpus is needed before this row means anything.

## Random-init floor

Any rich feature map gives a good linear readout, a random one included (`docs/literature/linear-probe-evidence.md`). So a dense probe's AUROC of 0.99 shows little until it is read against a floor. `probe-compare --random-init 0` (#3559) runs the same probes on a copy of the model with fresh weights from seed 0 (`from_config`, float32). It uses the same labels, the same token samples and the same pole index. The trained rows are the ones in the tables above. A second run of them on CUDA (an RTX 4070 Ti) changed no value by more than 0.0002.

Held-out (FineWeb-Edu) balanced accuracy, with AUROC in brackets, trained arm → random-init arm:

| Pole | Pole, fitted | Rank | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | 0.87 (0.93) → 0.48 (0.47) | 2 → 4,553 | 0.92 (1.00) → 0.50 (0.51) | 0.99 (1.00) → 0.52 (0.52) | 0.97 (1.00) → 0.55 (0.60) | 0.99 (1.00) → 0.53 (0.56) |
| Qwen L13/N3326− (year) | 0.82 (0.85) → 0.50 (0.51) | 3 → 3,511 | 0.98 (1.00) → 0.53 (0.57) | 0.97 (0.99) → 0.58 (0.61) | 0.98 (1.00) → 0.62 (0.70) | 0.97 (1.00) → 0.63 (0.69) |
| Qwen L4/N3208+ (year) | 0.71 (0.70) → 0.51 (0.51) | 725 → 2,627 | 0.99 (1.00) → 0.56 (0.67) | 0.98 (1.00) → 0.65 (0.72) | 0.99 (1.00) → 0.72 (0.82) | 0.98 (1.00) → 0.70 (0.76) |
| Qwen L17/N1420+ (thousands) | 0.68 (0.72) → 0.50 (0.47) | 152 → 4,141 | 0.89 (1.00) → 0.50 (0.50) | 0.97 (0.99) → 0.51 (0.54) | 0.86 (1.00) → 0.52 (0.60) | 0.97 (0.99) → 0.58 (0.60) |
| GPT-2 L0/N1923+ (street) | 0.93 (1.00) → 0.49 (0.48) | 1 → 2,419 | 0.80 (1.00) → 0.60 (0.86) | 1.00 (1.00) → 0.82 (0.85) | 0.80 (1.00) → 0.67 (0.87) | 0.87 (1.00) → 0.80 (0.85) |

The random arm's k-sparse curves (held-out BA):

| Pole | k = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ | 0.52 | 0.51 | 0.51 | 0.51 | 0.52 | 0.51 | 0.51 | 0.49 |
| Qwen L13/N3326− | 0.51 | 0.52 | 0.53 | 0.53 | 0.53 | 0.53 | 0.53 | 0.55 |
| Qwen L4/N3208+ | 0.53 | 0.53 | 0.53 | 0.55 | 0.57 | 0.58 | 0.59 | 0.59 |
| Qwen L17/N1420+ | 0.51 | 0.52 | 0.51 | 0.52 | 0.52 | 0.54 | 0.53 | 0.51 |
| GPT-2 L0/N1923+ | 0.66 | 0.71 | 0.81 | 0.80 | 0.81 | 0.75 | 0.73 | 0.70 |

**On Qwen, the dense probes' 0.99 is far above the floor.** The fresh copy's dense probes reach AUROC 0.50–0.72 on the hidden layer and 0.56–0.82 on the residual stream. The trained layers reach 0.99–1.00. The highest floor is at the earliest layer, L4, and the floor falls towards chance at L13 and L17. So on these concepts the trained readout is not something that any feature map of this width would give. The claim that each concept is linearly decodable from the trained layer stands.

**The k-sparse curves' rise is learned.** On the trained layers the curves rise from 0.79–0.85 at k = 1 to 0.97–0.98 at k = 32. On the fresh Qwen they start at chance and rise by at most 0.06 (L4, to 0.59 at k = 256). So the trained curves' smooth rise up to about 32 neurons is not what any random basis gives. The reading of a concept spread over many neurons stands.

**No pole is special in the fresh model.** Each pole's own index ranks 2,419th to 4,553rd in the fresh copy, at chance. That is expected: a pole index has no meaning without the trained weights. The row is a check that the arm does not reuse the trained weights.

**GPT-2 L0's floor is higher, and its row is still too thin.** The fresh GPT-2 reaches AUROC 0.85–0.91 for ' Street'-type tokens at layer 0, with k = 4 neurons. At layer 0 the token's own embedding is still a large part of the residual stream. A few token types are easy to pick out from it. The trained probes' 1.00 is above that floor. But with 15 held-out positives, the gap is no surer than the row's other numbers.

**Why the Qwen floor is lower than the literature's.** Wilam (`docs/literature/calibrated-concept-profiles.md`) probes an untrained OpenCoder-1.5B. A linear probe on its MLP hidden units separates 164 Python constructs from the same tokens out of role. Its median accuracy is 0.80. The ViTs of Kutluozen et al. reach R² 0.33–0.66. The fresh Qwen is a weaker feature map. In it, the token's identity is weak from layer 0 on. Take the 10 most common tokens of 60 Pile documents, and standardise the hidden units. The mean cosine between two occurrences of one token is 0.08 at layer 0, and 0.02 at layers 6 and 17. In the trained model it is 0.64, 0.12 and 0.11. The fresh embedding's norm (about 0.6) is small next to the outputs of the fresh blocks (10–50). With random attention, those outputs are averages over the context. So this floor is the floor of Qwen's initialiser at these concepts, not of every random feature map. A copy that keeps the trained embedding and draws only the blocks fresh would be a stronger floor (#9025).

## Steering and projection

Representation Engineering found that the direction with the best correlation changed behaviour least (`docs/literature/representation-engineering.md`, section 5.1). The tables above score directions by correlation only. So `probe-compare --intervene` (#5073) also runs two of that paper's causal tests. The tests act on the residual stream after the pole's layer, along three directions: the mass-mean probe, the logistic probe and the pole's signed `w_out`. Three random unit directions (seeds 0, 1 and 2) are the control (#8687). An effect that a random direction also gives is general damage, not the concept.

**The measure.** The concept's measure is a readout downstream: the mass-mean direction of the last block's output, fitted on the clean Pile tokens. Its clean gap is the positive tokens' mean readout minus the negatives' on the FineWeb-Edu tokens. Each edit acts at every position of the window:

- *Termination*: project the unit direction out. Report the readout's gap that is left, as a share of the clean gap (1: no effect, 0: gap erased), and the readout's AUROC.
- *Manipulation*: add the direction at size *s*. *Raise* is how far the negatives' mean readout moves towards the positives, as a share of the clean gap. Subtract it: *lower* is how far the positives' mean moves towards the negatives. Every direction uses the same *s*: the norm of the clean class-mean difference at the layer. So the directions differ in their direction only, not in their size.
- For each edit, the mean next-token KL from the clean model, in nats, in brackets. A large effect that comes with a large KL can be general damage rather than a change to the concept.
- *Next token*: the behavioural measure. It is the mean change in the log-probability of the text's own next token, in nats, on the positive tokens and on the negatives. On a year, that next token is often the year's next digit. A drop on the positives that is much larger than on the negatives is a change to what the model writes after the concept.

| Pole | Readout AUROC | Direction | cos to mass-mean | Termination: gap left (KL) | AUROC after | Raise (KL) | Lower (KL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | 0.88 | mass-mean | 1.00 | 0.72 (0.022) | 0.81 | 0.69 (0.47) | 0.46 (0.28) |
|  |  | logistic | 0.45 | 0.97 (0.003) | 0.88 | 0.22 (0.22) | 0.11 (0.20) |
|  |  | pole write | 0.36 | 0.99 (0.006) | 0.88 | 0.20 (0.30) | −0.02 (0.23) |
|  |  | random (3 seeds) | −0.04 to −0.00 | 1.00 to 1.02 (0.005–0.043) | 0.88–0.89 | 0.03 to 0.12 (0.20) | −0.03 to 0.04 (0.20–0.26) |
| Qwen L13/N3326− (year) | 0.94 | mass-mean | 1.00 | 0.08 (0.579) | 0.62 | 0.19 (0.52) | 0.93 (0.90) |
|  |  | logistic | 0.26 | 0.98 (0.001) | 0.94 | −0.01 (0.23) | 0.19 (0.24) |
|  |  | pole write | 0.11 | 0.99 (0.008) | 0.94 | −0.11 (0.64) | 0.32 (0.39) |
|  |  | random (3 seeds) | −0.03 to 0.03 | 0.95 to 1.00 (0.004–0.034) | 0.94 | −0.02 to 0.02 (0.23–0.24) | 0.08 to 0.32 (0.23–0.25) |
| Qwen L4/N3208+ (year) | 0.94 | mass-mean | 1.00 | 0.16 (0.809) | 0.71 | 0.29 (1.04) | 0.82 (0.84) |
|  |  | logistic | 0.33 | 0.97 (0.001) | 0.94 | 0.03 (0.21) | 0.18 (0.18) |
|  |  | pole write | 0.04 | 0.99 (0.011) | 0.94 | 0.01 (0.32) | 0.06 (0.52) |
|  |  | random (3 seeds) | −0.01 to 0.04 | 0.94 to 1.01 (0.004–0.043) | 0.94 | −0.00 to 0.02 (0.16–0.18) | 0.02 to 0.04 (0.18–0.19) |
| Qwen L17/N1420+ (thousands) | 0.94 | mass-mean | 1.00 | 0.22 (0.214) | 0.72 | 0.39 (0.72) | 0.97 (0.66) |
|  |  | logistic | 0.34 | 0.88 (0.001) | 0.94 | 0.08 (0.25) | 0.46 (0.22) |
|  |  | pole write | −0.00 | 0.99 (0.007) | 0.94 | 0.02 (0.22) | 0.03 (0.22) |
|  |  | random (3 seeds) | −0.01 to 0.01 | 0.98 (0.004–0.030) | 0.94 | −0.04 to 0.07 (0.23–0.25) | 0.25 to 0.39 (0.23–0.28) |
| GPT-2 L0/N1923+ (street) | 0.77 | mass-mean | 1.00 | 0.19 (0.006) | 0.59 | 2.05 (5.86) | 1.11 (0.58) |
|  |  | logistic | 0.75 | 0.45 (0.001) | 0.68 | 1.47 (3.85) | 0.87 (0.64) |
|  |  | pole write | 0.47 | 0.87 (0.001) | 0.74 | 0.38 (0.69) | 0.48 (0.29) |
|  |  | random (3 seeds) | −0.02 to −0.00 | 0.99 to 1.00 (0.000–0.001) | 0.77 | 0.02 to 0.12 (0.25–0.62) | −0.03 to 0.19 (0.27–0.29) |

**Directions that correlate equally well differ causally.** RepE's result holds on all five rows. On the residual stream the logistic and mass-mean probes both separate the held-out tokens almost perfectly (AUROC about 0.99–1.00 on Qwen). But on every Qwen row, projecting the logistic direction out leaves 0.88–0.98 of the readout's gap. Its KL is at most 0.003. The mass-mean direction is the one that moves the readout. Projecting it out leaves 0.08–0.72 of the gap. Subtracting it moves the positives 0.46–0.97 of the way to the negatives. On GPT-2 the logistic direction is closer to the mass-mean one (cosine 0.75). It moves the readout about two thirds to three quarters as far. On Qwen the steering KLs are of the same order for all three directions (0.18–1.04), and for the random directions (0.16–0.28). So a steering KL of about 0.2 is what any direction of this size costs. The raise and lower shifts compare directions at similar damage to the output.

**The pole's write is almost causally silent at this size.** Projecting the pole's write out leaves 0.87–0.99 of the gap on every row. Steering along it moves the readout by at most 0.48 of the gap. On Qwen it moves it by at most 0.32, and on L4/N3208+ and L17/N1420+ by at most 0.06. That fits the correlational result above: the pole's write is a small component of the concept's direction (cosine to the mass-mean direction −0.00 to 0.47). The verified pole is part of how the layer writes its concept, not the main route.

**On Qwen, the pole's write does no more than a random direction.** The random directions set the floor for each measure. Projected out, they leave 0.94–1.02 of the gap, as the pole's write does (0.99). Steered, they move the readout by up to 0.12 (raise) and 0.39 (lower). On L13/N3326− the pole's lower shift is 0.32, the same as random seed 1. On L17/N1420+ it is 0.03, below all three seeds (0.25–0.39). Only L6/N4837+ raises the readout a little more than random (0.20 against at most 0.12). GPT-2 L0/N1923+ is the exception: its write raises the readout by 0.38 and lowers it by 0.48, against at most 0.12 and 0.19 for random.

The behavioural measure, in nats. Each cell is the change in the log-probability of the text's next token on the positive tokens / on the negatives. For the random directions, each side is the range over the three seeds:

| Pole | Direction | Termination: next token (+ / −) | Lower: next token (+ / −) |
| --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | mass-mean | −0.26 / −0.01 | −0.46 / −0.27 |
|  | logistic | −0.03 / −0.00 | −0.32 / −0.19 |
|  | pole write | −0.01 / −0.00 | −0.24 / −0.22 |
|  | random | −0.05 to −0.00 / −0.04 to −0.01 | −0.23 to −0.20 / −0.26 to −0.20 |
| Qwen L13/N3326− (year) | mass-mean | −2.35 / −0.13 | −3.12 / −0.36 |
|  | logistic | −0.01 / +0.00 | −0.16 / −0.25 |
|  | pole write | −0.03 / −0.00 | −0.41 / −0.39 |
|  | random | −0.02 to +0.00 / −0.03 to −0.00 | −0.20 to −0.13 / −0.28 to −0.25 |
| Qwen L4/N3208+ (year) | mass-mean | −3.19 / −0.21 | −3.21 / −0.25 |
|  | logistic | −0.01 / −0.00 | −0.23 / −0.16 |
|  | pole write | −0.02 / −0.01 | −0.30 / −0.56 |
|  | random | −0.02 to −0.00 / −0.04 to −0.00 | −0.11 to −0.09 / −0.21 to −0.19 |
| Qwen L17/N1420+ (thousands) | mass-mean | −1.71 / −0.10 | −4.90 / −0.33 |
|  | logistic | −0.03 / −0.00 | −0.53 / −0.22 |
|  | pole write | −0.01 / −0.01 | −0.09 / −0.24 |
|  | random | −0.01 to +0.01 / −0.03 to −0.00 | −0.12 to −0.06 / −0.31 to −0.25 |
| GPT-2 L0/N1923+ (street) | mass-mean | −0.63 / −0.01 | −1.56 / −0.54 |
|  | logistic | −0.39 / −0.00 | −1.29 / −0.59 |
|  | pole write | −0.04 / −0.00 | −1.31 / −0.25 |
|  | random | +0.00 to +0.01 / −0.00 to +0.00 | −0.78 to −0.39 / −0.26 to −0.22 |

The raise edit's next-token changes are in `probe-comparison.jsonl`. They are not in the table, because adding the concept to a negative token has no single next token that it should make likely.

**The mass-mean termination is a change to the concept, not general damage.** On three Qwen rows, projecting the mass-mean direction out leaves 0.08–0.22 of the gap, with a KL of 0.21–0.81 nats. A random direction projected out leaves 0.94–1.02 of the gap with a KL of at most 0.043. The next token shows where the KL falls. On the year and thousands rows, the text's next token after a positive token loses 1.71–3.19 nats. After a negative token it loses 0.10–0.21. A random direction changes either by at most 0.05. So the model loses most of what it writes after the concept, a year's next digit or a numeral's next group. The rest of the text changes much less. The negatives' loss is still above the random floor, so the edit is not perfectly specific. On L6/N4837+ (feminine) the same pattern is smaller (−0.26 against −0.01). The token after a feminine word depends less on its gender than a year's next digit depends on the year.

**Subtracting the mass-mean direction changes what the model writes.** On the Qwen year and thousands rows it lowers the positives' next token by 3.12–4.90 nats, against 0.25–0.36 on the negatives. A random direction lowers the positives by 0.06–0.20. The logistic direction and the pole's write lower the positives by 0.09–0.53 nats on Qwen. They lower the negatives by 0.16–0.56, so most of that is not specific to the concept. The one clear exception is the logistic direction on L17/N1420+ (−0.53 on the positives, −0.22 on the negatives). On GPT-2, the pole's write lowers the positives by 1.31 nats, above the random range (0.39–0.78). This agrees with the readout: GPT-2 L0/N1923+ is the one pole whose write moves its concept by more than a random direction.

## Caveats

- **The labels approximate the concepts.** The `thousands` rule marks every digit and comma of the numeral. L17/N1420+ claims only the non-final digits after a separator and stays silent on a group's last digit. The `year` rule marks any number from 1500 to 2029, some of which are counts. A pole that matches its explanation exactly can still lose BA to a rule that is broader than the explanation. Both effects lower the pole's score, not the probes'. Rank is less affected by this than BA, because every neuron is measured against the same labels.
- **Thresholds transfer worse than rankings.** Every probe's AUROC is about 0.99–1.00, but the dense logistic probe's BA at its training threshold is 0.80–0.92 on two rows. Its scores shift between the Pile and FineWeb-Edu. That is why *neurons needed* is measured against the better of the two dense probes. It is also why the k-sparse curve of L17/N1420+ falls past k = 32.
- **One random-init seed.** The floor comes from one draw of fresh weights (seed 0), with no interval. It is far below the trained arm on every Qwen row, so a second draw is unlikely to change the reading. It does not give the floor's spread.
- **One seed, one rule per concept, five records.** The intervals cover the held-out sample only. They do not cover another training seed, another rule or another corpus. The numbers support the qualitative reading above, not small differences between rows.
- **A percentile bootstrap fails at 0 and 1.** When every resample gives the same value, as recall 1.00 on the thin GPT-2 row, the interval has no width. Read such an interval with the count of positives beside it.
- **Correlational, except *Steering and projection*.** A probe finds information that is linearly present, whether or not the model uses it. *Steering and projection* tests the directions causally, against a linear readout at the last block and against the text's own next token. The next token is a broad measure: it counts every way that an edit changes the next token, not only through the concept. The other causal counterpart is issue #3229 (a DAS direction compared with the pole by interchange intervention).
- **One size, and an isotropic control.** The steering size is the norm of the class-mean difference, the same for every direction. Raise and lower shifts above 1 (GPT-2) mean that this size overshoots on that row. The control directions are drawn uniformly on the sphere, three per pole. The residual stream is not isotropic, so a random direction mostly points where the activations vary little. A control drawn from the activations' covariance would be stronger (#9231).

## Reproduce

```bash
E=exchange/probe-comparison
uv run open-interpretability corpus --dataset fineweb-edu --docs 500 --seed 0 --out $E/fineweb-edu.jsonl
for c in thousands year feminine street; do
  uv run python scripts/probe_comparison.py labels --concept $c --corpus corpus.jsonl --out $E/$c.pile.jsonl
  uv run python scripts/probe_comparison.py labels --concept $c --corpus $E/fineweb-edu.jsonl --out $E/$c.fineweb.jsonl
done
uv run open-interpretability probe-compare --record wiki/experiments/Qwen--Qwen2.5-0.5B/L6/N4837-positive/20261028T140732Z.json \
  --train $E/feminine.pile.jsonl --test $E/feminine.fineweb.jsonl --concept "<the rule>" --intervene \
  --out $E/qwen-L6-N4837.report.json
# … likewise for the other four records (table above). Each report has intervals over
# --resamples (default 1,000) bootstrap resamples of the held-out documents.
# The random-init floor: the same command with fresh weights from seed 0, and no --intervene.
uv run open-interpretability probe-compare --record wiki/experiments/Qwen--Qwen2.5-0.5B/L6/N4837-positive/20261028T140732Z.json \
  --train $E/feminine.pile.jsonl --test $E/feminine.fineweb.jsonl --concept "<the rule>" --random-init 0 \
  --out $E/qwen-L6-N4837.random.report.json
# … likewise for the other four records, then:
uv run python scripts/probe_comparison.py report $E/*.report.json --out docs/analyses/probe-comparison.jsonl
```

The records used are Qwen L17/N1420+ `20261023T061522Z`, L4/N3208+ `20261029T043016Z`, L13/N3326− `20261027T001745Z`, L6/N4837+ `20261028T140732Z` and GPT-2 L0/N1923+ `20261027T201500Z`. Each run takes a few minutes on Apple's GPU, or about 12 minutes with `--intervene`. With `--intervene`, a run also steers three random directions (`--random-directions`), and takes about 5 minutes on an RTX 4070 Ti.
