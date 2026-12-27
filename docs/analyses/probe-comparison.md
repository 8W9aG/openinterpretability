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

**No verified Qwen pole is its layer's whole representation of its concept.** Every concept is linearly decodable from the layer almost perfectly (AUROC ≥ 0.99), and the best single pole falls well short of that. A random feature map can also give a high readout (Kutluozen, Internò and Klindt, `docs/literature/linear-probe-evidence.md`). But the same probes on a random-init copy of each model reach AUROC 0.50–0.87 only (*Random-init floor*, below). A copy that keeps the trained embedding reaches 0.65–0.96 on Qwen. At a 1% false-positive rate its recall is 0.04–0.43, against 0.82–1.00 on the trained layers. So the trained layers' readout comes from training, not from the probes. The k-sparse curves rise smoothly up to about 32 neurons, which is the signature Gurnee et al. (2023) give for a feature spread over many neurons rather than held by one.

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

**Why the Qwen floor is lower than the literature's.** Wilam (`docs/literature/calibrated-concept-profiles.md`) probes an untrained OpenCoder-1.5B. A linear probe on its MLP hidden units separates 164 Python constructs from the same tokens out of role. Its median accuracy is 0.80. The ViTs of Kutluozen et al. reach R² 0.33–0.66. The fresh Qwen is a weaker feature map. In it, the token's identity is weak from layer 0 on. Take the 10 most common tokens of 60 Pile documents, and standardise the hidden units. The mean cosine between two occurrences of one token is 0.08 at layer 0, and 0.02 at layers 6 and 17. In the trained model it is 0.64, 0.12 and 0.11. The fresh embedding's norm (about 0.6) is small next to the outputs of the fresh blocks (10–50). With random attention, those outputs are averages over the context. So this floor is the floor of Qwen's initialiser at these concepts, not of every random feature map. A copy that keeps the trained embedding and draws only the blocks fresh is a stronger floor (next section).

### A floor that keeps the trained embedding

`probe-compare --random-init 0 --keep-embedding` (#9025) keeps the trained token table, any learned position table (GPT-2's `wpe`) and the output head. It draws the blocks and the final norm fresh from seed 0, as above. So each layer is a random map of the token's real embedding and its context. This is closer to the "any rich feature map" of Kutluozen et al. The labels, the token samples and the pole index are the same as in the other two arms.

Held-out (FineWeb-Edu) balanced accuracy, with AUROC in brackets, all-fresh arm → arm with the trained embedding:

| Pole | Pole, fitted | Rank | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | 0.48 (0.47) → 0.50 (0.48) | 4,553 → 1,134 | 0.50 (0.51) → 0.53 (0.81) | 0.52 (0.52) → 0.58 (0.61) | 0.55 (0.60) → 0.68 (0.85) | 0.53 (0.56) → 0.60 (0.62) |
| Qwen L13/N3326− (year) | 0.50 (0.51) → 0.50 (0.47) | 3,511 → 646 | 0.53 (0.57) → 0.65 (0.84) | 0.58 (0.61) → 0.70 (0.75) | 0.62 (0.70) → 0.78 (0.91) | 0.63 (0.69) → 0.71 (0.77) |
| Qwen L4/N3208+ (year) | 0.51 (0.51) → 0.50 (0.47) | 2,627 → 393 | 0.56 (0.67) → 0.77 (0.93) | 0.65 (0.72) → 0.74 (0.79) | 0.72 (0.82) → 0.87 (0.96) | 0.70 (0.76) → 0.74 (0.81) |
| Qwen L17/N1420+ (thousands) | 0.50 (0.47) → 0.52 (0.52) | 4,141 → 2,064 | 0.50 (0.50) → 0.50 (0.65) | 0.51 (0.54) → 0.59 (0.62) | 0.52 (0.60) → 0.53 (0.75) | 0.58 (0.60) → 0.59 (0.64) |
| GPT-2 L0/N1923+ (street) | 0.49 (0.48) → 0.50 (0.56) | 2,419 → 2,635 | 0.60 (0.86) → 0.90 (1.00) | 0.82 (0.85) → 0.97 (1.00) | 0.67 (0.87) → 0.90 (1.00) | 0.80 (0.85) → 0.87 (1.00) |

Recall at a 1% false-positive rate, trained arm → arm with the trained embedding:

| Pole | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- |
| Qwen L6/N4837+ | 1.00 → 0.17 | 0.99 → 0.04 | 1.00 → 0.25 | 1.00 → 0.06 |
| Qwen L13/N3326− | 0.99 → 0.17 | 0.85 → 0.07 | 0.99 → 0.27 | 0.82 → 0.09 |
| Qwen L4/N3208+ | 1.00 → 0.40 | 0.97 → 0.09 | 0.99 → 0.43 | 0.94 → 0.11 |
| Qwen L17/N1420+ | 0.95 → 0.08 | 0.89 → 0.04 | 0.96 → 0.08 | 0.86 → 0.04 |
| GPT-2 L0/N1923+, *thin* | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 | 1.00 → 1.00 |

The k-sparse curves of the arm with the trained embedding (held-out BA):

| Pole | k = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ | 0.49 | 0.52 | 0.56 | 0.56 | 0.58 | 0.59 | 0.59 | 0.62 |
| Qwen L13/N3326− | 0.58 | 0.61 | 0.62 | 0.63 | 0.65 | 0.65 | 0.68 | 0.69 |
| Qwen L4/N3208+ | 0.59 | 0.66 | 0.70 | 0.72 | 0.72 | 0.72 | 0.71 | 0.79 |
| Qwen L17/N1420+ | 0.55 | 0.54 | 0.51 | 0.55 | 0.55 | 0.55 | 0.56 | 0.53 |
| GPT-2 L0/N1923+ | 0.92 | 0.95 | 0.96 | 0.87 | 0.97 | 0.90 | 0.87 | 0.87 |

**The trained embedding raises the Qwen floor, most at the earliest layer.** The dense logistic probes' AUROC goes from 0.50–0.67 to 0.65–0.93 on the hidden layer, and from 0.60–0.82 to 0.75–0.96 on the residual stream. The highest floor is at L4 (0.93 and 0.96). The lowest is at L17 (0.65 and 0.75). This fits the reading above: the all-fresh copy lost the token's identity, and the real embedding brings much of it back. By L17 the fresh blocks wash most of it out again.

**The trained layers stay above this floor, by a wide margin where it matters.** On AUROC the gap is small at L4: 0.99–1.00 trained against 0.96 [0.95, 0.97] on the residual stream. On balanced accuracy and at a 1% false-positive rate it is large on every Qwen row. A trained dense probe finds 0.82–1.00 of the positives at that rate. The same probe on the copy with the trained embedding finds 0.04–0.43. So a random map of the real embedding ranks most positives above most negatives, but it does not separate them cleanly. The trained layers do. So the claim stands against this floor too. Each concept is linearly decodable from the trained layer, beyond what a random map gives.

**The k-sparse rise is still learned.** With the trained embedding the curves start at 0.49–0.59 at k = 1 on Qwen and reach 0.53–0.79 at k = 256. The trained curves start at 0.79–0.85 and reach 0.97–0.98 at k = 32. The floor's curves rise more than the all-fresh ones (L4 by 0.20, against 0.06), but they stay below the trained curves at every k. So the reading of a concept spread over about 32 neurons stands.

**No pole is special here either.** The pole indices rank 393rd to 2,635th of their layer's 3,072 or 4,864 neurons. None is near the top, where the trained L6 and L13 poles rank 2nd and 3rd. That is a check that the arm reuses only the embedding.

**At GPT-2 L0, the trained embedding is enough.** With the trained embedding, every dense probe reaches AUROC 1.00 on ' Street'-type tokens, and recall 1.00 at a 1% false-positive rate. One neuron of the fresh layer reaches BA 0.92 (k = 1). That is the same as the trained pole's fitted 0.93. At layer 0 the token's own embedding names the token, so a random layer on top of it keeps the token's identity. The trained probes' 1.00 on this row shows nothing that the trained layer 0 learned. With 15 held-out positives the row was too thin already. After this floor, no reason is left to read it as evidence of a dedicated neuron.

## Steering and projection

Representation Engineering found that the direction with the best correlation changed behaviour least (`docs/literature/representation-engineering.md`, section 5.1). The tables above score directions by correlation only. So `probe-compare --intervene` (#5073) also runs two of that paper's causal tests. The tests act on the residual stream after the pole's layer, along three directions: the mass-mean probe, the logistic probe and the pole's signed `w_out`. Random directions of two kinds are the control, 10 of each (seeds 0 to 9). *Isotropic* directions are drawn uniformly on the sphere (#8687). *Covariance-matched* directions are drawn from the covariance of the clean training activations at the layer (#9231). Each one is `Xcᵀz`, where `Xc` is the centred activations and `z` has one standard normal value per token. The residual stream is not isotropic. So a uniform direction mostly points where the activations vary little, and a covariance-matched one points where they vary most. An effect that a random direction also gives is general damage, not the concept.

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
|  |  | random, isotropic (10) | −0.04 to 0.07 | 1.00 to 1.02 (0.000–0.043) | 0.88–0.89 | −0.08 to 0.15 (0.19–0.26) | −0.11 to 0.04 (0.20–0.26) |
|  |  | random, covariance (10) | −0.11 to 0.23 | 0.96 to 1.01 (0.005–0.145) | 0.87–0.89 | −0.13 to 0.27 (0.24–0.33) | −0.22 to 0.16 (0.27–0.43) |
| Qwen L13/N3326− (year) | 0.94 | mass-mean | 1.00 | 0.08 (0.579) | 0.62 | 0.19 (0.52) | 0.93 (0.90) |
|  |  | logistic | 0.26 | 0.98 (0.001) | 0.94 | −0.01 (0.23) | 0.19 (0.24) |
|  |  | pole write | 0.11 | 0.99 (0.008) | 0.94 | −0.11 (0.64) | 0.32 (0.39) |
|  |  | random, isotropic (10) | −0.06 to 0.03 | 0.95 to 1.00 (0.000–0.034) | 0.94 | −0.07 to 0.02 (0.21–0.27) | −0.06 to 0.32 (0.22–0.26) |
|  |  | random, covariance (10) | −0.18 to 0.22 | 0.46 to 0.91 (0.229–3.494) | 0.91–0.94 | −0.09 to 0.06 (0.11–0.40) | −0.11 to 0.31 (0.09–0.39) |
| Qwen L4/N3208+ (year) | 0.94 | mass-mean | 1.00 | 0.16 (0.809) | 0.71 | 0.29 (1.04) | 0.82 (0.84) |
|  |  | logistic | 0.33 | 0.97 (0.001) | 0.94 | 0.03 (0.21) | 0.18 (0.18) |
|  |  | pole write | 0.04 | 0.99 (0.011) | 0.94 | 0.01 (0.32) | 0.06 (0.52) |
|  |  | random, isotropic (10) | −0.05 to 0.04 | 0.94 to 1.01 (0.000–0.043) | 0.94 | −0.00 to 0.03 (0.16–0.23) | −0.08 to 0.04 (0.15–0.19) |
|  |  | random, covariance (10) | −0.22 to 0.30 | 0.15 to 0.77 (0.602–6.670) | 0.76–0.95 | −0.01 to 0.05 (0.12–0.56) | −0.02 to 0.21 (0.12–0.56) |
| Qwen L17/N1420+ (thousands) | 0.94 | mass-mean | 1.00 | 0.22 (0.214) | 0.72 | 0.39 (0.72) | 0.97 (0.66) |
|  |  | logistic | 0.34 | 0.88 (0.001) | 0.94 | 0.08 (0.25) | 0.46 (0.22) |
|  |  | pole write | −0.00 | 0.99 (0.007) | 0.94 | 0.02 (0.22) | 0.03 (0.22) |
|  |  | random, isotropic (10) | −0.07 to 0.03 | 0.97 to 1.01 (0.001–0.030) | 0.94–0.95 | −0.15 to 0.07 (0.22–0.25) | −0.19 to 0.39 (0.21–0.28) |
|  |  | random, covariance (10) | −0.34 to 0.27 | 0.65 to 1.00 (0.013–0.694) | 0.93–0.95 | −0.13 to 0.12 (0.17–0.33) | −0.02 to 0.42 (0.17–0.32) |
| GPT-2 L0/N1923+ (street) | 0.77 | mass-mean | 1.00 | 0.19 (0.006) | 0.59 | 2.05 (5.86) | 1.11 (0.58) |
|  |  | logistic | 0.75 | 0.45 (0.001) | 0.68 | 1.47 (3.85) | 0.87 (0.64) |
|  |  | pole write | 0.47 | 0.87 (0.001) | 0.74 | 0.38 (0.69) | 0.48 (0.29) |
|  |  | random, isotropic (10) | −0.07 to 0.08 | 0.99 to 1.00 (0.000–0.001) | 0.77 | 0.02 to 0.17 (0.25–0.79) | −0.03 to 0.33 (0.25–0.40) |
|  |  | random, covariance (10) | −0.21 to 0.15 | 0.62 to 1.02 (0.006–1.079) | 0.71–0.78 | −0.04 to 0.44 (0.50–1.98) | −0.38 to 0.80 (0.34–1.31) |

**Directions that correlate equally well differ causally.** RepE's result holds on all five rows. On the residual stream the logistic and mass-mean probes both separate the held-out tokens almost perfectly (AUROC about 0.99–1.00 on Qwen). But on every Qwen row, projecting the logistic direction out leaves 0.88–0.98 of the readout's gap. Its KL is at most 0.003. The mass-mean direction is the one that moves the readout. Projecting it out leaves 0.08–0.72 of the gap. Subtracting it moves the positives 0.46–0.97 of the way to the negatives. On GPT-2 the logistic direction is closer to the mass-mean one (cosine 0.75). It moves the readout about two thirds to three quarters as far. On Qwen the steering KLs are of the same order for all three directions (0.18–1.04), and for the random directions (0.09–0.56). So a steering KL of about 0.2 is what any direction of this size costs. The raise and lower shifts compare directions at similar damage to the output.

**The pole's write is almost causally silent at this size.** Projecting the pole's write out leaves 0.87–0.99 of the gap on every row. Steering along it moves the readout by at most 0.48 of the gap. On Qwen it moves it by at most 0.32, and on L4/N3208+ and L17/N1420+ by at most 0.06. That fits the correlational result above: the pole's write is a small component of the concept's direction (cosine to the mass-mean direction −0.00 to 0.47). The verified pole is part of how the layer writes its concept, not the main route.

**The mass-mean termination holds against the covariance-matched control.** The covariance-matched directions do much more damage than the isotropic ones. On L4 and L13, projecting one out leaves only 0.15–0.91 of the readout's gap, at a KL of up to 6.7. These directions point mostly along the few dimensions where the activations vary most. When such a dimension is taken out, every token is damaged, and the readout's gap shrinks with it. So the share of the gap that is left does not separate the mass-mean direction from this control on every row. On L4, covariance seed 0 leaves 0.15 of the gap, and the mass-mean direction leaves 0.16. Two measures still separate them on every row:

- *The readout's AUROC after projection.* The mass-mean direction takes it to 0.59–0.81. The lowest that a covariance-matched direction gives is 0.71–0.93, and on each row that lowest value is above the mass-mean one. On L4, seed 0 gives 0.76 against 0.71, at a KL of 6.67 against 0.81.
- *What the edit does to the next token.* Projecting the mass-mean direction out lowers the next token's log-probability 15 to 60 times more on the positive tokens than on the negatives. On Qwen that is −0.26 to −3.19 nats against −0.01 to −0.21. A covariance-matched direction that does damage (a KL above 0.1) lowers it about as much or more on the negatives (next table).

So the mass-mean direction's termination is specific to the concept, and the covariance-matched control's is general damage.

**On Qwen, the pole's write does no more than a random direction, of either kind.** Projected out, the pole's write leaves 0.99 of the gap. The isotropic directions leave 0.94–1.02, and the covariance-matched ones leave as much or less. Steered, the pole's write moves the readout no further than the furthest random direction on every Qwen row. On L6/N4837+ it raises the readout by 0.20. With 3 isotropic seeds that looked a little more than random (at most 0.12). Against 10 isotropic seeds (up to 0.15) and the covariance-matched ones (up to 0.27), it does not. On L13/N3326− its lower shift of 0.32 equals the top of both ranges (0.32 and 0.31). On L4/N3208+ and L17/N1420+ its shifts are 0.01–0.06, inside the range of both controls.

**GPT-2 L0/N1923+ is no longer a clear exception.** Its write raises the readout by 0.38 and lowers it by 0.48. That is above every isotropic direction (at most 0.17 and 0.33). But one covariance-matched direction raises the readout by 0.44, and one lowers it by 0.80. Those directions cost more KL than the pole's write (0.50–1.98 against 0.69 to raise, 0.34–1.31 against 0.29 to lower). So at equal damage the pole's write may still do more than this control, but at equal size it does not.

The behavioural measure, in nats. Each cell is the change in the log-probability of the text's next token on the positive tokens / on the negatives. For the random directions, each side is the range over the 10 seeds:

| Pole | Direction | Termination: next token (+ / −) | Lower: next token (+ / −) |
| --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | mass-mean | −0.26 / −0.01 | −0.46 / −0.27 |
|  | logistic | −0.03 / −0.00 | −0.32 / −0.19 |
|  | pole write | −0.01 / −0.00 | −0.24 / −0.22 |
|  | random, isotropic | −0.05 to 0.00 / −0.04 to 0.00 | −0.30 to −0.19 / −0.26 to −0.19 |
|  | random, covariance | −0.09 to −0.01 / −0.14 to −0.00 | −0.49 to −0.22 / −0.43 to −0.26 |
| Qwen L13/N3326− (year) | mass-mean | −2.35 / −0.13 | −3.12 / −0.36 |
|  | logistic | −0.01 / +0.00 | −0.16 / −0.25 |
|  | pole write | −0.03 / −0.00 | −0.41 / −0.39 |
|  | random, isotropic | −0.02 to 0.00 / −0.03 to −0.00 | −0.20 to −0.11 / −0.29 to −0.24 |
|  | random, covariance | −2.02 to −0.17 / −3.89 to −0.24 | −0.24 to −0.07 / −0.44 to −0.08 |
| Qwen L4/N3208+ (year) | mass-mean | −3.19 / −0.21 | −3.21 / −0.25 |
|  | logistic | −0.01 / −0.00 | −0.23 / −0.16 |
|  | pole write | −0.02 / −0.01 | −0.30 / −0.56 |
|  | random, isotropic | −0.02 to 0.00 / −0.04 to 0.00 | −0.11 to −0.06 / −0.21 to −0.17 |
|  | random, covariance | −5.16 to −0.29 / −7.25 to −0.67 | −0.28 to −0.06 / −0.64 to −0.12 |
| Qwen L17/N1420+ (thousands) | mass-mean | −1.71 / −0.10 | −4.90 / −0.33 |
|  | logistic | −0.03 / −0.00 | −0.53 / −0.22 |
|  | pole write | −0.01 / −0.01 | −0.09 / −0.24 |
|  | random, isotropic | −0.01 to 0.01 / −0.03 to −0.00 | −0.16 to −0.04 / −0.31 to −0.21 |
|  | random, covariance | −0.59 to −0.00 / −0.71 to −0.01 | −0.38 to −0.11 / −0.33 to −0.18 |
| GPT-2 L0/N1923+ (street) | mass-mean | −0.63 / −0.01 | −1.56 / −0.54 |
|  | logistic | −0.39 / −0.00 | −1.29 / −0.59 |
|  | pole write | −0.04 / −0.00 | −1.31 / −0.25 |
|  | random, isotropic | −0.02 to 0.01 / −0.00 to 0.00 | −1.24 to −0.17 / −0.38 to −0.22 |
|  | random, covariance | −1.03 to 0.03 / −1.09 to 0.00 | −2.29 to −0.42 / −1.27 to −0.29 |

The raise edit's next-token changes are in `probe-comparison.jsonl`. They are not in the table, because adding the concept to a negative token has no single next token that it should make likely.

**The mass-mean termination is a change to the concept, not general damage.** On three Qwen rows, projecting the mass-mean direction out leaves 0.08–0.22 of the gap, with a KL of 0.21–0.81 nats. An isotropic direction projected out leaves 0.94–1.02 of the gap with a KL of at most 0.043. A covariance-matched one can leave as little, but then its KL is larger (*The mass-mean termination holds against the covariance-matched control*, above). The next token shows where the KL falls. On the year and thousands rows, the text's next token after a positive token loses 1.71–3.19 nats. After a negative token it loses 0.10–0.21. An isotropic direction changes either by at most 0.05. A covariance-matched direction that changes them changes the negatives about as much or more. So the model loses most of what it writes after the concept, a year's next digit or a numeral's next group. The rest of the text changes much less. The negatives' loss is still above the random floor, so the edit is not perfectly specific. On L6/N4837+ (feminine) the same pattern is smaller (−0.26 against −0.01). The token after a feminine word depends less on its gender than a year's next digit depends on the year.

**Subtracting the mass-mean direction changes what the model writes.** On the Qwen year and thousands rows it lowers the positives' next token by 3.12–4.90 nats, against 0.25–0.36 on the negatives. A random direction lowers the positives by 0.04–0.20 (isotropic) or 0.06–0.38 (covariance-matched). The logistic direction and the pole's write lower the positives by 0.09–0.53 nats on Qwen. They lower the negatives by 0.16–0.56, so most of that is not specific to the concept. The one clear exception is the logistic direction on L17/N1420+ (−0.53 on the positives, −0.22 on the negatives). On GPT-2, the pole's write lowers the positives by 1.31 nats. That is a little above the isotropic range (0.17–1.24), and inside the covariance-matched one (0.42–2.29). This agrees with the readout. GPT-2 L0/N1923+ is the one pole whose write beats an isotropic direction. A covariance-matched direction of the same size matches it.

## Gradient direction

The directions above are statistics of the activations. None of them comes from the effect of an edit. *Bridging the Gap Between Predictiveness and Steerability on Verifiable Tasks* (`docs/literature/predictiveness-steerability-gap.md`) uses the gradient of the outcome as the best local direction (#10008). So `probe-compare --intervene` also steers four directions that come from gradients:

- *Gradient*: the gradient of the mean log-probability of the text's next token on the positive training tokens. The gradient is with respect to one vector that the edit adds after the pole's layer, at every position. Each batch needs one forward pass and one backward pass for each measure.
- *Readout gradient*: the gradient of the readout's gap, the positives' mean readout plus the negatives' mean readout. It is the best local direction for the raise and lower shifts.
- *Reversed gradient*: the gradient with its sign changed.
- *Half difference*: the gradient on the even training documents minus the gradient on the odd ones. The paper found that directions of this kind did far more damage than isotropic random directions of the same norm.

**The first-order prediction.** For each direction *u* and size *s*, the change that a measure gets to first order is *s*⟨*u*, *g*⟩, with *g* the measure's gradient. The raise shift uses the negatives' readout gradient and the lower shift the positives', each divided by the clean gap. The next-token changes use the next-token gradients of each class. The full size is the norm of the class-mean difference, as above. So the prediction is also checked at a *small size*, 0.1 of the full size (`SMALL_STEP_SHARE`). At that size every direction has a KL of at most 0.013 nats.

Each cell is the first-order prediction / the measured change. The raise and lower shifts are shares of the readout's clean gap. The random directions are not in the table: their cosine to the gradient is −0.10 to 0.08 on every row (`probe-comparison.jsonl`).

| Pole | Direction | cos to gradient | cos to readout gradient | Raise, small size | Raise, full size | Lower, small size | Lower, full size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | mass-mean | 0.05 | 0.29 | 0.039 / 0.044 | 0.39 / 0.69 | 0.040 / 0.040 | 0.40 / 0.46 |
|  | logistic | 0.08 | 0.08 | 0.009 / 0.013 | 0.09 / 0.22 | 0.013 / 0.012 | 0.13 / 0.11 |
|  | pole write | −0.05 | 0.08 | 0.012 / 0.014 | 0.12 / 0.20 | 0.009 / 0.006 | 0.09 / −0.02 |
|  | gradient | 1.00 | 0.06 | 0.005 / 0.006 | 0.05 / 0.14 | 0.011 / 0.009 | 0.11 / 0.20 |
|  | readout gradient | 0.06 | 1.00 | 0.117 / 0.137 | 1.17 / 1.49 | 0.150 / 0.155 | 1.50 / 2.09 |
|  | reversed gradient | −1.00 | −0.06 | −0.005 / −0.005 | −0.05 / −0.08 | −0.011 / −0.010 | −0.11 / −0.14 |
|  | half difference | −0.10 | −0.06 | −0.010 / −0.013 | −0.10 / −0.08 | −0.006 / −0.011 | −0.06 / −0.10 |
| Qwen L13/N3326− (year) | mass-mean | 0.14 | 0.21 | 0.008 / 0.007 | 0.08 / 0.19 | 0.047 / 0.049 | 0.47 / 0.93 |
|  | logistic | 0.02 | 0.04 | 0.001 / 0.000 | 0.01 / −0.01 | 0.011 / 0.009 | 0.11 / 0.19 |
|  | pole write | 0.15 | 0.00 | −0.004 / −0.003 | −0.04 / −0.11 | 0.004 / 0.010 | 0.04 / 0.32 |
|  | gradient | 1.00 | 0.10 | −0.001 / −0.002 | −0.01 / −0.06 | 0.027 / 0.026 | 0.27 / 0.47 |
|  | readout gradient | 0.10 | 1.00 | 0.071 / 0.062 | 0.71 / 0.84 | 0.191 / 0.193 | 1.91 / 1.18 |
|  | reversed gradient | −1.00 | −0.10 | 0.001 / 0.001 | 0.01 / −0.02 | −0.027 / −0.021 | −0.27 / −0.01 |
|  | half difference | 0.08 | −0.01 | −0.005 / −0.007 | −0.05 / −0.12 | 0.002 / −0.009 | 0.02 / 0.13 |
| Qwen L4/N3208+ (year) | mass-mean | 0.16 | 0.25 | 0.003 / 0.002 | 0.03 / 0.29 | 0.027 / 0.027 | 0.27 / 0.82 |
|  | logistic | 0.06 | 0.07 | 0.001 / 0.001 | 0.01 / 0.03 | 0.008 / 0.010 | 0.08 / 0.18 |
|  | pole write | −0.01 | −0.06 | −0.001 / 0.000 | −0.01 / 0.01 | −0.006 / −0.006 | −0.06 / 0.06 |
|  | gradient | 1.00 | −0.04 | −0.004 / −0.002 | −0.04 / 0.00 | −0.001 / 0.003 | −0.01 / 0.05 |
|  | readout gradient | −0.04 | 1.00 | 0.029 / 0.028 | 0.29 / 0.70 | 0.090 / 0.083 | 0.90 / 0.90 |
|  | reversed gradient | −1.00 | 0.04 | 0.004 / 0.003 | 0.04 / 0.12 | 0.001 / 0.000 | 0.01 / 0.02 |
|  | half difference | 0.10 | 0.00 | −0.001 / 0.000 | −0.01 / −0.01 | 0.001 / −0.002 | 0.01 / 0.22 |
| Qwen L17/N1420+ (thousands) | mass-mean | 0.15 | 0.24 | 0.026 / 0.024 | 0.26 / 0.39 | 0.103 / 0.082 | 1.03 / 0.97 |
|  | logistic | 0.16 | 0.11 | 0.008 / 0.007 | 0.08 / 0.08 | 0.054 / 0.045 | 0.54 / 0.46 |
|  | pole write | 0.01 | −0.01 | 0.003 / 0.002 | 0.03 / 0.02 | −0.010 / −0.008 | −0.10 / 0.03 |
|  | gradient | 1.00 | 0.30 | 0.005 / 0.003 | 0.05 / 0.21 | 0.160 / 0.122 | 1.60 / 0.58 |
|  | readout gradient | 0.30 | 1.00 | 0.116 / 0.110 | 1.16 / 1.81 | 0.430 / 0.325 | 4.30 / 1.49 |
|  | reversed gradient | −1.00 | −0.30 | −0.005 / −0.003 | −0.05 / −0.05 | −0.160 / −0.121 | −1.60 / −0.30 |
|  | half difference | 0.00 | −0.02 | −0.009 / −0.009 | −0.09 / −0.10 | −0.004 / −0.004 | −0.04 / 0.05 |
| GPT-2 L0/N1923+ (street) | mass-mean | −0.06 | 0.27 | 0.015 / 0.021 | 0.15 / 2.05 | 0.098 / 0.085 | 0.98 / 1.11 |
|  | logistic | −0.03 | 0.25 | 0.017 / 0.019 | 0.17 / 1.47 | 0.088 / 0.075 | 0.88 / 0.87 |
|  | pole write | −0.02 | 0.09 | 0.003 / 0.006 | 0.03 / 0.38 | 0.035 / 0.025 | 0.35 / 0.48 |
|  | gradient | 1.00 | 0.04 | 0.008 / 0.012 | 0.08 / 0.37 | 0.008 / 0.015 | 0.08 / 0.14 |
|  | readout gradient | 0.04 | 1.00 | 0.130 / 0.120 | 1.30 / 2.20 | 0.293 / 0.220 | 2.93 / 1.35 |
|  | reversed gradient | −1.00 | −0.04 | −0.008 / −0.010 | −0.08 / 0.36 | −0.008 / −0.009 | −0.08 / 0.21 |
|  | half difference | −0.38 | 0.19 | 0.020 / 0.019 | 0.20 / 0.40 | 0.059 / 0.049 | 0.59 / 1.07 |

The positives' next token, in nats, as the first-order prediction / the measured change:

| Pole | Direction | Raise, small size | Lower, small size | Raise, full size | Lower, full size |
| --- | --- | --- | --- | --- | --- |
| Qwen L6/N4837+ (feminine) | mass-mean | 0.005 / 0.001 | −0.005 / −0.006 | 0.05 / −0.31 | −0.05 / −0.46 |
|  | logistic | 0.009 / 0.001 | −0.009 / −0.006 | 0.09 / −0.22 | −0.09 / −0.32 |
|  | pole write | −0.005 / −0.003 | 0.005 / −0.006 | −0.05 / −0.60 | 0.05 / −0.24 |
|  | gradient | 0.107 / −0.004 | −0.107 / −0.005 | 1.07 / −0.50 | −1.07 / −0.76 |
|  | readout gradient | 0.006 / −0.007 | −0.006 / −0.009 | 0.06 / −0.70 | −0.06 / −1.94 |
|  | reversed gradient | −0.107 / −0.005 | 0.107 / −0.004 | −1.07 / −0.76 | 1.07 / −0.50 |
|  | half difference | −0.010 / −0.006 | 0.010 / −0.004 | −0.10 / −0.54 | 0.10 / −0.69 |
| Qwen L13/N3326− (year) | mass-mean | 0.006 / 0.003 | −0.006 / −0.008 | 0.06 / −0.19 | −0.06 / −3.12 |
|  | logistic | 0.001 / 0.002 | −0.001 / −0.005 | 0.01 / −0.13 | −0.01 / −0.16 |
|  | pole write | 0.007 / −0.016 | −0.007 / −0.022 | 0.07 / −1.04 | −0.07 / −0.41 |
|  | gradient | 0.044 / 0.001 | −0.044 / −0.020 | 0.44 / −0.74 | −0.44 / −0.73 |
|  | readout gradient | 0.004 / 0.001 | −0.004 / −0.016 | 0.04 / −0.33 | −0.04 / −1.93 |
|  | reversed gradient | −0.044 / −0.020 | 0.044 / 0.001 | −0.44 / −0.73 | 0.44 / −0.74 |
|  | half difference | 0.003 / −0.010 | −0.003 / −0.015 | 0.03 / −0.92 | −0.03 / −0.64 |
| Qwen L4/N3208+ (year) | mass-mean | 0.007 / 0.003 | −0.007 / −0.008 | 0.07 / −0.27 | −0.07 / −3.21 |
|  | logistic | 0.003 / 0.003 | −0.003 / −0.006 | 0.03 / −0.08 | −0.03 / −0.23 |
|  | pole write | 0.000 / −0.003 | 0.000 / −0.003 | 0.00 / −0.21 | 0.00 / −0.30 |
|  | gradient | 0.045 / 0.005 | −0.045 / −0.020 | 0.45 / −0.37 | −0.45 / −0.64 |
|  | readout gradient | −0.002 / 0.007 | 0.002 / −0.018 | −0.02 / −0.39 | 0.02 / −1.65 |
|  | reversed gradient | −0.045 / −0.020 | 0.045 / 0.005 | −0.45 / −0.64 | 0.45 / −0.37 |
|  | half difference | 0.005 / −0.002 | −0.005 / −0.008 | 0.05 / −0.36 | −0.05 / −0.61 |
| Qwen L17/N1420+ (thousands) | mass-mean | 0.020 / 0.010 | −0.020 / −0.018 | 0.20 / −0.23 | −0.20 / −4.90 |
|  | logistic | 0.022 / 0.015 | −0.022 / −0.019 | 0.22 / −0.04 | −0.22 / −0.53 |
|  | pole write | 0.001 / −0.001 | −0.001 / −0.001 | 0.01 / −0.14 | −0.01 / −0.09 |
|  | gradient | 0.133 / 0.073 | −0.133 / −0.133 | 1.33 / −1.65 | −1.33 / −3.23 |
|  | readout gradient | 0.040 / 0.014 | −0.040 / −0.043 | 0.40 / −1.64 | −0.40 / −2.58 |
|  | reversed gradient | −0.133 / −0.133 | 0.133 / 0.073 | −1.33 / −3.23 | 1.33 / −1.65 |
|  | half difference | 0.000 / 0.010 | 0.000 / −0.027 | 0.00 / −1.51 | 0.00 / −1.04 |
| GPT-2 L0/N1923+ (street) | mass-mean | −0.015 / −0.027 | 0.015 / 0.006 | −0.15 / −4.81 | 0.15 / −1.56 |
|  | logistic | −0.010 / −0.023 | 0.010 / −0.006 | −0.10 / −3.08 | 0.10 / −1.29 |
|  | pole write | −0.006 / 0.017 | 0.006 / −0.026 | −0.06 / −1.16 | 0.06 / −1.31 |
|  | gradient | 0.276 / −0.041 | −0.276 / 0.024 | 2.76 / −2.36 | −2.76 / −2.08 |
|  | readout gradient | 0.011 / −0.093 | −0.011 / 0.032 | 0.11 / −4.00 | −0.11 / −4.46 |
|  | reversed gradient | −0.276 / 0.024 | 0.276 / −0.041 | −2.76 / −2.08 | 2.76 / −2.36 |
|  | half difference | −0.105 / −0.028 | 0.105 / −0.011 | −1.05 / −2.91 | 1.05 / −5.67 |

**Neither the mass-mean direction nor the pole's write is close to the gradient.** The mass-mean direction's cosine to the next-token gradient is −0.06 to 0.16 on the five rows. The pole's write's is −0.05 to 0.15. Their cosines to the readout gradient are 0.21 to 0.29 for the mass-mean direction, and −0.06 to 0.09 for the pole's write. The two gradients are also far apart: their cosine is −0.04 to 0.30. The mass-mean direction separates the classes, and is not the direction of steepest change of either measure.

**For the readout, the first-order prediction gives the sign.** At the small size, the prediction and the measured shift have the same sign in 67 of 70 cases. Each of the three exceptions is a lower shift with a prediction below 0.002 of the gap. They are the L13 half difference and the L4 gradient and half difference. At the small size, the size of the shift is also close to the prediction. To raise, the readout gradient gives 0.028–0.137 measured against 0.029–0.130 predicted. At the full size, the sign agrees in 60 of 70 cases, and the size is often far from the prediction. On GPT-2 the mass-mean direction raises the readout by 2.05, against 0.15 predicted. So the full size is outside the range where the readout is linear in the edit, on GPT-2 most of all.

**The readout gradient moves the readout most, as it should.** At the full size it raises the readout by 0.70–2.20, and lowers it by 0.90–2.09. The mass-mean direction raises it by 0.19–2.05 and lowers it by 0.46–1.11. The readout gradient costs more KL (0.61–3.85 nats against 0.28–5.86). It also terminates less: projected out, it leaves 0.36–0.77 of the gap, where the mass-mean direction leaves 0.08–0.72.

**For the next token, the first-order prediction does not hold on the held-out source.** At the small size, the prediction gives the sign of the positives' change in 48 of 70 cases. Where it predicts a rise, the next token rises in only 18 of 35 cases. Where it predicts a drop, it drops in 30 of 35, but at the full size almost every edit lowers it. On the gradient itself, the prediction to raise is 0.044–0.276 nats at the small size. The measured change is −0.041 to 0.073. Only L17/N1420+ comes near. There, the raise is 0.133 predicted and 0.073 measured, and the lower is −0.133 predicted and −0.133 measured. At the full size, every edit lowers the positives' next token. That includes the gradient, which lowers it by 0.37–2.36 nats when added and by 0.64–3.23 when subtracted.

On the training tokens, the gradient gives the right prediction. We took 30 of GPT-2's Pile training windows. A step of size 2.8 along their own gradient raised the positives' next token by 0.244 nats. The prediction was 0.276. At sizes 0.01 to 0.5 the measured change was within 1.5% of the prediction. So the next-token gradient of the Pile tokens does not carry to FineWeb-Edu. A concept's next token differs between the two sources more than the concept's readout does.

**The controls.** The reversed gradient changes the sign of every first-order prediction. At the small size, the measured readout shift changes sign with it in 9 of 10 cases. The exception is the lower shift on L4/N3208+, where both shifts are below 0.003. At the full size, the sign does not change on GPT-2: the gradient and the reversed gradient both raise the readout (0.37 and 0.36). That is a second sign that the full size is outside the linear range there. The half difference has a cosine of −0.38 to 0.10 to the gradient. Its readout shifts are −0.12 to 1.07 at the full size, at a KL of 0.41–4.11. On Qwen its KL (0.41–0.89) is about that of the gradient (0.45–1.69). On average it is 2.5 times the KL of an isotropic direction (0.15–0.28). This agrees with the paper: a direction that comes from noise in a gradient does more damage than a random one of the same norm.

## Caveats

- **The labels approximate the concepts.** The `thousands` rule marks every digit and comma of the numeral. L17/N1420+ claims only the non-final digits after a separator and stays silent on a group's last digit. The `year` rule marks any number from 1500 to 2029, some of which are counts. A pole that matches its explanation exactly can still lose BA to a rule that is broader than the explanation. Both effects lower the pole's score, not the probes'. Rank is less affected by this than BA, because every neuron is measured against the same labels.
- **Thresholds transfer worse than rankings.** Every probe's AUROC is about 0.99–1.00, but the dense logistic probe's BA at its training threshold is 0.80–0.92 on two rows. Its scores shift between the Pile and FineWeb-Edu. That is why *neurons needed* is measured against the better of the two dense probes. It is also why the k-sparse curve of L17/N1420+ falls past k = 32.
- **One random-init seed.** Each floor comes from one draw of fresh weights (seed 0), with no interval over draws. On every Qwen row both floors are far below the trained arm at a 1% false-positive rate. So a second draw is unlikely to change the reading. It does not give the floors' spread (#15588).
- **One seed, one rule per concept, five records.** The intervals cover the held-out sample only. They do not cover another training seed, another rule or another corpus. The numbers support the qualitative reading above, not small differences between rows.
- **A percentile bootstrap fails at 0 and 1.** When every resample gives the same value, as recall 1.00 on the thin GPT-2 row, the interval has no width. Read such an interval with the count of positives beside it.
- **Correlational, except *Steering and projection* and *Gradient direction*.** A probe finds information that is linearly present, whether or not the model uses it. *Steering and projection* tests the directions causally, against a linear readout at the last block and against the text's own next token. The next token is a broad measure: it counts every way that an edit changes the next token, not only through the concept. The other causal counterpart is issue #3229 (a DAS direction compared with the pole by interchange intervention).
- **One size for every direction.** The steering size is the norm of the class-mean difference, the same for every direction. Raise and lower shifts above 1 (GPT-2) mean that this size overshoots on that row. The small size (*Gradient direction*) is 0.1 of it, for the named directions only. At this size the covariance-matched control often does more damage (KL) than the direction it is compared with. A control matched on damage, not on size, would compare the pole's write at equal KL. The covariance is that of the training tokens, with their mix of positives and negatives, so it holds a little of the concept. The control's cosine to the mass-mean direction is −0.34 to 0.30.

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
# The floor with the trained embedding (#9025): add --keep-embedding.
uv run open-interpretability probe-compare --record wiki/experiments/Qwen--Qwen2.5-0.5B/L6/N4837-positive/20261028T140732Z.json \
  --train $E/feminine.pile.jsonl --test $E/feminine.fineweb.jsonl --concept "<the rule>" --random-init 0 --keep-embedding \
  --out $E/qwen-L6-N4837.keep-embedding.report.json
# … likewise for the other four records, then:
uv run python scripts/probe_comparison.py report $E/*.report.json --out docs/analyses/probe-comparison.jsonl
```

The records used are Qwen L17/N1420+ `20261023T061522Z`, L4/N3208+ `20261029T043016Z`, L13/N3326− `20261027T001745Z`, L6/N4837+ `20261028T140732Z` and GPT-2 L0/N1923+ `20261027T201500Z`. Each run takes a few minutes on Apple's GPU, or about 12 minutes with `--intervene`. With `--intervene`, a run also steers 10 isotropic and 10 covariance-matched random directions (`--random-directions`), and takes 20–35 minutes on an RTX 4070 Ti. The gradient directions and the small size (#10008) make it 40–50 minutes on a busy machine with that GPU.
