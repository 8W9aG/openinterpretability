# A VERIFIED pole as a trigger: false fires against a linear probe of the same concept

*Weight-Space Micromachines* (`docs/literature/weight-space-micromachines.md`) attaches small networks, called implants, to a frozen model. An implant adds exactly zero until its trigger fires. So it can interfere with its host only when its trigger fires wrongly. The post's topic blocker uses a linear probe as its trigger, and that probe fires on 23.0% of MMLU. A VERIFIED pole is a trigger whose explanation passed hard negatives. This page asks whether such a pole is a more precise trigger than a linear probe of the same concept (#7356). No implant is built: the trigger's precision is the question.

The rows are in `trigger-precision.jsonl`, one per pole, written by `scripts/trigger_precision.py`. It is reported, not gated.

## Method

**Poles and labels.** The four VERIFIED Qwen2.5-0.5B poles of `probe-comparison.md`, with that page's regular-expression labels. A rule marks a token positive from its characters only, so no label depends on the model.

| Pole | Concept (rule) | Record |
| --- | --- | --- |
| L6/N4837+ | `feminine` | `20261028T140732Z` |
| L4/N3208+ | `year` | `20261029T043016Z` |
| L13/N3326− | `year` | `20261027T001745Z` |
| L17/N1420+ | `thousands` | `20261023T061522Z` |

GPT-2 L0/N1923+ is left out. It is from another model, and its test source holds only 15 positive tokens.

**Probes.** The logistic and mass-mean probes of `probe-compare`, on the layer's MLP hidden units and on the residual stream after the layer (`harness.scoring.probing.fit_probes`). They are fitted on the registry's Pile corpus (`corpus.jsonl`): at most 2,000 positive and 8,000 negative tokens, seed 0.

**Test tokens.** Every token of 500 FineWeb-Edu documents (`corpus --dataset fineweb-edu --seed 0`), cut into 128-token windows, except each window's first token. That is 242,111 tokens, not a sample, so a false-fire rate of 0.002% is still 5 tokens. Each trigger gives one score per token: the pole's strength, or the probe's output.

**Matched recall.** At each operating point, the pole has a cut. Each probe's cut is set so that its recall on the test positives equals the pole's recall. The points are:

- *line*: the pole at the protocol's line, 0.25 × its recorded scale. This is the trigger that the review read.
- *recall 0.5* and *recall 0.8*: the pole's cut that reaches that recall on the test positives. A point where that cut is 0 or less is *unreachable*: the pole reaches the recall only by firing on every token.

The *false-fire rate* is the share of the rule's negative tokens on which the trigger fires. Its 95% interval comes from 1,000 bootstrap resamples of the test documents, with the cuts held fixed.

**The review's prompts.** Each record's hard negatives (45 in all) and positive holdouts (23) are run with the same cuts. A prompt fires when the trigger fires on any token but its first. Each count has a 95% Wilson interval. As a check, we read the pole's peak on each hard negative on every token, as the review reads it. It matches the recorded activation to within 0.03 (MPS against the review's device).

## Results

False-fire rate on held-out FineWeb-Edu tokens, in percent, with its 95% interval. In each row, the recall is the pole's:

| Pole | Point (recall) | Pole | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- | --- | --- |
| L6/N4837+ | line (0.56) | 0.454 [0.375, 0.537] | 0.002 [0.000, 0.005] | 0.011 [0.006, 0.017] | 0.006 [0.003, 0.009] | 0.007 [0.004, 0.011] |
|  | 0.5 | 0.390 [0.320, 0.468] | 0.002 [0.000, 0.004] | 0.009 [0.005, 0.015] | 0.005 [0.002, 0.008] | 0.006 [0.003, 0.010] |
|  | 0.8 | 5.72 [5.51, 5.96] | 0.005 [0.003, 0.009] | 0.059 [0.042, 0.079] | 0.010 [0.005, 0.015] | 0.012 [0.007, 0.017] |
| L4/N3208+ | line (0.32) | 0.715 [0.563, 0.877] | 0.009 [0.005, 0.014] | 0.003 [0.001, 0.006] | 0.012 [0.007, 0.017] | 0.017 [0.012, 0.024] |
|  | 0.5 | 9.39 [9.04, 9.73] | 0.021 [0.012, 0.030] | 0.018 [0.011, 0.025] | 0.025 [0.015, 0.036] | 0.030 [0.022, 0.040] |
|  | 0.8 | unreachable | 0.065 [0.047, 0.084] | 0.112 [0.089, 0.138] | 0.075 [0.051, 0.102] | 0.151 [0.123, 0.181] |
| L13/N3326− | line (0.19) | 0.071 [0.054, 0.090] | 0.003 [0.001, 0.005] | 0.026 [0.014, 0.040] | 0.007 [0.003, 0.011] | 0.005 [0.002, 0.008] |
|  | 0.5 | 0.906 [0.791, 1.018] | 0.025 [0.014, 0.037] | 0.170 [0.130, 0.218] | 0.024 [0.014, 0.035] | 0.044 [0.029, 0.065] |
|  | 0.8 | 27.5 [26.9, 28.1] | 0.087 [0.052, 0.130] | 0.831 [0.717, 0.954] | 0.076 [0.050, 0.103] | 0.832 [0.718, 0.953] |
| L17/N1420+ | line (0.12) | 0.195 [0.160, 0.231] | 0.002 [0.000, 0.007] | 0.004 [0.001, 0.008] | 0.002 [0.000, 0.005] | 0.004 [0.002, 0.006] |
|  | 0.5 | 12.5 [12.1, 12.9] | 0.049 [0.032, 0.071] | 0.049 [0.032, 0.071] | 0.046 [0.029, 0.067] | 0.078 [0.056, 0.103] |
|  | 0.8 | unreachable | 0.253 [0.201, 0.312] | 0.551 [0.451, 0.663] | 0.234 [0.187, 0.286] | 0.695 [0.586, 0.815] |

The review's prompts that fire, pooled over the four poles:

| Point | Prompts | Pole | Hidden, logistic | Hidden, mass-mean | Residual, logistic | Residual, mass-mean |
| --- | --- | --- | --- | --- | --- | --- |
| line | hard negatives (45) | 4 [0.04, 0.21] | 1 [0.00, 0.12] | 0 [0.00, 0.08] | 0 [0.00, 0.08] | 0 [0.00, 0.08] |
| line | positive holdouts (23) | 17 [0.54, 0.87] | 5 [0.10, 0.42] | 3 [0.05, 0.32] | 4 [0.07, 0.37] | 3 [0.05, 0.32] |
| recall 0.5 | hard negatives (45) | 22 [0.35, 0.63] | 3 [0.02, 0.18] | 2 [0.01, 0.15] | 4 [0.04, 0.21] | 2 [0.01, 0.15] |
| recall 0.5 | positive holdouts (23) | 23 [0.86, 1.00] | 8 [0.19, 0.55] | 7 [0.16, 0.51] | 8 [0.19, 0.55] | 8 [0.19, 0.55] |

The per-pole counts are in `trigger-precision.jsonl`. At the line, the pole's 4 hard-negative fires are L4/N3208+'s 2 and L17/N1420+'s 2: the review's recorded failures, which its tolerance allowed.

**On held-out text, every probe is the more precise trigger, on every pole.** At the line, the pole fires falsely on 0.07–0.72% of the negative tokens. At the same recall, the probes fire on 0.002–0.026%. That is about 3 to 240 times fewer, and on every pole each probe's interval lies below the pole's. At recall 0.5 the gap grows: 0.39–12.5% for the pole, 0.002–0.17% for the probes. A recall of 0.8 is out of reach for two poles, and costs the other two 5.7% and 27.5%. The probes reach it at 0.005–0.83%. The poles' rates at the line agree with `probe-comparison.md`'s sampled ones (0.0005–0.008 there, on 8,000 sampled negatives).

**On the hard negatives, the probes fire no more than the pole.** At the line, the pole fires on 4 of 45, and the best probes on 0. The intervals overlap, so 45 prompts cannot show that the probes are better here. They do show that they are not worse. At recall 0.5 the pole fires on 22 of 45, the probes on 2–4. The hard negatives were written to break the pole's explanation, not the probe. Still, 8 of the 24 `year` hard negatives contain a token that the rule marks positive, such as a count written like a year. The probes, trained on that rule, could fire on them fairly, and at the line they do not.

**But at matched recall the probes miss the review's own positives.** At the line, the pole fires on 17 of the 23 positive holdouts, and each probe on 3–5. The holdouts were written for the pole's explanation, which is narrower than the rule. L17/N1420+ claims only a numeral's non-final digits, and L4/N3208+ an early digit of a year. On the corpus, the pole's recall against the rule is low at its line (0.12–0.56), so the probes' cuts are high. Such a cut keeps only the probe's surest positives. Those are the rule's central cases, not the explanation's. So the two triggers are precise about different concepts. The probe is the more precise trigger for the rule's concept. The pole is a trigger for its explanation's concept, which no rule here marks.

## Reading

For an implant, a VERIFIED pole is the worse trigger of a concept that a regular expression can state. At the recall that the review accepts, it fires wrongly on 1 token in 140 to 1 in 1,400 of held-out text. The layer's linear probes fire wrongly on 1 in 4,000 to 1 in 50,000. This agrees with `probe-comparison.md`: no verified Qwen pole is its layer's whole representation of its concept, and dense probes separate the concept almost perfectly (AUROC ≥ 0.99). Passing hard negatives tests a pole's explanation against chosen texts. It does not make the pole a precise detector of running text. The pole's false-fire rate on held-out text is a separate number, and the review does not measure it.

The pole keeps one advantage: its own explanation. Where an implant needs the narrow concept that the pole's explanation states, a probe for a broader rule is not a substitute. A fair contest there needs labels for the explanation itself, not for a rule (*Caveats*).

## Caveats

- **The labels are rules, not explanations.** Each rule approximates the pole's concept, and every explanation here is narrower than its rule. This lowers the pole's recall on the corpus, and the matched recall with it. A probe fitted to labels of the explanation is the next comparison.
- **We fit the probes to the labels, but not the pole.** A probe is trained on the rule's own labels, on another source. The pole learned its concept in training, and the review checked it against an explanation. So the contest on the rule's labels favours the probe.
- **The hard negatives are few, and were written against the pole.** 45 prompts give intervals 0.08 to 0.2 wide. The prompts test the pole's explanation, and none were written to break a probe.
- **One model, four poles, one seed.** The intervals cover the test documents only. They don't cover another training seed, another corpus or another model.
- **Token level, not document level.** The post's 23.0% counts MMLU questions on which its trigger fired. A per-token rate of 0.5% fires on most documents of a few hundred tokens. So the poles' document-level rate would be far higher than their token rate.

## Reproduce

```bash
E=exchange/probe-comparison
uv run open-interpretability corpus --dataset fineweb-edu --docs 500 --seed 0 --out $E/fineweb-edu.jsonl
for c in thousands year feminine; do
  uv run python scripts/probe_comparison.py labels --concept $c --corpus corpus.jsonl --out $E/$c.pile.jsonl
  uv run python scripts/probe_comparison.py labels --concept $c --corpus $E/fineweb-edu.jsonl --out $E/$c.fineweb.jsonl
done
R=wiki/experiments/Qwen--Qwen2.5-0.5B
O=$(mktemp -d)  # one report per pole; the JSONL below holds them all
uv run python scripts/trigger_precision.py run --device mps \
  --record $R/L6/N4837-positive/20261028T140732Z.json \
  --train $E/feminine.pile.jsonl --test $E/feminine.fineweb.jsonl \
  --out "$O/qwen-L6-N4837.json"
# … likewise L4/N3208-positive (year), L13/N3326-negative (year), L17/N1420-positive (thousands)
uv run python scripts/trigger_precision.py report "$O"/*.json \
  --out docs/analyses/trigger-precision.jsonl
```

Each run takes about one minute on Apple's GPU. Run on 2026-12-20.
