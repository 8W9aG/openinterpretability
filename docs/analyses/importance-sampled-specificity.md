# Importance-sampled inactive windows for detection

Run on 2026-12-17 for issue #3595, with `open-interpretability score --importance-sample`. "Beyond Top Activations" (arXiv 2506.07985, [page](../literature/beyond-top-activations.md)) draws inactive windows by their likeness to the explanation. The question: does detection then meet more false positives? And does the weighted specificity agree with the specificity of a uniform draw?

## Method

- **Units.** The 7 VERIFIED Qwen2.5-0.5B poles of [`null-explanation-control.md`](null-explanation-control.md), with the same records.
- **Corpus.** `open-interpretability corpus --same-as` on the L20/N4378− record. Its SHA-256 is `ded48cfc…`, the same as that page's corpus.
- **Two draws for each unit.** `open-interpretability score --corpus corpus.jsonl --seed 3236 --emit-task`, once as it is (uniform), and once with `--importance-sample`. Each draw has 50 detection windows: 25 active and 25 inactive. The active windows are drawn before the inactive ones, so the two draws have the same active windows.
- **The importance draw.** Each inactive candidate gets the cosine between the explanation and its text, from `all-MiniLM-L6-v2`. The proposal is q = 0.8·softmax(cosine / 0.1) + 0.2·uniform, and each drawn window keeps its weight u/q (`importance_draw` in `openinterpretability/harness/scoring/explanation_scores.py`). The weighted specificity is 1 − Σ w·judged / Σ w over the inactive windows.
- **Judge.** Each of the 14 detection prompts went to its own `explanation-judge` subagent, model `claude-haiku-5-5`. No judge saw two prompts. The fuzzing prompts were not judged. Each task got an empty fuzzing answer before `score --task`, so this page has no fuzzing number.
- **Rows.** One row for each unit in [`importance-sampled-specificity.jsonl`](importance-sampled-specificity.jsonl).

## Results

| Unit | Uniform: false positives / 25 | Uniform specificity | Importance: false positives / 25 | Importance specificity | Weighted specificity |
| --- | --- | --- | --- | --- | --- |
| L13/N4671− | 1 | 0.96 | 3 | 0.88 | 0.96 |
| L16/N671− | 0 | 1.00 | 0 | 1.00 | 1.00 |
| L18/N4729+ | 3 | 0.88 | 2 | 0.92 | 0.91 |
| L19/N4404+ | 2 | 0.92 | 0 | 1.00 | 1.00 |
| L20/N4378− | 0 | 1.00 | 0 | 1.00 | 1.00 |
| L2/N3477+ | 1 | 0.96 | 0 | 1.00 | 1.00 |
| L4/N3208+ | 1 | 0.96 | 1 | 0.96 | 0.95 |
| **All** | **8 / 175** | **0.95** | **6 / 175** | **0.97** | **0.97** |

- **The importance draw found no more false positives.** It found 6 in 175 inactive windows, and the uniform draw found 8. The difference is within the noise of so few counts.
- **This proxy hardly moves the draw away from uniform.** The weights run from 0.13 to 3.4. The effective sample size, (Σw)² / Σw², is 18 to 22 of 25 for each unit. A uniform draw has 25. So about three quarters of the draw's information is that of a uniform draw. Sentence-encoder cosines of a one-paragraph explanation and a 32-token window differ little between related and unrelated text, so softmax(cosine / 0.1) is nearly flat.
- **The weighted and uniform specificities agree.** They differ by at most 0.08 for each unit, and the means are 0.97 and 0.95. With so few false positives, this agreement says little about the estimator.
- **The judge adds noise of its own.** The two draws have the same active windows, but the judges' true-positive rates differ by up to 0.16 (L13/N4671−: 0.28 and 0.12). One window can change between two judges' answers.

## What this means

- **`--importance-sample` stays opt-in.** With this proxy, it costs one encoder pass over about 3,800 windows and gives no gain here. The default draw does not change.
- **A sharper proxy is the next test.** The paper's concept scorer is a classifier, not a cosine. A lower temperature, or a proxy from the explanation's trigger tokens, would put more of the draw on windows that share the explanation's words. Issue #14104 holds that test.

## Limits

- **Seven units, one model, one judge.** The units have few false positives in either draw, so a gain of a few windows can't show.
- **One seed.** Each arm is one draw of 25 inactive windows.
- **Approximate weights.** The draw is without replacement, and each weight is that of the first draw. With 25 of about 3,800 candidates, the error is small.

## Reproduce

```bash
open-interpretability corpus --same-as wiki/experiments/Qwen--Qwen2.5-0.5B/L20/N4378-negative/20261102T015604Z.json --out corpus.jsonl
# for each unit's record, and for each arm (no flag, or --importance-sample):
open-interpretability score --audit-file <record>.json --corpus corpus.jsonl --seed 3236 \
  [--importance-sample] --emit-task <unit>/<arm>/score.task.json
# answer <unit>/<arm>/score.detection.prompt.md with one explanation-judge subagent,
# write {"correct": []} to score.fuzzing.json, then:
open-interpretability score --task <unit>/<arm>/score.task.json \
  --judge-model external/claude-haiku-5-5 --embedding-model ""
```
