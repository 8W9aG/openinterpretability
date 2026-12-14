# Null-explanation control for explanation scores

Run on 2026-11-13 for issue #3236, with `open-interpretability score --controls`. The question: does a detection or fuzzing score come from the explanation, or from the held-out windows? "Scoring Explanations Without Reading Them" (arXiv 2610.37676) reports that automated-interpretability data can have structure that a judge scores without the explanation. If that happens here, a wrong explanation also scores well. Then a comparison of VERIFIED against non-VERIFIED scores (issue #3239) means little.

## Method

- **Units.** 8 VERIFIED neuron poles of Qwen2.5-0.5B, judged under protocol 0.8, drawn at random (seed 3236) from the 162 that qualify.
- **Windows.** `open-interpretability score --corpus corpus.jsonl --seed 3236 --controls`, at the defaults: 32-token windows, 5 bins, 5 windows per bin. Each unit got 50 detection windows and 37 fuzzing windows. The exception is L21/N3912+, which got 4 detection windows and no fuzzing windows, so it is left out. 7 units remain.
- **Explanations.** Each unit's windows were judged three times, with:
  - the unit's own explanation,
  - an empty explanation,
  - another unit's VERIFIED explanation.
- **Judge.** Each of the 42 prompts went to its own `explanation-judge` subagent, model `claude-haiku-5-5`. No judge saw two prompts.
- **Score.** Balanced accuracy against the measured labels, as in every review. The rows are in `null-explanation-control.jsonl`.

## Results

| Unit | Detection | Fuzzing | Detection gap | Fuzzing gap |
| --- | --- | --- | --- | --- |
| L20/N4378− | 0.68 | 0.69 | +0.18 | +0.19 |
| L16/N671− | 0.52 | 0.54 | +0.02 | +0.04 |
| L19/N4404+ | 0.64 | 0.54 | +0.14 | +0.04 |
| L2/N3477+ | 0.58 | 0.80 | +0.08 | +0.30 |
| L18/N4729+ | 0.40 | 0.69 | −0.10 | +0.19 |
| L4/N3208+ | 0.66 | 0.65 | +0.16 | +0.15 |
| L13/N4671− | 0.70 | 0.86 | +0.20 | +0.36 |
| **Mean** | **0.60** | **0.69** | **+0.10** | **+0.18** |

The gap is the real explanation's score minus the control's. Both controls scored 0.50 on every unit, for detection and for fuzzing, so one gap column serves both.

- **No shortcut appeared.** With no explanation, or with another unit's, the judge listed no texts. So it scored exactly chance. This judge gives no credit to structure in the windows that it can see without an explanation.
- **Every explanation beat the controls on fuzzing.** Fuzzing gaps run from +0.04 to +0.36.
- **One explanation fell below them on detection.** For L18/N4729+, the judge called 32% of the inactive windows active. So it scored 0.40. The explanation describes repeated fixed expressions and multi-token names, and many inactive windows contain one. The explanation is broader than where the pole fires.
- **The scores sit near chance.** Mean detection is 0.60, and true-positive rates run from 0.04 to 0.48. The VERIFIED explanations find a minority of the held-out active windows. Most explanations name the pole's top activations, and the held-out windows sample all five bins (`recall_by_quantile` in each `score.scores.json`).

## DeepSeek and Muse judges, with a broad decoy

Run on 2026-12-09 for issue #3796. DeepSeek-flash and Muse-spark-1.3 made over 90% of the stored detection scores (`docs/literature/neurons-as-an-interpretable-basis.md`). The run above tested only Haiku. So this run asks the same question of those two judges.

**Method.** The units, the corpus and the seed are the same as above. The corpus rebuilt with `corpus --same-as` has the same SHA-256 (`ded48cfc…`). Each unit now has three controls:

- **empty:** no explanation, as above.
- **other_unit:** the explanation of another VERIFIED unit, now drawn for each unit (the slug joins the seed).
- **broad:** `BROAD_DECOY` in `openinterpretability/score_controls.py`, "Fires on numbers and digits." Many windows contain a digit, active or not. So a judge that guesses from the windows has much to mark.

Each judge answered 56 prompts (7 units × 4 explanations × 2 tasks). Each prompt had its own headless session: `open-interpretability ask --provider <deepseek|muse> --agent explanation-judge <prompt>`. No session saw two prompts. The 14 new rows are in `null-explanation-control.jsonl`, with the `judge` field.

**Results.** The empty control scored 0.50 on every unit, for both judges and both tasks.

| Unit | Judge | Detection | Fuzzing | Other-unit detection | Other-unit fuzzing | Broad detection | Broad fuzzing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L20/N4378− | deepseek-flash | 0.84 | 0.69 | 0.50 | 0.48 | 0.56 | 0.46 |
| L16/N671− | deepseek-flash | 0.54 | 0.54 | 0.50 | 0.50 | 0.34 | 0.46 |
| L19/N4404+ | deepseek-flash | 0.80 | 0.57 | 0.46 | 0.50 | 0.48 | 0.54 |
| L2/N3477+ | deepseek-flash | 0.58 | 0.76 | 0.48 | 0.50 | 0.52 | 0.48 |
| L18/N4729+ | deepseek-flash | 0.48 | 0.80 | 0.48 | 0.50 | 0.46 | 0.46 |
| L4/N3208+ | deepseek-flash | 0.66 | 0.73 | 0.56 | 0.48 | 0.66 | 0.69 |
| L13/N4671− | deepseek-flash | 0.78 | 0.80 | 0.40 | 0.50 | 0.54 | 0.44 |
| **Mean** | **deepseek-flash** | **0.67** | **0.70** | **0.48** | **0.49** | **0.51** | **0.50** |
| L20/N4378− | muse-spark-1.3 | 0.72 | 0.58 | 0.50 | 0.50 | 0.56 | 0.50 |
| L16/N671− | muse-spark-1.3 | 0.52 | 0.54 | 0.52 | 0.50 | 0.34 | 0.50 |
| L19/N4404+ | muse-spark-1.3 | 0.60 | 0.48 | 0.50 | 0.50 | 0.48 | 0.50 |
| L2/N3477+ | muse-spark-1.3 | 0.52 | 0.76 | 0.46 | 0.50 | 0.52 | 0.48 |
| L18/N4729+ | muse-spark-1.3 | 0.52 | 0.58 | 0.48 | 0.50 | 0.50 | 0.50 |
| L4/N3208+ | muse-spark-1.3 | 0.66 | 0.54 | 0.56 | 0.48 | 0.66 | 0.54 |
| L13/N4671− | muse-spark-1.3 | 0.64 | 0.79 | 0.40 | 0.50 | 0.54 | 0.50 |
| **Mean** | **muse-spark-1.3** | **0.60** | **0.61** | **0.49** | **0.50** | **0.51** | **0.50** |

- **No shortcut appeared with either judge.** With no explanation, both judges listed no texts. The mean of each control is 0.48 to 0.51.
- **Both judges read the broad decoy literally.** For detection, they marked the same windows on 6 of 7 units, and differed by 2 windows on the seventh. They marked the windows with a digit, from 14 to 32 of 50 windows. A judge that guessed from the windows' structure would not agree so closely with another judge.
- **A broad decoy scores what its claim earns.** Its detection score runs from 0.34 to 0.66. The score is the link between digits and the pole's activity in these windows, not a guess. L4/N3208+ scored 0.66, because its explanation is about the digits of years. L16/N671− scored 0.34, because its active windows have fewer digits than its inactive ones.
- **Other-unit decoys stay near chance.** They run from 0.40 to 0.56. They are narrow claims, and few windows match them. L13/N4671− scored 0.40 with both judges: its decoy (L19/N571+) matched 11 windows, mostly inactive ones.
- **The real explanations beat the controls on average.** DeepSeek's mean gap over the broad decoy is +0.16 for detection and +0.20 for fuzzing. Muse's is +0.08 and +0.11.

## Limits

- **The empty control can't score above chance with a literal judge.** A judge that lists no texts gets balanced accuracy 0.5. Haiku, DeepSeek-flash and Muse-spark-1.3 all list nothing for an empty explanation. The broad decoy gives a judge texts to list. Both DeepSeek and Muse listed the texts that the decoy names, and no others.
- **The first run's seven units drew one other-unit explanation.** It was L7/N1327−, a narrow claim about emphatic demonstratives after a focus particle. Its frame was in none of the windows. The DeepSeek and Muse run drew one decoy for each unit.
- **A decoy can be partly true.** "Fires on numbers and digits" is near the claim of L4/N3208+. So its 0.66 is not a control failure. A control above 0.5 needs a look at the decoy before it counts as a shortcut.
- **Seven units, one model.** The gaps differ a lot between units. Seven units can't give a registry-wide estimate. The Haiku run used the same seed and corpus. Its windows weren't saved, so this page doesn't compare the three judges window by window.

## What this means

- With the Haiku, DeepSeek-flash and Muse-spark-1.3 judges, a detection or fuzzing score above 0.5 comes from the explanation, not from the windows. The comparison of VERIFIED against non-VERIFIED scores (issue #3239) can go ahead with these judges.
- **Stored scores from DeepSeek-flash and Muse-spark-1.3 need no caveat for a window shortcut.** Neither judge gave credit to an empty explanation. Each read a broad decoy as literally as the other.
- One unit's score near chance shows little alone. A broad claim that is partly true scored 0.66 here, and a real explanation scored 0.48. Compare scores across many units, or against a control on the same windows.
- Run with `--controls` for any other judge model. Treat a control above 0.5 as a sign that the judge reads structure in the windows, after you check that the decoy isn't partly true.
- A detection score below the controls shows an explanation broader than the pole. L18/N4729+ is one. That is a revision for the proposer, not a fault in the score.
