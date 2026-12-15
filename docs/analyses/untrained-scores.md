# Explanation scores on trained and random-init GPT-2

Issue #5758. Heap et al. find that detection and fuzzing scores of SAE latents are about the same on trained and on randomly initialised Pythia models (`docs/literature/random-transformers-autointerp.md`). This note asks the same of the repo's scorer, `open-interpretability score`, on single neurons. It uses the 40 units of the first run of the untrained-model null (`docs/analyses/untrained-null.md`, #3202). These are 20 GPT-2 small positive poles. Each is on trained weights and on random-init weights (`from_config`, seed 0).

## Method

- **Units and explanations.** The 40 rows of `untrained-null.jsonl`. Each unit keeps the explanation that the study's proposer wrote for it. The units have opaque names (`u00`…`u39`), and the judge prompts name only GPT-2, so a judge was not told the arm.
- **Scans redone.** The study's unit directories are not kept. `scripts/untrained_scores.py emit` scans each unit again on its arm's weights, with the study's corpus, sample and window. It then draws the held-out windows with the default `score` sampling: 32-token windows, 5 activation quantiles × 5 windows, 4,000 candidate windows, window seed 5758.
- **Judges.** 80 `explanation-judge` subagents (Claude Haiku 5.5), one for each detection or fuzzing prompt. No judge saw both prompts of a unit. Recorded as `external/claude-haiku-5-5`.
- **Scoring.** `scripts/untrained_scores.py collect` scores each task with the package's two-step path. It measures the windows again on the unit's own arm. The embedding score uses `all-MiniLM-L6-v2`.
- **Separation.** For each score, the AUROC of trained over untrained (Mann–Whitney), with a percentile bootstrap 95% interval (2,000 resamples, each arm resampled on its own). An AUROC of 0.5 means that the score does not separate the arms.

The rows are in [`untrained-scores.jsonl`](untrained-scores.jsonl), and the summary in [`untrained-scores.json`](untrained-scores.json).

## Results

| Score | Trained mean (median) | Random mean (median) | AUROC trained > random (95% CI) |
| --- | --- | --- | --- |
| Detection balanced accuracy | 0.575 (0.53) | 0.529 (0.50) | 0.59 (0.40–0.76) |
| Fuzzing balanced accuracy | 0.605 (0.56) | 0.517 (0.50) | 0.77 (0.62–0.91) |
| Embedding AUROC | 0.553 (0.55) | 0.531 (0.54) | 0.54 (0.37–0.73) |
| Probe balanced accuracy (the study's) | 0.871 (0.89) | 0.625 (0.61) | 0.93 (0.84–0.995) |
| Verdict VERIFIED (1/0) | 9 of 20 | 2 of 20 | 0.68 (0.55–0.80) |

- **Detection and embedding don't separate the arms.** Both intervals include 0.5.
- **Fuzzing separates them a little.** Its interval is above 0.5, but both arms' scores are near chance. Exactly 0.5 is the score of 10 of the 20 random units and 5 of the 20 trained units.
- **The scores are low in both arms.** This is not Heap et al.'s pattern, where both arms score high. Here, on trained units, the judges marked few windows: mean detection true-positive rate 0.17, false-positive rate 0.02. On random units they marked more windows, but no better than chance: 0.33 against 0.27.
- **Random units are densely active.** Of the 4,000 candidate windows, a mean 65% reach the threshold on random units, against 20% on trained units. This alone separates the arms (AUROC 0.91 for more active windows on random units, 0.81–0.98). It is a property of the neuron, not of the explanation.
- **Position claims can't be judged.** Some explanations of random units (and of a few trained ones) depend on absolute token position. A judge sees only a 32-token excerpt with no offset, so most of those judges marked nothing or everything. Either answer gives 0.5.

## Answers

- **Does Heap et al.'s finding carry to single neurons with this scorer?** Partly. Detection and embedding scores don't tell a trained neuron from a random one. So a detection or embedding score alone doesn't show that GPT-2 learned what an explanation says. Fuzzing shows a weak gap. But the reason differs from the paper's: here the scores are near chance in both arms, not high in both.
- **Does the probe verdict separate the arms better than the scores do?** Yes. The study's probe balanced accuracy separates them with AUROC 0.93, against 0.54–0.77 for the three scores. The binary verdict gives 0.68, because it throws away the graded accuracy, but it passed 2 random units of 20 against 9 trained. The reviewer's hard negatives, not the held-out windows, are what the random units fail on (`untrained-null.md`).

## Limits

- **20 pairs, one seed, one model.** The intervals are wide. The 40 units of the second run (#3794) are not scored.
- **The scans were redone.** They use the study's settings, so they give the same top examples and peak up to GPU numerics. The held-out windows are new.
- **One judge model.** Haiku judges are strict on long, token-level explanations. Their low true-positive rate on trained units holds the trained scores down. A stronger judge may raise the trained arm and change the gap.
- **The judge answers aren't published yet.** The tasks, answers and per-unit score files are in a local work directory. #11068 holds publishing them on the exchange dataset. The committed rows hold the scores only.
- **The explanations were written for the probe protocol.** They are long and give token-level conditions and activation fractions. Explanations written for a judge may score higher in both arms.

## What this means

- **Don't read a registry score as evidence that a model learned a feature.** On GPT-2 small, a random neuron gets about the same detection and embedding score as a trained one.
- **The probe protocol is the stronger test.** Keep the scores as reported numbers, not gates (`docs/PROTOCOL.md` §4).
