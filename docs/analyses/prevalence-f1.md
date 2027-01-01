# Precision and F1 of explanations at natural prevalence

Run on 2026-12-19 for issue #14537, with `scripts/prevalence_f1.py`. One row per score is in `prevalence-f1.jsonl`, and the summaries are in `prevalence-f1.json`. Reported, not gated. The script runs no model and calls no judge: it reads the stored detection scores.

## The question

`open-interpretability score` draws detection windows half active by construction (`sample_heldout`, `openinterpretability/harness/scoring/explanation_scores.py`). So its detection score is a balanced score. Singh (2026, [`docs/literature/executable-annotations.md`](../literature/executable-annotations.md)) found that LLM descriptions of SAE features with balanced accuracy 0.70–0.85 have F1 0.01–0.05 at each feature's natural prevalence. The false-positive rate is the cause: about 0.07–0.10, against a prevalence near 1e-3. This page asks the same question of the registry's stored scores.

## Method

For each neuron-pole record with a detection score, the script takes the judge's answers on the detection windows. A record with no detection score of its own takes its backfilled score (`scripts/score_backfill.py`), as `scripts/verified_vs_detection.py` does. From the answers it takes the recall (TPR) on the active windows and the false-positive rate (FPR) on the inactive windows. Then it applies the paper's Eq. 8:

precision = TPR·π / (TPR·π + FPR·(1 − π)), and F1 = 2·precision·TPR / (precision + TPR).

The 95% interval of the F1 comes from the Wilson intervals on the TPR and the FPR. The F1 rises with the TPR and falls with the FPR. So the lower end is the F1 at the low TPR and the high FPR. The upper end is the F1 at the high TPR and the low FPR. The floor is "always active", whose F1 is 2π/(1 + π).

**The prevalence.** The rates are per 32-token window, so π must be per window too. The script uses the score's own *window prevalence*, `active_windows / candidate_windows`. That is the share of its measured held-out windows that reach the score's threshold. The candidates are up to 4,000 windows in a uniform shuffle. The judge classifies exactly these windows. This π is a little low, because documents that hold a top example are left out. The scan's `active_share` at 0.25×max is per token, the paper's unit. A per-token π with per-window rates mixes two units. So the token F1 below is a comparison with the paper only, not a result. A conversion of the token share to a window share, 1 − (1 − p)^32, assumes independent tokens. Activations cluster, so the script does not convert.

No score used an importance draw of its inactive windows (#3595), so every FPR is the plain one. The script would use 1 − `weighted_specificity` for such a score. 395 scores have no F1 and are left out: no held-out window was active, or the judge answered no window of one label.

## Results

8,756 scores from 4,699 units. Each score has 25 active and 25 inactive detection windows (median). The values are the quartiles (25%, median, 75%).

| | Scores | Balanced accuracy | Window π | Precision | F1 | F1 of "always active" | F1 above "always active" | Same, lower end of the interval | F1 at token π (comparison) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 8,756 | 0.50, 0.56, 0.64 | 0.09, 0.31, 0.55 | 0.25, 0.52, 0.90 | 0.21, 0.44, 0.67 | 0.17, 0.47, 0.71 | 45% | 9% | 0.024, 0.064, 0.18 |
| Newest per unit | 4,699 | 0.50, 0.56, 0.66 | 0.05, 0.23, 0.49 | 0.22, 0.51, 0.97 | 0.18, 0.40, 0.64 | 0.10, 0.38, 0.65 | 50% | 11% | 0.022, 0.065, 0.20 |
| VERIFIED | 2,411 | 0.52, 0.58, 0.68 | 0.04, 0.18, 0.39 | 0.23, 0.48, 0.99 | 0.21, 0.40, 0.60 | 0.08, 0.30, 0.56 | 58% | 15% | 0.022, 0.061, 0.20 |
| NEEDS_REVISION | 4,807 | 0.50, 0.55, 0.62 | 0.15, 0.35, 0.56 | 0.28, 0.53, 0.85 | 0.25, 0.46, 0.67 | 0.26, 0.51, 0.72 | 41% | 7% | 0.027, 0.064, 0.15 |
| REJECTED | 1,538 | 0.50, 0.54, 0.62 | 0.08, 0.40, 0.79 | 0.15, 0.55, 0.95 | 0.14, 0.45, 0.74 | 0.14, 0.58, 0.88 | 36% | 4% | 0.015, 0.073, 0.22 |

By model, all verdicts, then VERIFIED only (medians):

| Model | Scores | Window π | F1 | F1 of "always active" | F1 above "always active" | VERIFIED scores | VERIFIED F1 | VERIFIED F1 above "always active" |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EleutherAI/pythia-70m | 5,089 | 0.43 | 0.53 | 0.61 | 34% | 1,269 | 0.48 | 46% |
| openai-community/gpt2 | 1,218 | 0.22 | 0.37 | 0.36 | 47% | 320 | 0.39 | 59% |
| stanford-crfm/arwen-gpt2-medium-x21 | 52 | 0.14 | 0.39 | 0.24 | 83% | 30 | 0.40 | 90% |
| Qwen/Qwen2.5-0.5B | 1,796 | 0.037 | 0.21 | 0.071 | 63% | 622 | 0.22 | 76% |
| Qwen/Qwen2.5-1.5B | 524 | 0.012 | 0.18 | 0.024 | 74% | 137 | 0.33 | 82% |
| Qwen/Qwen2.5-3B | 77 | 0.012 | 0.16 | 0.024 | 70% | 33 | 0.11 | 73% |

By depth, each model's layers in thirds (medians):

| Depth | Scores | Window π | F1 | F1 of "always active" | F1 above "always active" |
| --- | --- | --- | --- | --- | --- |
| Early | 3,071 | 0.33 | 0.44 | 0.50 | 40% |
| Middle | 2,597 | 0.28 | 0.43 | 0.43 | 47% |
| Late | 3,088 | 0.29 | 0.44 | 0.45 | 49% |

## Reading

- **At the window level, our poles are not rare.** The median window π is 0.31, against the paper's per-token 4e-4. Our "active" line is 0.25×max on a dense activation, and a 32-token window is active when any of its tokens is. So the paper's collapse from balanced accuracy 0.8 to F1 0.03 does not happen here: the median F1 is 0.44.
- **But half the scores do not beat "always active".** The median F1 (0.44) is a little below that of a judge that answers yes to every window (0.47). The median F1 lift over that judge is 0.00. Only 45% of the scores are above that floor, and only 9% are above it at the lower end of their interval. 16% are below it at the upper end. This is the main finding. A balanced accuracy near 0.56 on half-active windows is close to a judge that answers yes for most windows. At a high π, that judge already scores well.
- **VERIFIED explanations are better, and the gain is in the rarer poles.** VERIFIED scores beat the floor 58% of the time, the others 36–41%. The Qwen models have window π of 0.01–0.04. There, the median F1 is 0.16–0.21 against a floor of 0.02–0.07, and 63–74% of the scores beat it (VERIFIED: 0.11–0.33, and 73–82%). Pythia-70m poles are broad (π 0.43), and only 34% beat the floor.
- **At a per-token π, the numbers come near the paper's.** With the per-token π (median 0.015), the median F1 is 0.064. That is a lower reference only, because the rates are per window.
- **Twenty-five inactive windows cannot measure a small FPR.** 22% of the scores have an FPR of 0, so their point precision is 1. The upper end of a Wilson interval on 0 of 25 is 0.13. At π = 0.01 that bound alone limits precision to 0.07. The median width of the F1 interval is 0.31. So a per-record F1 at natural prevalence is too noisy to read for a rare pole. Over many records, as in the tables, it is informative.
- **Depth makes little difference.** Early layers beat the floor a little less often (40% against 47–49%), and their poles are a little broader.

## What this means for the scores

A prevalence-weighted F1 belongs next to the balanced scores, as a reported number with its floor, not as a gate. The balanced accuracy hides two things that this F1 shows. One is whether the explanation does better than "everything is active" at the pole's own density. The other is how the false positives scale when the pole is rare. Per record, the score would need many more inactive windows to resolve an FPR near π. The literature page and `docs/PROTOCOL.md` §5 (*Explanation scores*) say this. Any use in the decision rule would change it and need a `PROTOCOL_VERSION` bump (§6). That is the maintainer's question, which the literature page asks.
