# Jev flags on the reviewer's probe labels

Issue #9222. The reviewer labels each probe with what the hypothesis predicts. A wrong label can make a true hypothesis fail (#3592). The token check shows the reviewer its probes as the model's tokens, so it can fix such labels. That prompt is large (#9217). Jev (`openinterpretability/agents/jev.py`) can read the hypothesis and a probe's text and say if the hypothesis predicts that the unit fires. It reads no activation, so the reviewer stays isolated. This page asks two questions. Does Jev flag the labels that reviewers later fixed? How much smaller is the check prompt when only flagged probes are shown in full?

## Method

`scripts/label_flag_calibration.py` reads stored token-check rounds from the exchange folders of the loops on the maintainer's machine. A stored `review.check.prompt.md` lists the probes and labels that the reviewer was shown in its last check round. The `review.probes.json` next to it is the probe set after that round. A shown probe that is gone afterwards, or that has another label, is one that the reviewer fixed. Units where half or more of the probes changed wrote a new probe set, not fixes, and are left out.

For each shown probe, Jev gives the probability `p` that the hypothesis predicts "active" (`jev.predict_labels`, one call per unit). A probe is flagged when `p >= t` disagrees with the reviewer's label. A probe stays in full in the check prompt when Jev flags it or when its label can depend on a token split (`token_check.split_triggers`, #9217). The other probes are shown in short form (`token_check.short_line`). Sizes are of the probe listing in today's compact form. Blocks stored before #9217 are rebuilt in that form from their `tokens` line.

The numbers are in [`label-flags.json`](label-flags.json).

```bash
uv run python scripts/label_flag_calibration.py ../openinterpretability*/exchange exchange/p3565 \
    --cache logs/label-flags.jsonl --out docs/analyses/label-flags.json
```

## Results

161 units, 4,827 shown probes. In 39 units the reviewer fixed 89 probes after the check. The split rule already shows 2,837 probes (59%) in full, and 58 of the 89 fixed probes are among them.

As a score for "the reviewer will fix this label", Jev's disagreement has AUROC 0.61. That is close to its accuracy against true activations (0.62 to 0.65, `docs/analyses/experiment-throughput.md`).

| Threshold `t` | Flagged | Fixed probes flagged | Fixed probes in full (Jev or split) | Listing smaller by |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 45.1% | 60 of 89 (67%) | 81 of 89 (91%) | 4.5% |
| 0.3 | 35.3% | 49 of 89 (55%) | 77 of 89 (86%) | 8.8% |
| 0.4 | 28.6% | 31 of 89 (35%) | 69 of 89 (78%) | 11.8% |
| 0.5 | 23.9% | 24 of 89 (27%) | 66 of 89 (74%) | 14.1% |
| 0.6 | 20.3% | 15 of 89 (17%) | 60 of 89 (67%) | 16.0% |
| 0.7 | 18.4% | 18 of 89 (20%) | 61 of 89 (68%) | 16.7% |

## Decision

`LABEL_THRESHOLD = 0.2` in `jev.py`. It keeps the most fixed probes in full (91%), and it flags 67% of them, against 45% if the same share were flagged at random. A higher threshold makes the prompt smaller but puts more of the probes that a reviewer fixes into short form.

The size gain is small. The probe listing shrinks by 4.5%. The whole check prompt shrinks by 2.3% (99,550 of 4,363,661 characters over the 161 units). Most of that prompt is the hypothesis and the examples that it repeats from the review prompt. The main gain is the flag line itself. It points the reviewer at the labels that a second reading disputes. The split probes, which caused the #3592 failures, are always shown in full.

## Limits

- A fixed probe here is any probe that the reviewer changed after the check. Some changes were for length or for other reasons, not a wrong label.
- Only the last check round of each unit is stored. A round that fixed labels and was followed by a round with no change leaves no trace, so most fixes are missing from this sample.
- Jev's answers rank labels only. They never enter a gate, a verdict or a record. `review --check-probes` writes each round's flags and the counts of flagged and changed probes to `<name>.flags.json` next to the probes. That file is the place to measure the flags again on new runs.

## Skipping the check (#9225)

`review --check-probes` writes no check prompt when nothing in it asks for a change. Three things must hold. Jev answered and flags no label. No probe's label can depend on a token split. The probe lengths need no rebalance. A head's check (repeated token runs) and a tagged unit's check (parts of speech) always run. The command prints `Token check skipped`, removes a stale prompt, and records the skip and its reason as a round in `<name>.flags.json`. The no-driver runner (`experiment_run.py`) then asks the reviewer nothing. The check is a pipeline step, not a gate, so the decision rule is unchanged.

`scripts/token_check_skips.py` measures how often that can happen on the stored check prompts. A unit with a split probe always gets the check, whatever Jev says. So the units with no split probe are an upper bound on the skips, with no Jev call. The numbers are in [`token-check-skips.json`](token-check-skips.json).

```bash
uv run python scripts/token_check_skips.py ../openinterpretability*/exchange \
    --out docs/analyses/token-check-skips.json
```

| Measure | Value |
| --- | ---: |
| Stored check prompts (units) | 166 |
| Units where the reviewer changed probes after the check | 43 (143 probes) |
| Split probes per unit, median | 18 |
| Units with no split probe (the most that can skip) | 1 (0.6%) |
| Changed probes in those units | 0 |
| Time saved, at about 2 minutes per reviewer round | about 2 minutes over 166 units |

So the skip almost never fires. The split rule of #9217, not Jev, keeps the check. A median unit has 18 probes with a claimed token in a form whose split can change the label. The check changed a label in 26% of units (last round only, so this undercounts). A larger saving needs a narrower split rule, which is the #3592 safeguard. That is a separate change with its own measure.

## Narrowing the split rule (#9270)

We classified each occurrence that `token_check.split_triggers` marked on the 155 stored check prompts available on disk. Those prompts hold 4,648 probes and 149 changed probes across 46 units (96 changed probes across the 152 non-rewrite units).

| Split form | Probes | Units | Changed (152 non-rewrite) | Change rate |
| --- | ---: | ---: | ---: | ---: |
| Word trigger inside one longer word token (`' in'` in `' sinking'`) | 2,283 | 143 | 52 | 2.3% |
| Leading-space or case mismatch only, no split | 885 | 131 | 15 | 1.8% |
| Exact token before separate punctuation (`' May'` before `'.'`) | 176 | 71 | 2 | 1.1% |
| Exact punctuation before letters (`'-'` in `'well-known'`) | 156 | 41 | 4 | 2.6% |
| Word split right after trigger (`'May'` + `'day'`, `' March'` + `'ing'`) | 204 | 68 | 7 | 3.4% |
| Trigger split across tokens (`'R'` + `'y'` + `'zen'`) | 137 | 57 | 3 | 2.2% |
| Merged with punctuation in one token (`'],'` for `']'`, `').'` for `')'`) | 72 | 27 | 3 | 4.2% |
| Unaligned tokens (tokens do not join to text) | 13 | 13 | 0 | 0.0% |

Nearly half of all probes (49.1%) triggered only because a short word appeared inside one longer word token. Its change rate (2.3%) matches the 2.1% baseline. Separate punctuation after an exact token had zero sole changes (0 of 51 probes).

`split_triggers` now flags only true token-boundary splits and merges. Four cases count. Tokens do not join to the text, or a trigger splits across tokens (at word boundaries for word triggers). A trigger merges with punctuation in one token, or letters follow a word trigger directly. It still flags every #3592 planted case (`arr[2] before`, `Mayday`, `Marching`).

| Measure (155 stored check prompts) | Before (#9217) | After (#9270) |
| --- | ---: | ---: |
| Probes marked split | 2,860 (61.5%) | 327 (7.0%) |
| Split probes per unit, median | 20 | 1 |
| Changed probes shown in full by the split rule alone | 98 of 149 (65.8%) | 13 of 149 (8.7%) |
| Units with no split probe (skip upper bound) | 1 (0.6%) | 59 (38.1%) |
| Changed probes in no-split units (upper bound, before Jev) | 0 (0 units) | 35 (13 units) |
| Time saved, at about 2 minutes per reviewer round | 2 minutes | 118 minutes |

The split-only share of changed probes falls by 57.1 percentage points (85 probes), because the old rule marked 61.5% of probes mostly at random. Twelve of the 13 no-split units with changes are non-rewrite units (18 changed probes), and none of those 18 changes came from a token split. Jev's label flags still guard against non-split label errors before a check can skip. The updated numbers are in [`token-check-skips.json`](token-check-skips.json).
