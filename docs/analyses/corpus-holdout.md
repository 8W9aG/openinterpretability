# Do VERIFIED explanations hold on source code?

Run on 2026-12-02 for issue #3206, with `scripts/corpus_holdout.py`. The sample is in `corpus-holdout-sample.jsonl`, the rows in `corpus-holdout.jsonl` and the numbers in `corpus-holdout.json`. Reported, not gated: this changes no verdict and no decision rule.

The registry scores an explanation on held-out windows from the scan's own corpus. Bolukbasi et al. (2021) found that a neuron's explanation can fit one dataset and fail on another ("An Interpretability Illusion for BERT"). This page scores 30 VERIFIED explanations on source code, a genre that none of their scans read. It then compares each score with the score on the scan's own corpus ("home").

## Method

- **Records.** 30 VERIFIED records from the #4102 rescore pilot (`rescore-pilot.md`). A seeded draw splits them over models in proportion to the pilot's VERIFIED arm. That gives 17 of Qwen2.5-0.5B, 10 of GPT-2, 2 of Qwen2.5-1.5B and 1 of Pythia-70m. Each has two home detection seeds.
- **Home scores.** The pilot's scores, not new ones: the same judge, the same window settings, and two seeds. The mean of the two seeds is the home score.
- **Other corpus.** 500 documents of 3,000 characters from `codeparrot/github-code-clean` at revision `c48d40f9` (Apache-2.0), drawn with seed 0 (`open-interpretability corpus --dataset github-code`). Its SHA-256 is `549de3dd…`, in each row.
- **Windows.** As in the pilot: 10 active windows per activation bin and up to 8,000 held-out windows, one seed (the pilot's detection seeds correlate at 0.93). The activation line is the record's own, 0.25 × the scan's maximum.
- **Judge.** Claude Haiku 5.5 only, with one `explanation-judge` subagent per prompt. No judge saw both prompts of a unit.
- **Measures.**
  - The mean of code − home over the records, with a 95% interval from 2,000 bootstrap samples.
  - The records that moved by more than the seed noise. One seed's SD (σ) comes from the pilot's two seeds. Home (a mean of two seeds) minus one new seed has a variance of 1.5σ², so the floor is 2 × √1.5 × σ.
  - The records near chance, with a balanced accuracy of 0.55 or lower.

## Results

| | Detection | Fuzzing |
| --- | --- | --- |
| Records compared | 29 | 25 |
| Home, mean | 0.629 (95% CI 0.592 to 0.675) | 0.637 (0.587 to 0.694) |
| Code, mean | 0.578 (0.542 to 0.620) | 0.608 (0.559 to 0.662) |
| Code − home | −0.052 (−0.100 to −0.011) | −0.029 (−0.080 to +0.014) |
| One seed's SD (σ) | 0.027 | 0.044 |
| Noise floor (2 × √1.5 × σ) | 0.067 | 0.107 |
| Dropped beyond the floor | 11 | 5 |
| Rose beyond the floor | 3 | 1 |
| Near chance (≤ 0.55), home | 9 | 9 |
| Near chance (≤ 0.55), code | 17 | 13 |

- **Detection drops on code, by 5 points.** The interval excludes zero. 11 of 29 records dropped by more than the seed noise, and 3 rose. Fuzzing drops by 3 points, but its interval includes zero.
- **Most drops are poles that seldom fire on code.** The median pole has 172 active code windows, from 0 to 5,476, out of about 7,800 windows. 6 of the 11 detection drops have 21 or fewer active windows. For each of those 6, the judge marked no code text active, so the score fell to 0.5. The explanation names a context that code seldom has, so it predicts "inactive" almost everywhere. On code, such an explanation is not wrong, but it has nothing to say.
- **5 drops have enough active windows to count.** These poles fire on code at least 39 times, and the explanation predicts them less well there:

  | Record | Active windows on code | Home | Code |
  | --- | --- | --- | --- |
  | `Qwen--Qwen2.5-0.5B/L15/N366-positive` | 1,466 | 0.84 | 0.77 |
  | `Qwen--Qwen2.5-0.5B/L13/N3326-negative` | 39 | 0.85 | 0.73 |
  | `Qwen--Qwen2.5-0.5B/L11/N4284-negative` | 1,773 | 0.57 | 0.50 |
  | `openai-community--gpt2/L0/N604-positive` | 315 | 0.67 | 0.51 |
  | `openai-community--gpt2/L0/N675-positive` | 1,630 | 0.63 | 0.50 |

  For GPT-2 L0/N675 ("evaluative, affectively valenced content words"), the pole fires on 1,630 code windows. The judges found no evaluative word in those windows. So on code, the pole has a second trigger that its explanation doesn't name.
- **Some explanations do better on code.** Qwen2.5-0.5B L0/N3199 rose from 0.79 to 0.91 on 1,471 active windows. GPT-2 L7/N1020 and Qwen2.5-0.5B L8/N1198 rose too, but on 7 and 10 active windows.
- **One record has no score on code.** `Qwen--Qwen2.5-1.5B/L2/N7784-positive` (the word "tradition") has no active window on code. Its judge saw only inactive texts, so its score of 1.0 is not a balanced accuracy. The report leaves it out. 5 records fire too rarely on code to build a fuzzing prompt, so fuzzing compares 25 records.

## Limits

- **One other genre.** Code is the largest shift from the web and Pile text that the registry scans. Maths and the mixed corpus have their own section below (#8574).
- **One seed on code.** The noise floor allows for this, but a single record near the floor can be on either side by chance.
- **Few active windows.** A score from 1 to 20 active windows is close to the judge's "mark nothing" default of 0.5. The 6 such drops show that the pole is silent on code, not that its explanation is wrong.
- **Small sample.** 30 records give a wide interval. The drop is between 1 and 10 points.
- **Home scores are near chance already.** At home, 9 of 29 detection scores are 0.55 or lower (`rescore-pilot.md`). So a drop to 0.5 from there is small.

## Maths and the mixed corpus

Run on 2026-12-23 for issue #8574, with the same 30 records, the same home scores, the same window settings and judge, and `--genre maths` and `--genre mixed` of `scripts/corpus_holdout.py`. The rows are in `corpus-holdout-maths.jsonl` and `corpus-holdout-mixed.jsonl`, the numbers in `corpus-holdout-maths.json` and `corpus-holdout-mixed.json`.

- **Maths.** 500 documents of 3,000 characters from `open-web-math/open-web-math` at revision `fde8ef8d` (ODC-By), seed 0.
- **Mixed.** 500 documents of 3,000 characters from the `mixed-v3` blend, seed 0. Its source file pins each dataset.
- **Judge.** As above, but each `explanation-judge` subagent judged a chunk of 10 prompts of one kind, one at a time. No judge saw both prompts of a unit. Two fuzzing answers named a text that the prompt doesn't have, so a new judge answered those two prompts again.

| | Code | Maths | Mixed |
| --- | --- | --- | --- |
| Detection, records compared | 29 | 30 | 30 |
| Detection, away − home | −0.052 (−0.100 to −0.011) | −0.049 (−0.096 to −0.010) | −0.003 (−0.045 to +0.032) |
| Detection, dropped / rose beyond the floor (0.067) | 11 / 3 | 11 / 4 | 5 / 5 |
| Detection, near chance (≤ 0.55), away | 17 | 16 | 11 |
| Fuzzing, records compared | 25 | 27 | 27 |
| Fuzzing, away − home | −0.029 (−0.080 to +0.014) | +0.004 (−0.049 to +0.056) | +0.001 (−0.043 to +0.036) |
| Fuzzing, dropped / rose beyond the floor (0.107) | 5 / 1 | 4 / 4 | 1 / 3 |

Home is 0.629 (code), 0.642 (maths and mixed) in detection. The sets differ by one record, which has no active window on code.

- **Maths drops by as much as code.** Detection falls by 4.9 points, with an interval that excludes zero. Fuzzing doesn't move. So the drop is not specific to code: a genre that is far from the scan's text costs the same.
- **The mixed corpus doesn't drop.** Detection falls by 0.3 points, with an interval from −4.5 to +3.2. It is the genre closest to the scans' own corpora, so it is the control. It has 5 drops and 5 rises.
- **Maths drops come from poles that fire on maths.** Of the 11 maths drops, 2 have 21 or fewer active windows, against 6 of 11 on code. The 9 others have 109 to 2,016 active windows. The largest are GPT-2 L2/N1678 (−0.15, 573 windows), L1/N185 (−0.16, 598), L2/N2148 (−0.12, 2,016) and Qwen2.5-0.5B L13/N3326 (−0.18, 109). On code, the drops came mostly from silent poles.
- **Three records drop on all three genres.** They are Qwen2.5-0.5B `L5/N1382` and `L21/N3648`, and GPT-2 `L0/N604`. `L20/N2547` and `L13/N3326` drop on code and maths. Qwen2.5-0.5B `L4/N4339` has a home score of 1.0 from a pole with 1 to 7 active windows on each genre. Its fall to 0.5 repeats the "silent pole" case.
- **Some records rise.** On maths: Qwen2.5-0.5B `L0/N4358` (+0.16, 455 windows) and `L0/N3199` (+0.07, 1,060). On mixed text: GPT-2 `L9/N2098` (+0.16, 1,127), `L2/N2148` (+0.15, 3,279) and `L7/N1020` (+0.17, 159). GPT-2 L2/N2148 falls by 0.12 on maths and rises by 0.15 on mixed text. So one explanation can score lower or higher, by genre.
- **Near chance.** At home 9 of 30 scores are 0.55 or lower. Away, 17 on code, 16 on maths and 11 on mixed text.

Limits of this section: one seed per record, as above. The judge saw ten units in turn, so a bias can carry over between units. It would carry over on both corpora alike. Mixed-v3 holds web text like the scans' corpora, so its small drop shows only that the shift is small.

**Answer to #8574.** The drop is not specific to code. Maths costs 5 points of detection, as code does, and the mixed corpus costs none. Away from the scan's own genre, a VERIFIED explanation predicts its pole less well. Maths shows this with poles that fire often, so silent poles don't cause all of it. Reported, not gated.

## What this means

On source code, VERIFIED explanations predict their poles less well than on the scan's own corpus: 5 points lower in detection. Most of the drop comes from poles that code seldom activates, and whose explanations then predict nothing. 5 of 29 poles fire often on code, and their explanations predict them worse there. Their explanations describe what the pole does on web text, but not on code. A VERIFIED verdict therefore says what a pole does on the scan's genre. It doesn't say what the pole does on all text. The registry reports this, and doesn't gate on it. A gate would need a protocol change and the maintainer's decision.
