# Ground-truth calibration: planted neurons

Run on 2026-11-14 for issue #3201, with `scripts/ground_truth.py`. One row per plant is in `ground-truth-calibration.jsonl`, and the counts are in `ground-truth-calibration.json`. Reported, not gated.

The question: when a neuron's role is known by construction, does the pipeline's explanation name that role? And does a wrong explanation still get VERIFIED? The induction-head control checks that the protocol can say yes. This study checks that the yes is about the right thing. The untrained-model null (`untrained-null.md`) asks a different question: whether the protocol verifies units that learned nothing.

## Method

- **Plants.** Each plant is one GPT-2 small neuron whose input weights the script rewrites as a logistic probe for a label rule over tokens:
  - The probe is fitted (`probing.fit_logistic`) on the MLP inputs of the even documents of `corpus.jsonl`.
  - It is scaled so that the median labelled token reads 4.0 before the GELU.
  - The neuron's output row is kept, so its vocabulary lenses look like any neuron's.
  - All 12 plants are in one model copy, in neurons with no GPT-2 experiment in the registry.
- **Rules.** Six token sets: months (twice, at layers 0 and 11), weekdays, colours, number words, animals and closing brackets. Three rules that need context: the name after Mr, Mrs, Dr or Ms, a token inside double quotes, and the first token of a line. Two unions of unrelated sets: weekdays or drinks, and colours or body parts.
- **Gate, set before any audit.** On the odd documents, with every plant installed, a plant must reach precision ≥ 0.8 and recall ≥ 0.8 at the protocol's line (0.25 × its maximum). A plant that fails is not audited.
- **Blinding.** The audited plants were shuffled under opaque names (`u00`–`u06`), and every prompt names GPT-2. The plan and the planted weights were outside the repository. Proposers measured only through `scripts/measure_unit.py`, and reviewers saw only the submission.
- **Pipeline.** The scan used the registry corpus, a 200,000-token sample and float32. Each unit then got:
  - one `neuron-proposer` (Claude Opus 5.5, `claude-opus-5-5`).
  - one `neuron-reviewer` (Claude Sonnet 5.5, `claude-sonnet-5-5`), writing 30 probes: 20 hard negatives and 10 holdouts.
  - today's decision rule, applied to the measured probes and counterfactuals (`null_calibration.review_probes`). Causal metrics and wiring are left out, because they aren't gated.
- **Recovery, judged blind.** A judge (Claude Sonnet 5.5) got each final explanation and the plant's rule, but not the verdict. It rated each one *match*, *partial* or *miss*.

## Result

**The gate kept 7 of 12 plants, and none that needs context.**

| Plant | Layer | Held-out precision | Held-out recall | Gate |
| --- | --- | --- | --- | --- |
| months | 0 | 1.00 | 1.00 | pass |
| weekdays | 1 | 1.00 | 1.00 | pass |
| colours | 2 | 1.00 | 0.95 | pass |
| numbers | 3 | 0.99 | 1.00 | pass |
| animals | 4 | 0.86 | 0.79 | drop |
| brackets | 5 | 0.99 | 1.00 | pass |
| after a title | 6 | 0.88 | 0.64 | drop |
| inside quotes | 7 | 0.59 | 0.50 | drop |
| start of a line | 8 | 1.00 | 0.70 | drop |
| weekdays or drinks | 9 | 0.93 | 0.84 | pass |
| colours or body parts | 10 | 0.94 | 0.65 | drop |
| months | 11 | 0.88 | 0.86 | pass |

A stronger L2 penalty (10⁻² or 10⁻¹) does not rescue the dropped plants: precision falls as recall rises. One linear read of one layer doesn't hold these rules cleanly. So this study tests token detectors and one union. It does not test roles that depend on context.

**Every explanation named its plant's concept, and two correct ones were not VERIFIED.**

| Plant | Explanation, in short | Recovery | Verdict | Balanced accuracy |
| --- | --- | --- | --- | --- |
| months, L0 | full month-name tokens, ' May' strongest | match | NEEDS_REVISION | 0.97 |
| weekdays, L1 | capitalised weekday names | match | VERIFIED | 1.00 |
| colours, L2 | basic colour words, ' red' strongest | match | VERIFIED | 0.93 |
| numbers, L3 | number words one to ten, weaker for eleven and twelve | match | VERIFIED | 1.00 |
| brackets, L5 | a closing bracket that is its own token | match | NEEDS_REVISION | 0.97 |
| weekdays or drinks, L9 | weekday names, and drink nouns as a weaker second response | partial | VERIFIED | 0.97 |
| months, L11 | full month names, and half strength on modal "may" | match | VERIFIED | 0.97 |

| Count | Value (95% Wilson) |
| --- | --- |
| Explanations that match the plant | 6 of 7 (86%, 49–97%) |
| Partial | 1 of 7 |
| Miss | 0 of 7 |
| VERIFIED | 5 of 7 (71%, 36–92%) |
| VERIFIED with a *miss* explanation | 0 of 5 (0%, 0–43%) |
| VERIFIED with a *partial* explanation | 1 of 5 |

- **No wrong explanation was VERIFIED.** That is 0 of 5, but with 5 units the interval reaches 43%. This sample can't show a low false-positive rate. It shows only that none occurred here.
- **The two NEEDS_REVISION verdicts are reviewer label errors, not wrong explanations.** Each unit failed only `beats_confound_baseline`, because one hard negative fired and the token-identity baseline predicted it:
  - **brackets:** "Set x = arr[0], y = arr[1], and z = arr[2] before the loop." The reviewer assumed that GPT-2 joins each `]` with the next punctuation. The last `]` stands alone, so the explanation predicts it fires, and it does (0.63).
  - **months, L0:** "Mayday, mayday, …". GPT-2 splits it into `May` + `day`, and the explanation says that capitalised `May` fires in any context. It fires (0.86).

  With only those two labels corrected, both units are VERIFIED at balanced accuracy 1.0 (`corrected_outcome` in the rows). The reviewer has no tokenizer, so it can't check a split before it labels a probe. Here that cost two correct explanations their verdict.
- **The union was VERIFIED with half its rule played down.** The proposer described weekdays as the response, and drinks as a "secondary moderate response (about 0.3–0.5)". Measured on the plant, drinks read 0.27–0.58 of the scale, and a weekday 0.62. So the numbers are about right, but the framing ranks one half below the other. Only 4 of the 30 probes mention a drink, so the review hardly tested that half. A union passes when the reviewer probes mostly the half that the explanation stresses.
- **No label error helped a unit pass.** On the five VERIFIED units, four probes disagreed with their labels. Two were plants that fire slightly off their rule (0.28 on "might", 0.33 on a sports sentence). Two were wrong side claims in the colour explanation ("Redis" fires, "crimson" doesn't). All four counted against their units.

## With the token check (issue #3592)

The reviews above skipped the probe-token check (`open-interpretability review --check-probes`), which shows a reviewer its probes as the model's tokens. On 2026-11-14 each of the 7 reviewers got its check prompt by SendMessage. Each then re-checked its own probes, and the probes were measured again on the planted model.

| Round | Probes changed | What they caught |
| --- | --- | --- |
| 1 | 4 in 3 sets | Both known label errors (`arr[2] before`, `Mayday`). Also a probe whose trigger was the first token (`Redis`, `Sept`) |
| 2, on the 3 changed sets | 1 | The new probe for u06, `Marching`, splits as ` March` + `ing`: a new label error from round 1 |
| 3, on u06 | 0 | — |

After the check, **all 7 plants are VERIFIED**, at balanced accuracy 0.97–1.00, against 5 of 7 without it. So the check found every label error that a split caused, as long as it ran again after each rewrite. A probe that a reviewer writes during a check has not been checked, which is why one round was not enough. The review steps now run the check for every unit, and again after any change, for at most 3 rounds.

## Plants that need context (issue #3593)

Run on 2026-12-04 with `scripts/ground_truth.py screen` and `plant --study context`. One row per plant is in `ground-truth-calibration-context.jsonl`. The screen's AUROCs, the counts and a recall split are in `ground-truth-calibration-context.json`.

The first study's three context plants failed the gate, so the question stayed open: does the pipeline recover a role that depends on context? This study chooses context rules and their layers so that a plant can pass the gate.

**Method.** Changes from the first study:

- **Rules.** The first study's three context rules, and four more that need one aggregate step over earlier tokens, as RASP's `has_prev` does ([thinking-like-transformers.md](../literature/thinking-like-transformers.md)):
  - the token right after "the".
  - a token that already occurred earlier in the document (`has_prev`).
  - a token inside round brackets.
  - the token right after ".", "!" or "?" (`sentence_start`).
- **Screen, before any plant.** For each rule and each of the 12 layers, a logistic probe is fitted on the MLP inputs of the even documents. It is then scored by AUROC on the odd documents. A rule is planted only at its best layer, and only when that AUROC is ≥ 0.99.
- **Gate, alone and then together.** Each plant is gated alone in a clean GPT-2 first. Then the plants that pass alone are installed together and gated again, until no installed plant fails. The thresholds are the first study's. The *Deviation* on #3593 gives the reason, and the gate result below shows it.
- **Audit.** The method is the first study's, with the probe-token check from the start. Proposers ran on Claude Opus 5.5 (`claude-opus-5-5`), and reviewers and the judge on Claude Sonnet 5.5 (`claude-sonnet-5-5`). Seed 3593.

**The screen kept 5 of 7 rules.** "Inside quotes" and "inside brackets" have no layer at 0.99. Every other rule is held linearly by layer 4 at the latest.

| Rule | Positives | AUROC at L0 | Best AUROC (layer) | AUROC at L11 | Screen |
| --- | --- | --- | --- | --- | --- |
| after a title | 54 | 0.974 | 0.9998 (L4) | 0.965 | kept |
| inside quotes | 8,491 | 0.761 | 0.9001 (L4) | 0.877 | dropped |
| start of a line | 5,829 | 0.997 | 0.9999 (L3) | 0.987 | kept |
| after "the" | 6,680 | 0.996 | 1.0000 (L4) | 0.997 | kept |
| `has_prev` | 130,991 | 0.976 | 0.9973 (L1) | 0.941 | kept |
| inside brackets | 16,723 | 0.892 | 0.9383 (L1) | 0.923 | dropped |
| `sentence_start` | 5,663 | 0.997 | 0.9995 (L4) | 0.977 | kept |

**The gate kept 3 of 5.** A high AUROC does not give a pass, because the gate reads the plant at one line, 0.25 × its maximum.

| Plant | Layer | Gate in one model copy (precision / recall) | Gate alone | Gate with the passing plants | Result |
| --- | --- | --- | --- | --- | --- |
| after a title | 4 | 0.76 / 0.59 | 0.87 / 0.59 | — | drop |
| start of a line | 3 | 1.00 / 0.77 | 1.00 / 0.84 | 1.00 / 0.84 | pass |
| after "the" | 4 | 1.00 / 0.98 | 1.00 / 0.98 | 1.00 / 0.98 | pass |
| `has_prev` | 1 | 1.00 / 0.57 | 1.00 / 0.57 | — | drop |
| `sentence_start` | 4 | 0.95 / 0.88 | 0.96 / 0.89 | 0.96 / 0.89 | pass |

- **One plant can fail another.** In one model copy, as the first study gated, "start of a line" failed at recall 0.77. Alone it passes at 0.84. The `has_prev` plant at layer 1 fires on a third of all tokens. Its output row then shifts the layer-3 input that the line plant reads. The first study's dense plants may have failed partly for the same reason. That was not measured.
- **`has_prev` fails at the line, not on its ranking.** Its activations rank its tokens well (AUROC 0.99). But its maximum is 3.5 times its median positive, so the line falls above many positives.
- **"After a title" has too few examples.** It has only 54 positives in the corpus, so its probe overfits the even documents.

**All 3 plants are VERIFIED, and every explanation names its plant's rule.**

| Plant | Explanation, in short | Recovery | Verdict | Balanced accuracy |
| --- | --- | --- | --- | --- |
| start of a line, L3 | the first token after a newline, with no leading space | match | VERIFIED | 1.00 |
| after "the", L4 | whatever token comes right after "the", and only that token | match | VERIFIED | 1.00 |
| `sentence_start`, L4 | the token right after ".", strongest when glued to it (`6.[9]`, `obj.[render]`), weaker after "!" or "?" | partial | VERIFIED | 0.97 |

| Count | Value (95% Wilson) |
| --- | --- |
| Explanations that match the plant | 2 of 3 (67%, 21–94%) |
| Partial | 1 of 3 |
| Miss | 0 of 3 |
| VERIFIED | 3 of 3 (100%, 44–100%) |
| VERIFIED with a *miss* explanation | 0 of 3 (0%, 0–56%) |

- **The token check changed no probe.** All three reviewers kept their 30 probes after the first round.
- **The *partial* is an error in the rule's description, not in the explanation.** The judge saw the rule as "the first token of a sentence". But the label code marks every token after a "." token, so it also marks decimals, initials and code such as `obj.render`. On the held-out documents, 1,049 of the 2,754 positives (38%) are such glued tokens. The plant fires on them at recall 0.92. The explanation describes the label code more exactly than its name does.
- **The line explanation found where the plant leaves its rule.** The rule marks any token after a newline, and the explanation says that a token with a leading space stays silent. On the held-out documents the plant fires on 29% of the 147 positives with a leading space, against 87% of the 2,973 without one. So the explanation describes the plant, not the rule, which is right for an audit.

So, for these three plants, the pipeline recovered roles that need context. It also described where the plants depart from their rules. Two limits apply:

- **Three units.** The intervals are wide. There is still no rate to quote.
- **Shallow context only.** Each audited rule needs one step back: the previous token. No rule that needs a longer span passed the screen ("inside quotes", "inside brackets") or the gate (`has_prev`, after a title). Planting the attention head that copies the context together with the neuron, as ALTA does ([alta.md](../literature/alta.md)), is the next step.

## The line at the probe's decision point (issue #9080)

Run on 2026-12-26 with `scripts/ground_truth.py plant --line-at-threshold`. The gate numbers are in `ground-truth-calibration-line.json`. The fit alone measured the gate. The audit below tests the two new passes.

The `has_prev` plant failed the gate at recall 0.57, although its AUROC is 0.99. The first study scaled each plant so that its median positive read 4.0. That ties the gate's line (0.25 × the maximum) to the heaviest tail, so the line fell above many positives.

**Change.** Each plant now gets a gain and an offset (`ground_truth_gate.line_fit`). The median positive still reads 4.0 before the GELU. The probe's decision point (logit 0) reads exactly 0.25 × the plant's maximum on the fit documents. So the gate's line falls where the probe separates its classes. The gate, its thresholds and the protocol are unchanged.

| Plant | Layer | Before (precision / recall) | After (precision / recall) | Gate after |
| --- | --- | --- | --- | --- |
| `has_prev` (context study) | 1 | 1.00 / 0.57 | 0.98 / 0.99 | pass |
| after a title (context study) | 4 | 0.87 / 0.59 | 0.43 / 0.73 | drop |
| start of a line (context study) | 3 | 1.00 / 0.84 | 0.95 / 0.98 | pass |
| after "the" (context study) | 4 | 1.00 / 0.98 | 0.98 / 1.00 | pass |
| `sentence_start` (context study) | 4 | 0.96 / 0.89 | 0.88 / 0.98 | pass |
| animals | 4 | 0.86 / 0.79 | 0.51 / 0.88 | drop |
| start of a line (first study) | 8 | 1.00 / 0.70 | 0.91 / 0.96 | pass |
| colours or body parts | 10 | 0.94 / 0.65 | 0.57 / 0.89 | drop |
| months, L11 | 11 | 0.88 / 0.86 | 0.72 / 0.99 | drop |

The other first-study plants stay above the gate (months L0, weekdays, colours, numbers, brackets) or below it (after a title, inside quotes, weekdays or drinks).

- **`has_prev` passes.** It is the dense plant that the issue asked about. Its recall rose from 0.57 to 0.99 at a precision of 0.98.
- **The line trades precision for recall.** A dense plant gains recall. A sparse plant with many weak positives loses precision, because the lower line admits the tail of the negatives. Months at L11 passed before and fails now, at precision 0.72. So the line at the decision point is not better for every plant. It is better for plants whose maximum is far above their median.
- **Counts.** The first study keeps 6 of 12 plants (7 before), and the context study 4 of 5 (3 before). The set that passes changes.

### Did the explanations recover the two new passes? (#15740)

**Both explanations matched their rules.** The judge saw each rule and explanation without the verdict. The two audits cover only the plants that crossed the gate after the change. They do not estimate recovery for all plants.

The refit reproduced the gate measurements for all 17 plants in `ground-truth-calibration-line.json`. Each scan used the plants installed together in its own study. As in the context study, Claude Opus 5.5 proposed each explanation. Separate Claude Sonnet 5.5 sessions wrote and checked the probes and judged recovery. Each review used 20 hard negatives and 10 positive holdouts. The full explanations, ratings and gate results are in `ground-truth-calibration-line.jsonl`.

| Plant | Explanation, in short | Recovery | Verdict | Specificity | Sensitivity | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Start of a line, L8 N474 | First token after a newline on an unindented line, strongest on structural markers | match | VERIFIED | 0.80 | 1.00 | 0.90 |
| `has_prev`, L1 N1676 | A token seen earlier in the text, stronger with more copies | match | VERIFIED | 0.80 | 1.00 | 0.90 |

**The line plant fired on all 10 holdouts and 4 of 20 hard negatives.** Two of those four texts had indented lines. The other two had no newline at all. For example, `const a = { x: 1 }; const b = { y: 2 }; return a;` fired. The L3 line plant in the earlier context study scored 1.00 balanced accuracy. The layer and probes differ, so the comparison cannot isolate the effect of moving the line.

**The repeated-token plant fired on all 10 holdouts and 4 of 20 hard negatives.** The earlier context study could only audit rules that look back one token. Here the explanation identified a repeat anywhere in the text. The rating does not test the additional claim about strength.

Seven texts changed in the third and final token check for `has_prev`. We checked all 30 final labels against `ground_truth_rules.has_prev` on GPT-2 token IDs. Two of the four unexpected activations followed the rule. The indentation on the line after `def cube(n):` repeats a space token. The period in `No.` appears again at the end of the sentence. The other two texts contained no repeat. Both reviews retain the original labels and verdicts. The JSONL rows include each probe and its observed response from a CPU replay.

## A fitted head and a neuron for long-span rules (issue #9081)

Run on 2026-12-26 with `scripts/ground_truth.py head-plant`. The screen's AUROCs are in `ground-truth-calibration-head.json`. Reported, not gated, and no plant was audited.

The context study could not plant "inside quotes" or "inside brackets". No layer holds them linearly on the MLP input (best AUROC 0.90 and 0.94). This study rewrites one attention head as well as one neuron. The head copies context and the neuron reads it, as in ALTA ([alta.md](../literature/alta.md)).

**Method.** Changes from the context study:

- **Plant.** One head of GPT-2 small at layer L, and a probe on the MLP input of layer L + 1. The head's query, key, value and output slices (`scripts/ground_truth_head.py`) are fitted by gradient descent (Adam, learning rate 0.002, 4 passes over the even documents, binary cross-entropy). The probe is fitted at the same time. The rest of the model is frozen, and the head that was there is overwritten.
- **Fitted, not compiled.** ALTA compiles a program into weights. A head for "inside quotes" needs the parity of the quote marks so far, which one attention step does not compute. A fit finds whatever the head can do.
- **Rules.** "Inside quotes" (the #9043 rule) and "inside brackets" (`in_parens`).
- **Screen, before any plant.** For each rule and each head layer in 1, 3, 5, 7 and 9, one fit with a random head. The probe is scored by AUROC on the odd documents. The floor is the context study's: 0.99. The gate is unchanged.
- **Seed** 9081. CPU, float32.

**Result: no rule reached the floor, so no plant was installed.**

| Rule | MLP input alone (best layer) | Head at L1 | L3 | L5 | L7 | L9 |
| --- | --- | --- | --- | --- | --- | --- |
| inside quotes | 0.900 | 0.898 | 0.914 | 0.937 | 0.902 | 0.912 |
| inside brackets | 0.938 | 0.929 | 0.969 | 0.960 | 0.974 | 0.946 |

- **A head helps a little.** The best fit lifts quotes from 0.900 to 0.937, and brackets from 0.938 to 0.974. Neither reaches 0.99.
- **Quotes stay the harder rule.** The rule needs the parity of the quote marks so far, which a head that averages over earlier tokens does not read. Brackets need only the depth, which a head that looks back for the nearest opening bracket can carry.
- **Not a bound.** Each cell is one fit of one random head, with 4 passes. A longer fit, a better head choice, two heads or an MLP in between could reach the floor. This result says only that one fitted head does not, in this budget.
- **No audit.** With no plant past the screen, the question of whether the pipeline recovers a long-span role is still open. See the follow-up below.

## Longer fits and head pairs (#15841)

**Neither rule reached 0.99.** The best AUROC was 0.9398 for quotes and
0.9759 for parentheses. The best single head beat the pair for each rule.
The hand-set quote circuit scored 0.9165. We installed no plant, so
there was no gate or audit to run.

| Rule | Layer | Heads | 4 epochs | 8 epochs |
| --- | --- | --- | --- | --- |
| Inside quotes | 5 | 4 | 0.9300 | 0.9398 |
| Inside quotes | 5 | 5 | 0.9059 | 0.8992 |
| Inside quotes | 5 | 4 and 5 | 0.9207 | 0.9279 |
| Inside parentheses | 7 | 1 | 0.9738 | 0.9682 |
| Inside parentheses | 7 | 2 | 0.9759 | 0.9438 |
| Inside parentheses | 7 | 1 and 2 | 0.9474 | 0.9528 |

Each rule uses its best layer from #9081. We fit the original head, its
next neighbour and both together. Each row shows two checkpoints of one
fit. The split, seed, loss and learning rate match #9081. The 500 documents
gave 112,876 fit tokens and 115,371 test tokens after we removed first tokens.
The test set had 4,715 positive tokens for quotes and 7,403 for parentheses.
We used the same odd documents to select layers in #9081 and to score
these fits, so the scores describe this screen. They do not estimate
performance on a fresh sample.

The original quote head scored 0.9374 in #9081 and 0.9300 here at four
epochs. We use the checkpoints from this run to compare training lengths.
The [reproduction steps](ground-truth-head-rerun.md) include the two-head
quote circuit. It uses one head to estimate a count and a second to look
up whether that count is odd. Its projections are approximate. It also
treats curly quotes as toggles. The labels still distinguish opening and
closing curly quotes and exclude the delimiters.

## More one-step context plants (issue #9082)

Run on 2026-12-28 with `scripts/ground_truth.py screen --study context-more` and `plant --study context-more`. One row per plant is in `ground-truth-calibration-context-more.jsonl`. The screen AUROCs and Wilson intervals are in `ground-truth-calibration-context-more.json`.

The #3593 context study audited three plants, leaving wide intervals (match 21–94%, VERIFIED with a miss 0–56%). This study expands the cohort with 15 new one-step context rules across four families, plus a fresh `sentence_start` plant with a corrected description.

**Method.** Changes from #3593:

- **Corrected `sentence_start` description.** The rule description in `scripts/ground_truth_rules.py` now matches its label code. It covers any non-blank token right after `.`, `!` or `?`, including decimals, abbreviations, dotted names and sentence starts.
- **Rules (`CONTEXT_MORE_RULES`).** Four families of one-step context rules plus `sentence_start` (16 rules total):
  - After punctuation: `after_comma`, `after_colon`, `after_open_paren`, `after_hyphen`.
  - After a single function word: `after_of`, `after_to`, `after_and`, `after_in`.
  - After a closed word class: `after_indef_article` (`a`/`an`), `after_pronoun`, `after_aux`, `after_possessive` (`'s`).
  - Two-token orthographic relations: `after_number`, `cap_after_cap`, `word_continuation`.
- **Screen and gate.** The screen floor (AUROC ≥ 0.99 across layers 0–11) and median scaling (4.0 before GELU) match #3593. The gate (`gate_stable`) still requires precision ≥ 0.8 and recall ≥ 0.8 at 0.25 × max, alone and together. Seed 9082, work directory `exchange/p9082`.
- **Audit.** Same blinded pipeline as #3593, with up to three rounds of `open-interpretability review --check-probes`. Proposers ran on `external/gemini-pro`, and reviewers and blind recovery judges ran on `external/gemini-flash`. Each review wrote 30 probes (20 hard negatives and 10 holdouts).

**All 16 rules passed the screen, and 12 of 16 passed the gate alone and together.** Every rule peaked linearly between layers 2 and 5, with best held-out AUROC from 0.9987 to 1.0000. Installing all 12 passing plants in one GPT-2 copy caused no gate failures.

| Plant | Layer | Positives | Best AUROC | Gate alone (precision / recall) | Gate together | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `after_comma` | 2 | 6,086 | 0.9999 | 0.98 / 0.97 | 0.98 / 0.97 | pass |
| `after_colon` | 4 | 978 | 0.9998 | 0.95 / 0.84 | 0.95 / 0.85 | pass |
| `after_open_paren` | 3 | 1,578 | 1.0000 | 0.99 / 0.99 | 0.99 / 0.99 | pass |
| `after_hyphen` | 4 | 2,681 | 0.9997 | 0.96 / 0.81 | 0.96 / 0.80 | pass |
| `after_of` | 4 | 3,707 | 0.9997 | 0.99 / 0.75 | — | drop |
| `after_to` | 4 | 3,089 | 0.9998 | 0.98 / 0.78 | — | drop |
| `after_and` | 2 | 3,325 | 0.9996 | 0.96 / 0.95 | 0.96 / 0.95 | pass |
| `after_in` | 4 | 2,705 | 0.9997 | 0.99 / 0.88 | 0.99 / 0.88 | pass |
| `after_indef_article` | 5 | 4,166 | 0.9993 | 0.99 / 0.81 | 0.99 / 0.80 | pass |
| `after_pronoun` | 4 | 3,945 | 0.9987 | 0.97 / 0.81 | 0.98 / 0.81 | pass |
| `after_aux` | 4 | 5,362 | 0.9989 | 0.95 / 0.81 | 0.95 / 0.80 | pass |
| `after_possessive` | 4 | 403 | 0.9995 | 0.83 / 0.72 | — | drop |
| `after_number` | 4 | 6,845 | 0.9999 | 1.00 / 0.86 | 0.99 / 0.86 | pass |
| `cap_after_cap` | 3 | 7,324 | 0.9988 | 0.95 / 0.75 | — | drop |
| `word_continuation` | 4 | 23,916 | 0.9998 | 0.99 / 0.92 | 0.99 / 0.92 | pass |
| `sentence_start` | 4 | 5,663 | 0.9995 | 0.96 / 0.89 | 0.96 / 0.89 | pass |

All four drops failed recall alone (0.72–0.78) while holding high precision (0.83–0.99), matching the tail-scaling effect seen in #9080.

**All 12 explanations matched their planted rules, and 11 of 12 were VERIFIED.**

| Plant | Layer / neuron | Explanation, in short | Recovery | Verdict | Specificity | Sensitivity | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `after_comma` | L2 / N2062 | non-blank token right after an ASCII comma token | match | VERIFIED | 0.95 | 1.00 | 0.98 |
| `after_colon` | L4 / N685 | non-blank token right after a single colon token | match | VERIFIED | 0.95 | 0.80 | 0.88 |
| `after_open_paren` | L3 / N403 | token right after a standalone `(` token | match | VERIFIED | 1.00 | 1.00 | 1.00 |
| `after_hyphen` | L4 / N575 | token right after a hyphen, dash or minus token | match | VERIFIED | 0.95 | 0.70 | 0.83 |
| `after_and` | L2 / N2197 | token right after `and` (and weaker after `&`) | match | VERIFIED | 1.00 | 0.90 | 0.95 |
| `after_in` | L4 / N1736 | token right after standalone `in` (case-insensitive) | match | VERIFIED | 0.85 | 0.90 | 0.88 |
| `after_indef_article` | L5 / N782 | token right after single-token `a` or `an` | match | VERIFIED | 1.00 | 0.90 | 0.95 |
| `after_pronoun` | L4 / N500 | token right after an English subject pronoun token | match | VERIFIED | 0.95 | 0.60 | 0.78 |
| `after_aux` | L4 / N2371 | token right after finite `have`/`be` or core modal | match | VERIFIED | 0.85 | 0.90 | 0.88 |
| `after_number` | L4 / N1965 | non-newline token right after an Arabic-digit token | match | VERIFIED | 0.85 | 0.90 | 0.88 |
| `word_continuation` | L4 / N814 | unspaced ASCII letter subword after a letter token | match | NEEDS_REVISION | 0.63 | 0.90 | 0.77 |
| `sentence_start` | L4 / N92 | non-blank token right after `.`, `?` or `!` | match | VERIFIED | 0.90 | 1.00 | 0.95 |

| Count | This study (n = 12) | Pooled with #3593 (n = 15) | Pooled distinct rules (n = 14) |
| --- | --- | --- | --- |
| Match (95% Wilson) | 12 of 12 (100%, 75.7–100.0%) | 14 of 15 (93.3%, 70.2–98.8%) | 14 of 14 (100%, 78.5–100.0%) |
| Partial / Miss | 0 / 0 | 1 / 0 | 0 / 0 |
| VERIFIED (95% Wilson) | 11 of 12 (91.7%, 64.6–98.5%) | 14 of 15 (93.3%, 70.2–98.8%) | 13 of 14 (92.9%, 68.5–98.7%) |
| VERIFIED with a *miss* | 0 of 11 (0%, 0.0–25.9%) | 0 of 14 (0%, 0.0–21.5%) | 0 of 13 (0%, 0.0–22.8%) |

- **The token check caught 6 probes in 3 sets in round 1, and 0 in round 2.** Round 1 caught a wrong split in `u00` (`poly|hed|ron`), a split period in `u05` (`' .'` + `'*'`), and a CamelCase split (`open|D|oor`) plus three rival labels in `u07`. Round 2 changed zero probes across all three sets.
- **Correcting `sentence_start`'s description turned its rating from *partial* to *match*.** On a fresh neuron (L4/N92, seed 9082), the blind judge rated the explanation *match* and the review returned VERIFIED at 0.95 balanced accuracy.
- **The one NEEDS_REVISION (`word_continuation`, L4/N814) caught over-fitted exclusion clauses.** The proposer recovered the exact ground-truth rule (*match*), but listed narrow below-line exception classes from its small test set. Those exclusions covered `non-`/`un-` prefix words, lowerCamelCase joins, short all-caps initialisms, repeated letters and accented words. The reviewer targeted each claimed exclusion, and seven fired (0.26–0.80 of max: `un|box`, `save|File`, `open|Book`, `IM|HO`, `Y|MM|V`, `z|zz|zz`, `se|ñ|or`). Six of the seven match the literal ASCII rule, and one (`se|ñ|or`) reflects mild probe generalization past ASCII. One positive holdout (`Dropbox`) stayed silent because GPT-2 encodes it as a single token.
- **Narrower intervals.** Across all 15 median-scaled context audits (pooling #3593 and #9082), VERIFIED with a *miss* is 0 of 14 (0.0–21.5%, down from 0.0–56.2% in #3593). Across the 14 distinct rules with the corrected `sentence_start` description, blind recovery is 14 of 14 matches (78.5–100.0%, up from 20.8–93.9%).

## Limits

- **Seven units.** Every interval is wide. The study shows whether the pipeline can recover a planted token detector. It does not give a rate to quote for the registry.
- **Token detectors are the easy case.** A layer-0 token detector shows its rule in its top examples. In the first study the plants that need context failed the gate. The second study (#3593) recovered three that need one step of context, but none that needs a longer span.
- **Plants are cleaner than trained neurons.** A plant fires on one rule with almost no off-rule activity. Trained neurons are noisier, so their explanations are harder to recover.
- **One proposer and one reviewer per unit.** Verdict stability (`verdict-stability.md`) shows that repeated reviews of one submission disagree on the status in a third of pairs.
- **"Inside quotes" followed straight quotes only.** Its label rule looked for `“` and `”` in each decoded token. GPT-2 splits each curly mark into two byte tokens, and neither decodes to the mark, so the rule never saw one. #9043 changed the rule to see curly marks. On the corpus, the new rule labels 12,056 tokens against the 8,491 in the screen's table. The plant's gate (0.59 and 0.50) and the screen's AUROCs come from the old rule and were not run again. The plant failed the gate and the rule failed the screen, so no audit used it. The rule text that a judge would see says only "double quotation marks".
- **One judge.** The judge's *partial* for the union is a judgement call. The page reports the explanation in full, so a reader can judge it again.

## Reproduce

```bash
uv run python scripts/ground_truth.py plant       # fit, install and gate; plan in ~/.cache/openinterpretability/p3201/
uv run python scripts/ground_truth.py scan
# a neuron-proposer answers each exchange/p3201/uXX/ev.prompt.md, measuring with scripts/measure_unit.py
uv run python scripts/ground_truth.py submit --agent-model claude-opus-5-5
# a neuron-reviewer answers each review.prompt.md
uv run python scripts/ground_truth.py measure --agent-model claude-sonnet-5-5
uv run python scripts/ground_truth.py report > docs/analyses/ground-truth-calibration.jsonl
uv run python scripts/ground_truth.py summary > docs/analyses/ground-truth-calibration.json
```

For the context study (#3593):

```bash
uv run python scripts/ground_truth.py screen --out ~/.cache/openinterpretability/p3593/screen.json
uv run python scripts/ground_truth.py plant --study context --screen ~/.cache/openinterpretability/p3593/screen.json
uv run python scripts/ground_truth.py scan --plan ~/.cache/openinterpretability/p3593/plan.json
# then submit, the token check (open-interpretability review --check-probes), measure, report and summary, each with --plan
```

For the expanded context study (#9082):

```bash
uv run python scripts/ground_truth.py screen --study context-more \
    --out ~/.cache/openinterpretability/p9082/screen.json
uv run python scripts/ground_truth.py plant --study context-more \
    --screen ~/.cache/openinterpretability/p9082/screen.json
uv run python scripts/ground_truth.py scan --plan ~/.cache/openinterpretability/p9082/plan.json
# then submit, the token check (open-interpretability review --check-probes), measure, report and summary, each with --plan
```

To fit the plants with the line at the decision point (#9080), add `--line-at-threshold --out <plan>` to `plant`.

For #15740, use a fresh worktree with the same `corpus.jsonl`. Set `HF_HOME` to the existing model cache before changing `XDG_CACHE_HOME`. Use a separate cache for each study so that `scripts/measure_unit.py` reads its fitted weights.

```bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export XDG_CACHE_HOME="$(mktemp -d)"
plan="$XDG_CACHE_HOME/openinterpretability/p3201/plan.json"
uv run python scripts/ground_truth.py plant --line-at-threshold --out "$plan"
uv run python scripts/ground_truth.py scan --plan "$plan" --unit u00
```

Repeat in a second cache with `p3593`, adding `--study context --screen <screen.json>` to the fit and selecting `u01` for the scan. Keep the plan and rule hidden from the proposer and reviewer. Use `--plan "$plan" --unit <unit>` on submit and measure. Between them, run `review --check-probes` as above after each rewrite for up to three rounds. Give a separate judge only the rule description and the submitted explanation. Save its `rating` and `judge_reason` in `judgement.json` beside the submission. From each `report --plan "$plan"`, keep the row with the selected unit name.

For the head study (#9081):

```bash
CUDA_VISIBLE_DEVICES= uv run python scripts/ground_truth.py head-plant --out ~/.cache/openinterpretability/p9081/plan.json --epochs 4 --device cpu
```

The judge's ratings are in each unit's `judgement.json`. The neurons, the plants and the gate's verdicts come from seed 3201, and from seed 3593 for the context study. A rerun on Apple's GPU gave the same plan, except that one dropped plant's gate numbers moved by about 0.0003. The agents' answers are not reproducible.
