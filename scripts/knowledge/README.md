# Direct edits to the Velnora associations

## Frozen benchmark v1

The [pilot](https://github.com/8W9aG/openinterpretability/issues/16325) showed why we must count losses separately from gains. This benchmark expands the fictional world to 100 assignments. Each name is a fictional identifier. A quartet shares the same task and has one assignment of each colour. Names have no intrinsic connection to their assigned colours.

The [generator](benchmark.py) fixes 20 assignments each for badge facts, partner relationships, printing procedures, routing via a destination and revised seals. Procedures and routes here have a single specified outcome. Revised seals override prior predictions. Count only errors made before editing as correctable errors. These are synthetic associations, so a correct choice can reflect chance. They do not establish that the model previously believed an obsolete real fact.

Training exposes two strings per item. The edited entities necessarily occur again at test time. We reserve one quartet per category for development measurements and four for final measurements. The groups have disjoint subjects and prompt templates. No held-out question or label enters fitting. The generator checks punctuation-insensitive duplicates, the split of every task and exact agreement with the canonical role, subject, template and answer. This catches changes to the specified semantics. It cannot certify the absence of paraphrase overlap in arbitrary text.

The eight reserved roles per subject are direct recall, paraphrase, reverse selection, application, a second colour transformation, distraction, an unrelated ball and an explicit exception. Application requires the same stored colour in a new situation. The reverse and transformation tasks require a different output. An entity shortcut can succeed on application alone. Use the paired exceptions to check that shortcut. Every intervention on the subject within a quartet changes the correct colour on otherwise identical training prompts. The choices stay in the same order.

## Reproduce the unedited scores

Run from the repository root. The cache stays outside the repository. The four one-token options use the same leading space as the logprob scorer. Their logits determine the ordering because they share a normalizer.

```sh
d=$(mktemp -d)
uv run python -m scripts.knowledge.cache "$d/base.pt"
uv run python -m scripts.knowledge.baseline "$d/base.pt"
uv run python -m scripts.knowledge.benchmark > "$d/fit.jsonl"
```

The last command exports just the 200 training prompts to the existing CLI. To fit its default low-rank comparison, use `uv run open-interpretability fix evaluate "$d/fit.jsonl" --scorer logprob --out "$d/run"`. Do not feed it the reserved prompts. Its internal round selection can see its input. The research scripts use the same questions with cached model states for controlled comparisons.

[Baseline measurements](baseline.json) give counts and descriptive 95% Wilson intervals separately for each role. Each item contributes once to an interval. Shared templates and the balanced design constrain independence. Do not count two prompts for an item as two independent measurements. The manifest hash covers sorted-key JSON with a newline per row in generation order. The choices array follows that order.

## What changed on Pythia-70M

We tested one-step updates to the final residual stream. [The comparison](run/compare.jsonl) records development totals, gains, losses, openings and per-item indicators. Each arm received the same 200 examples, one fit, at most 210,000 float32 scalars and seeds 163270 through 163272. The table sums three runs on the same 20 subjects per role. It has 60 observations per column but only 20 subjects. Losses count previously correct nearby and exception answers. Time is mean CPU fit seconds after caching. Multiply scalars by four for patch bytes.

| Arm | Scalars | Seconds | Direct | Apply | Transform | Reverse | Reword | Distract | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing MLP activations | 10240 | .048 | 60 | 15 | 15 | 14 | 12 | 15 | 21 |
| Added nonlinear units | 102912 | .143 | 60 | 9 | 15 | 15 | 15 | 12 | 18 |
| Residual depth | 4096 | .081 | 58 | 19 | 15 | 15 | 27 | 21 | 21 |
| Rank one | 1024 | .064 | 30 | 15 | 15 | 17 | 15 | 15 | 36 |
| Batch ridge | 4096 | .052 | 60 | 27 | 15 | 15 | 18 | 25 | 36 |
| Attention output | 4096 | .052 | 56 | 15 | 9 | 14 | 16 | 12 | 28 |
| Concept centroid | 102912 | .071 | 60 | 9 | 15 | 15 | 15 | 12 | 18 |
| Lexical hybrid | 108544 | .075 | 60 | 60 | 15 | 15 | 60 | 60 | 0 |

These are controlled analogues. The batch update uses a MEMIT-style simultaneous solve on one layer. The low-rank arm truncates that solve. The attention update reads the inputs to the output projection. All writes use a shared colour basis. This controls location and budget but cannot compare full multilayer algorithms or establish equal FLOPs. Random Gaussian writes have the same norm. We stopped at the first failed gate, so ordinary KL and LAMBADA retention for rejected development candidates remain unmeasured.

### Choosing an operating point

![Transfer and lost control answers](frontier.svg)

The [development sweep](run/curve.jsonl) compares rank one and the full colour subspace, gains 0.5, 1 and 2, activation cutoffs 0.55, 0.8 and 0.93 where applicable, and one or three domain filters. Width and concept overlap at 39 and 40 openings out of 160. The lexical and contextual comparisons can match all 20 direct openings, but their total opening counts do not match. The grid left 55 of 153 settings without a lost control. We ranked by fewer losses, more direct hits, more combined transfer hits, fewer parameters, higher cutoff and lower gain.

[All selections](run/choices.json) frozen at 6d5853851 used three domain filters, cutoff 0.8 and gain 0.5. On [reserved items](run/final.json), the hybrid improved direct, paraphrase, same-colour application and distraction from 19 to 80 out of 80 each. Random controls got 19–20 applications. Reverse stayed at 20. Colour transformation fell from 20 to zero. Ball controls kept 59 of 59 successes, but exceptions kept only 11 of 27. Reject the edit. The 95% Wilson intervals are 95.4–100% for 80/80, 71.9–88.2% for 70/86 retention, and 0–4.6% for 0/80.

[Removing individual units](run/first_removals.json) returns the affected answers to baseline because no two units co-activate. Ten random deletions erased 18, 23 and 25 repairs respectively. A single added subject passed in each order. At ten subjects the same mechanism lost 4, 3 and 2 protected answers. We stopped those sequences there.

## Does the model use two separate facts?

We supplied 100 subject-to-colour facts and four independent colour-to-city facts. The training set contains no subject-to-city example. Each inference uses the model's token embeddings, a causal convolution for scope, masked cosine detectors, a four-dimensional colour representation, two fitted linear maps and a residual write before final normalization. One projection maps each subject to colour. Another maps colour to city. The branch never reads the benchmark or a database at inference. Disable the hooks to remove it. Use complete sequences with the KV cache off.

This architecture supplies substantial prior information. The task words dispatch, delivery and shipping select the second projection. The subject must appear at a supported position. A subject alone cannot predict the new city across reassigned worlds. The test demonstrates composition inside an added associative branch. It does not demonstrate spontaneous reasoning in native model layers, unrestricted phrasing, free generation or real-world factual correction.

[The first composition](run/pair.json) improved both destination templates from 25 and 26 to 100 each. It also dropped 20 old transformation answers. We restricted carry from the preceding position to a question mark, froze new weights at e36625346 and scored [three new worlds](run/strict.json) with two different destination templates. City assignments and subject colours were both resampled. The prompts stayed constant across these worlds. Each seed therefore measures a different assignment as well as a different feature mask.

| Assignment | Unedited direct | Unedited parcel | Unedited address | Edited per role | Units necessary for both destination answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| 163300 | 22 | 25 | 27 | 100 | 55 |
| 163301 | 18 | 25 | 26 | 100 | 56 |
| 163302 | 29 | 25 | 22 | 100 | 61 |

[Direct](run/direct.json) uses the held-out wording with each new world's colours. In the records, first denotes fitted recall. The original field always scores against the old world, so changed assignments are intentional conflicts. Use only invariant controls and the unchanged transformation predictions from that field for fresh-world safety. Each role has 100 subjects. Wilson intervals for 100/100 are 96.3–100%. Even on the easier destination template there were at least 73 paired gains and no losses per world. Cycling the colour coordinates at equal norm scored zero on all 300 subject questions. Both link removals returned destination accuracy to baseline. Removing the second link preserved colour recall. Turning off retrieval restored all original choices.

The necessary_both arrays list zero-based subject indices in manifest order. Removing the corresponding single detector erased two previously correct destination answers. Removing an unrelated one lost none. Two successive corrections each changed only the selected subject's three predictions. Reverting restored them. Deleting one repaired direct answer returned it to baseline without affecting the other 99. [A separate MPS process](run/replay.jsonl) loaded all six patches, reproduced each choice and recovered bitwise equal four-option logits after removal.

### Interference and size

The strict branch has 66,464 float32 scalars (265,856 bytes). The [safety bounds](run/safety.json) cover every position including padding, with the same scope weights for all 70M patches. The highest scores were 0.366 on 32,768 ordinary tokens, 0.431 across 5,153 LAMBADA sequences and 0.281 over 5,642 ARC option sequences, rounded up. All fall below even the original 0.8 cutoff. The strict cutoff is 0.97. Consequently these samples have zero openings, exactly zero KL, no lost LAMBADA answers, no net change and no closed-gate leakage. A final residual addition leaves every native MLP activation unchanged on fixed inputs. This implies zero flips for explanations tested on those activations. No claim covers changed future generated contexts.

The strict branch also stayed closed at 200 protected answer positions, retaining 98/98 prior successes (95% interval 96.2–100%). The observed rate passes the threshold. The lower confidence bound does not establish 99% population retention. All 25 correct transformation choices survived. A diagnostic in the original world gave 100/100 direct, 39/100 reworded, 83/100 application and only 23/100 distractor answers. Scope matching remains brittle.

The three insertion orders retained 3/3, 30/30 and 300/300 answers after 1, 10 and 100 active subjects. Each prefix used the same preallocated tensors and matched a batch installation exactly. The cumulative records include insertion plus cached scoring time. The last step took 0.059–0.099 seconds. Treat subjects as units. At 1, 10 and 100 successes out of as many subjects, Wilson lower limits are 20.7%, 72.2% and 96.3%. At 1,000 and 10,000 subjects just the key rows would require 512,000 and 5,120,000 scalars respectively. We stopped at the budget.

### Reproduce the study

Use the corpus pinned by the ARC study and the same evaluation datasets. The first command writes a new directory. The second independently loads the base model and applies the saved tensors inside full forward passes. The script produces experimental patches outside the production CLI. The existing fix command remains the baseline interface.

```sh
uv run python -m scripts.knowledge.study "$d/base.pt" "$d/study" corpus.jsonl
uv run python -m scripts.knowledge.replay "$d/study" --device mps
uv run pytest tests/test_knowledge.py
```

The saved 70M tensors can also be replayed by substituting scripts/knowledge/run for the scratch directory. CPU is the default. Elapsed times and floating-point rounding vary by device.

## Scaling the frozen two-link branch

We used the same three counterfactual worlds and the same trained-branch architecture on each larger base model. Each model supplied its own token embeddings, final normalization weights and output basis. The cutoff, feature sampling, gain, prompts and budgets stayed fixed. Each run used full forward passes with MPS, float32 and no KV cache. The fit time below includes model loading, scope checks, evaluation and rollback. RSS is the process high-water mark in MiB on macOS. It excludes some device allocations. System contention varied, so these times cannot predict throughput.

| Model | Patch scalars | Fit run (s) | Fresh replay (s) | Fit RSS (MiB) | Highest scope score | Direct baseline | Parcel baseline | Address baseline |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| [EleutherAI/pythia-160m](run/pythia-160m/) | 99488 | 264 | 143 | 1491 | 0.4205 | 25, 23, 23 | 25, 25, 25 | 22, 22, 24 |
| [EleutherAI/pythia-410m](run/pythia-410m/) | 132512 | 112 | 115 | 2883 | 0.4273 | 26, 26, 26 | 25, 24, 25 | 21, 29, 21 |
| [Qwen/Qwen2.5-0.5B](run/Qwen2.5-0.5B/) | 116000 | 61 | 76 | 3429 | 0.4803 | 22, 24, 23 | 23, 24, 27 | 23, 24, 23 |
| [Qwen/Qwen2.5-1.5B](run/Qwen2.5-1.5B/) | 198560 | 120 | 124 | 5343 | 0.4817 | 18, 18, 22 | 24, 25, 26 | 26, 29, 26 |

The three numbers in each baseline column follow seeds 163300, 163301 and 163302. Each uses 100 subjects. The edited branch got 100/100 per column and seed with zero losses. Each separate projection test also got 4/4 colour-to-city mappings. The independent replay repeated every choice and removing the patch restored all four candidate logits bit for bit. A third pass used held-out direct questions. Disabling either link restored the original city logits exactly. Suppressing the second link left direct answers intact. The numeric data are in each model directory under fit.json, replay.json and transfer.json. The first two files use fitted first-link prompts. The third uses reserved direct prompts.

All three safety ceilings in each run stayed below 0.97. On the evaluated samples this implies zero ordinary KL, zero open positions, no leakage, 100% LAMBADA retention and zero net change. At the answer positions of all 300 nearby, exception and transformation questions, the key activations were zero. All correct answers there survived. Fixed-input native neuron responses are identical by construction. The same caveats about lexical cues, constrained answers and sample size still apply.

For hidden size H and N subjects, the stored weights here take (29 + N) × H + 4N + 16 float32 scalars, including four colour keys and the scope filters. One more subject needs H + 4 scalars if the branch grows dynamically. The 70M insertion experiment used preallocated storage. The next listed model, Qwen2.5-3B, has H = 2048. The 104 key rows alone would cost 212,992 scalars. We stopped before loading its weights. The limit is a study budget. It establishes no intrinsic limit of that model.

For each row, set model to its Hugging Face identifier and use a separate empty directory. These commands refuse a failing scope check, accuracy regression or mismatched replay.

```sh
model=EleutherAI/pythia-160m
folder="$d/${model#*/}"
uv run python -m scripts.knowledge.scale "$model" "$folder" corpus.jsonl --device mps
uv run python -m scripts.knowledge.scale "$model" "$folder" corpus.jsonl --device mps --replay
uv run python -m scripts.knowledge.transfer "$folder" --device mps
```

[CounterFact lexical routing and same-subject controls](counterfact.md)
