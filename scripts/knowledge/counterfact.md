# What does the CounterFact lexical baseline preserve?

This experiment measures the final next-token prediction on Pythia-70M. All
100 edits are available at once. An external string matcher chooses a direction
for the final residual. This is a control for internal routing experiments.
No native model weights change.

## Reproduce

Run from the repository root in the project Python environment.

```sh
curl -fL https://rome.baulab.info/data/dsets/counterfact.json -o /tmp/counterfact.json
python -m scripts.knowledge.counterfact /tmp/counterfact.json /tmp/replay.json
cmp scripts/knowledge/run/counterfact.json /tmp/replay.json
python -m pytest -q tests/test_counterfact_pilot.py
```

The runner checks the source SHA-256 and pins the checkpoint revision.
It takes the first 100 distinct subjects with different single-token old and
new targets after a leading space, ending at case 125. It learns suffixes from
the last 5,000 records with these subjects excluded. Paraphrases can share
templates with these records. Reserve fresh subjects and whole wording families
for claims about unseen templates.

For each prompt, take the longest whole subject match. Exact matching requires
the original prompt. Name matching requires just the subject. The gated method
accepts exact matches or a suffix associated with the requested relation. Add
the centered target unembedding row scaled elementwise by the final norm
weight before centering and normalized to length 80 before the final norm.
The unmodified residual must reproduce the base model output.

## Reading the output

Each record contains the source case, prompt kind, three zero-based route
indices (-1 means abstain), the new token ID, pairwise wins over the old
target and vocabulary argmax IDs. Scores use base, exact, name and gated order.
A changed prediction measures instability. It need not be an error.

The pilot includes two generic prompts per subject. Two additional prompts
per subject ask for another attribute, such as a surname or latitude, with
the subject followed by “is”. They are synthetic stress tests. Some entities
have no well-defined answer to the alternate question. We score preservation
against the original model, without assuming that answer was correct.

## Results

All 1,500 original decisions matched the pilot. Each cell gives the number
of new-target pairwise wins, then new-target top-1 predictions, then changes
in top-1 relative to the unedited model. For controls the final count matters.

| Prompts | Base | Exact | Name | Gated |
| --- | --- | --- | --- | --- |
| Direct (100) | 28 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Paraphrases (200) | 55 / 0 / 0 | 55 / 0 / 0 | 200 / 200 / 200 | 200 / 200 / 200 |
| Neighbors (1,000) | 253 / 0 / 0 | 254 / 0 / 1 | 255 / 0 / 5 | 255 / 0 / 5 |
| Generic (200) | 46 / 0 / 0 | 46 / 0 / 0 | 200 / 200 / 200 | 72 / 38 / 38 |
| Alternate attributes (200) | 49 / 0 / 0 | 49 / 0 / 0 | 200 / 200 / 200 | 102 / 76 / 76 |

Manual overlap audit of zero-based record positions found another active
edit for exactly the requested subject and relation in each changed neighbor.
Positions 426 and 429 ask about Ferrari F40 (P176), 609 about Anaal Nathrakh
(P740), and 863 and 1104 about Saint Petersburg and Beirut (P190).
Removing those five yields 995/995 unchanged neighbors. The same adjustment
does not apply to the generic or alternate-attribute controls. The gated
method preserves 81% and 62% respectively. An ending such as “is” can
satisfy the suffix match even when the preceding relation has changed.
The design has only 100 subjects and cannot establish 99.9% preservation.

## What can the last position tell us about the request?

Run the following after downloading the same snapshot. Keep the intermediate
tensor cache local.

```sh
python -c 'from scripts.knowledge.relation import extract; extract("/tmp/counterfact.json", "/tmp/features.pt")'
python -c 'from scripts.knowledge.probe_relations import report; report("/tmp/features.pt", "/tmp/probe.json")'
cmp scripts/knowledge/run/probe.json /tmp/probe.json
```

The probe uses 24 new subjects for each of birthplace, citizenship, native
language and occupation. Each person has four questions per form. One asks
for the edited relation and three ask for other relations. The first 48
subjects supply two training forms. The next 16 supply one development form.
The remaining 32 supply two unseen forms. All 96 names are enrolled in
neutral prompts for retrieval. Only the classifiers have disjoint training
and test subjects. These questions use controlled templates and real names.

We fit kernel ridge regression with penalty 0.1 to normalized, training-centered
final-position features in float32. We retrieve subjects by cosine similarity
after centering on the gallery. We select the most joint successes on development,
then most relations, then the earliest layer. Blocks four and six tied on
2/64 joint and 48/64 relation successes. We use block four.

| Held-out method | Relation / 256 | Subject / 256 | Both / 256 |
| --- | --- | --- | --- |
| Last position | 194 | 17 | 13 |
| Shuffled labels, seed 16341 | 106 | 17 | 5 |
| Binary token presence | 158 | 256 | 158 |

Birthplace was confused with citizenship 30 times. Citizenship was confused
with birthplace 23 times and with language nine times. Language and occupation
had no errors. The embedding alone already scored 48/64 relations on development.
Final words are informative. The single shuffle and few templates cannot
establish semantic decoding. The final position is a poor key for the subject
under this retrieval rule. Test the whole sequence next. See
[the split, layer counts and confusion matrices](run/probe.json).

## Does pooling recover identity?

```sh
python -c 'from scripts.knowledge.gate import run; run("/tmp/features.pt", "/tmp/gate.json")'
cmp scripts/knowledge/run/gate.json /tmp/gate.json
```

We enroll only the 32 test subjects here, down from 96 in the probe. We
sum Pythia input embeddings, find the nearest centered neutral subject
prototype and classify the relation with the same ridge procedure. The neural
gate receives vectors, with the enrolled relation encoded by gallery index
modulo four. Query order is immaterial. The lexical controls receive the
prompt. The sum remains sensitive to vocabulary and ignores word order.
These are the same two evaluation forms as the probe, plus a training
form with test names. Treat them as development evidence from this point.

| Method | Writes | Direct / 32 | Reworded / 64 | Changed controls / 288 |
| --- | --- | --- | --- | --- |
| Base | 0 | 0 | 0 | 0 |
| Exact | 32 | 32 | 0 | 0 |
| Name | 384 | 32 | 64 | 288 |
| Name plus training suffix | 192 | 32 | 16 | 144 |
| Pooled | 103 | 32 | 58 | 13 |

All routes retrieved the correct subject 384 times. The neural gate opens
when the predicted relation equals the enrolled one. Citizenship was called
birthplace 16 times, with zero errors in the reverse direction. The suffix
baseline uses the name and all text after it in either training form.

At 32 writes per method, exact gave 32 direct and zero reworded hits,
name gave 4 and 4, suffix gave 5 and 3, and pooled gave 25 and 7.
Exact and pooled preserved all controls. The other two changed 24 each.
This separate budget comparison ranks neural scores for the enrolled
relation or binary lexical decisions, breaking ties with seed 16342.
It requires the whole batch. See [raw counts](run/gate.json).

## What do explicit negative examples buy?

This ablation returns to the 16 development subjects. Each of four binary
ridge regressions uses positives for its relation. The first penalty fits
zero on other relations for the same people. The second fits zero on
surname and birth-date questions. Both types use the 48 training subjects.
The fixed cutoff is 0.5. The final write and enrollment method are unchanged.

| Penalties | Direct / 16 | Reworded / 16 | Changed / 160 | Mean forward KL |
| --- | --- | --- | --- | --- |
| Neither | 16 | 7 | 2 | 0.13732 |
| Unrelated only | 16 | 5 | 0 | 0 |
| Same person only | 16 | 3 | 0 | 0 |
| Both | 16 | 1 | 0 | 0 |

Controls include 96 wrong-relation requests and 32 questions about year
of birth or place of death for enrolled people. The remaining 32 use
the same questions for unenrolled training people. Both changes occurred
in that last group. The year wording overlaps semantically with date
training. Zero KL here means no protected writes on this small panel.
The results do not establish a safe general operating point.

```python
import torch
from scripts.knowledge.relation import MODEL, REVISION, AutoModelForCausalLM, AutoTokenizer
from scripts.knowledge.protect import run

model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION).float().eval()
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
cache = torch.load("/tmp/features.pt", weights_only=True)
run(model, tok, cache, "/tmp/protect.json")
```

Compare [the saved counts](run/protect.json) with a tolerance of 0.0001
for KL. The first bit names the same-person penalty and the second the
unrelated penalty.

## Selection on development prompts

With the same model, tokenizer and cache as the ablation, run the following.

```python
from scripts.knowledge.select_gate import run

run(model, tok, cache, "/tmp/selection.json")
```

Each penalty takes values 0, 0.1, 1 and 10. Compare the full four-column
gate with its rank-two truncated SVD. Count only gate coefficients, excluding
the common center, gallery and writer. A factored rank-two gate would use
1,032 scalars. The sweep multiplies the factors for scoring. Test 21 cutoffs
from 0 to 1 by 0.05 and always abstaining. Among 704 settings, 18 distinct
metric tuples survive dominance filtering.

Select by increasing control changes, decreasing direct hits, decreasing
transfer hits, increasing gate size, then increasing control KL. Keep the
first exact tie. [The selected rule](run/selection.json) uses no same-person
penalty, unit unrelated penalty, all 2,048 coefficients and cutoff 0.4.
It retains 160/160 controls with zero KL, 16/16 direct and 8/16 reworded
answers. The best transfer point recovers 15/16 with 32 changes.
No setting meets all targets. Freeze the selected rule for external testing.
A sample of 160 controls is insufficient to demonstrate 99.9% preservation.

## Transfer to separate subjects and templates

Download [zsRE MEND evaluation](https://rome.baulab.info/data/dsets/zsre_mend_eval.json)
to /tmp/zsre.json. Use the model, tokenizer and probe cache from the ablation.

```python
from scripts.knowledge.evaluate_gate import run

run(model, tok, cache, "/tmp/counterfact.json", "/tmp/zsre.json", "/tmp/validation.json")
```

We freeze the four-relation rule and replace its gallery. Exclude all names
from the CounterFact pilot prefix, lexical calibration tail and 96-person probe.
From 21,919 records we require distinct single-token targets, the four supported
relations, distinct direct and paraphrase prompts and new normalized wording.
Compare whole prompts and subject-to-end suffixes with the probe forms after
replacing names and removing punctuation. This tests unseen strings, with
possible overlap in word choice and in the earlier lexical control.
Of 1,377 eligible people take the first eight per relation.
Each person supplies a separate height prompt for locality.

| Method | Direct top 1 | Reworded top 1 | New beats old, direct | New beats old, reworded | Height changes | Height KL |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 0/32 | 0/64 | 9/32 | 24/64 | 0/32 | 0 |
| Frozen gate | 12/32 | 20/64 | 18/32 | 38/64 | 0/32 | 0 |
| Native | 15/32 | 15/64 | 30/32 | 46/64 | 32/32 | 3.062 |

The native fit uses two known forms per relation per person. Of 256 prompts,
the teacher writes on 64. Regress the teacher additions on the final MLP
post-GELU activations with a ridge penalty of 0.001 times the mean Gram
diagonal. Add the resulting dense change to the existing output projection.
All 1,048,576 scalars changed. Save and reload in a temporary directory,
check weights exactly and evaluate without hooks. Restore the original
projection and verify exact base logits. The native edit fails locality.

For zsRE the source template must match one supported relation and name
the subject. Exclude known subjects, including the new CounterFact panel,
and empty or already accepted alternate answers. We find 701 distinct
eligible subjects among 19,086 rows and take the first eight per relation.
The target is the full space-prefixed alternate token sequence. We compare
the greedy prefix at its length without requiring a stop token. Only the
first token can receive a write. Base scores zero on both question sets.
The gate scores 8/32 direct and 11/32 rephrased. This includes 3/11 and
2/11 multi-token hits respectively. No paired locality top token changed.

[Validation results](run/validation.json) list source indices, relation
counts and 95% percentile intervals over 2,000 resamples of subjects.
Each score stores hits, total and lower and upper proportions. With zero
observed errors these intervals collapse. They cannot establish safety
on the population. Repeated wording also limits extrapolation.

## MQuAKE propagation

Download [MQuAKE-CF-3k](https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k.json)
to /tmp/mq.json. Use the same model, tokenizer and cache.

```python
from scripts.knowledge import hops, thin

hops.run(model, tok, cache, "/tmp/mq.json", "/tmp/hops.json")
thin.run(model, tok, cache, "/tmp/counterfact.json", "/tmp/zsre.json", "/tmp/thin.json")
```

Only 163 of 3,000 chains had every requested relation in scope. Each
had one required rewrite. Test each separately with 31 inactive gallery
entries. Compare against removing that edit. Score greedy canonical answer
prefixes without aliases or a stop-token requirement, as in the zsRE pilot.
All original target scores were zero.

| Hops | Cases | Edited intermediate | Other intermediate | Final questions | Final gate activations |
| --- | --- | --- | --- | --- | --- |
| 2 | 131 | 90/131 | 0/131 | 5/393 | 276 |
| 3 | 10 | 8/10 | 0/20 | 0/30 | 3 |
| 4 | 22 | 16/22 | 0/66 | 0/66 | 3 |

All five newly successful final prompts came from cases 40 and 403.
The requested write supplies the first token of “Czech Republic”.
The final answer is “Czech”. A direct write explains all five successes.
There is no evidence of multi-hop propagation. [Per-question results](run/hops.json)
preserve source order within each case. These are conditional results on
5.4% of cases. No supported chain tests several concurrent rewrites.

## Sparse native edits

Use the same 256 fitting requests as the dense experiment. Sort the final
MLP columns by descending norm of the dense change. Refit on nested
powers of two from 1 through 2,048. Compare a random permutation with
seed 16350. Every trial restores the original weights. We verify base
logits after all removals and independently reload the eight-column fit.

| Ranked columns | Changed scalars | Direct / 32 | Reworded / 64 | Control changes / 32 |
| --- | --- | --- | --- | --- |
| 1 | 512 | 3 | 2 | 2 |
| 2 | 1,024 | 3 | 4 | 1 |
| 8 | 4,096 | 3 | 8 | 4 |
| 32 | 16,384 | 5 | 10 | 30 |
| 64 | 32,768 | 9 | 14 | 32 |
| 2,048 | 1,048,576 | 15 | 15 | 32 |

None of the 24 fits preserved all controls. Random support at 32
columns gave 6 direct hits, 5 transfers and 2 changes. Ranking by
magnitude is unreliable. Remove neuron 1027 from the eight-column fit
and direct hits drop from three to zero. Remove 410 instead and
control changes rise from four to 13. [Every trial](run/thin.json)
includes the changed float32 value bytes without indices or serialization overhead.

## Matched native editing and premise swaps

Use a separate Pythia-70M float32 instance for the timed study. It
disables parameter gradients between fits. The evaluator restores each
modified matrix and checks all base logits after every method.

```python
from scripts.knowledge import deductions, matched

deductions.run(model, tok, cache, "/tmp/counterfact.json", "/tmp/deductions.json")
matched.run(model, tok, cache, "/tmp/mq.json", "/tmp/matched.json")
```

Choose the first eight two-hop citizenship cases with a one-token rewrite
distinct from the first token of the final answer. All methods see the
same direct prompts in source order. The comparison uses one context
and 40 optimizer steps per fact for ROME, MEMIT and Adam fine-tuning.
Ridge is closed form and fits just the same eight positives. This differs
from the earlier 256-prompt fit. Time the fits separately from shared
second moments on the first 2,048 training tokens and scoring.

Use the repository single-fact solver. ROME uses layer 3, zero damping
in the update and the output cap. MEMIT uses layers 1–3, damping 100
and the hidden cap. Fine-tuning uses Adam at 0.001 on the final MLP
output projection. Each method edits one shared model sequentially
except for the joint ridge solve. These are CPU pilots with fixed step
budgets. Timings depend on concurrent workloads.

| Method | Direct / 8 | Question / 8 | Changed / 8 | Control KL | Two-hop / 24 | Fit seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 0 | 0 | 0 | 0 | 0 | 0 |
| Ridge | 8 | 2 | 8 | 14.16 | 0 | 0.10 |
| Adam | 1 | 1 | 8 | 42.70 | 0 | 19.65 |
| ROME | 3 | 0 | 8 | 3.78 | 0 | 204.71 |
| MEMIT | 7 | 0 | 3 | 0.72 | 0 | 81.41 |

The shared moment build took 7.03 seconds. See [intervals and timings](run/matched.json).
None qualifies for deployment. Eight cases cannot establish a stable method ranking.

For an independent deduction check, assign eight fresh people alternately
to Spain and Italy and then swap those assignments. Supply a badge
mapping in context with either red and blue or cat and dog. Reverse each
mapping independently. The two question forms contain no answer.
Never fit a person-to-badge mapping. The badge tokens differ from both
country tokens. The same frozen gate gets one opportunity to write a country.
For each rule and mapping we remove the write and independently omit the rule.

Neither mapping family produced any correct vocabulary argmax in the
128 complete trials. There were also zero hits with either premise absent.
For red and blue, changing the assigned country never changed the forced
choice. For cat and dog it changed 23/32 choices with the rule and 32/32
without it. A forced choice can move without deduction. In the
[raw predictions](run/deductions.json), rows give no edit, original
assignment and reversed assignment. Within each row the two forms
alternate for each subject.

## Use the existing fix selector

Run the following from the repository root. Supply a new path for the
plan. The first command returns nonzero when nothing qualifies. Its
dry-run plan remains available for inspection.

```sh
python -m scripts.knowledge.fix_plan scripts/knowledge/run/matched.json /tmp/edits.jsonl
open-interpretability fix frontier /tmp/edits.jsonl --floor 0.95
```

[This export](run/rejected.jsonl) marks all four settings as controls, so the
selector prints `chosen: None`. A floor alone would let the selector
fall back to the knee. Each row records failed or missing constraints.
Require at least 99% direct, 95% reworded and 90% two-hop accuracy.
Allow at most 0.1% same-subject changes, 0.1% unrelated changes and
0.1 percentage point general accuracy loss. Supply each metric as
an integer count and denominator. For general loss use the nonnegative
net drop in correct answers on a fixed panel, divided by panel size.
The matched pilot lacks the last two measurements and fails measured
constraints as well.

This adapter exports a comparison plan only. It cannot modify a model
or authorize promotion. Keep the checkpoint save, reload and rollback
tests above separate from plan export. No editor qualified for deployment.
Use the remaining scaling experiments only to characterize failure modes.

## Capacity and architecture

These are offline tests of the research gate. No method passed the
deployment criteria. Run each checkpoint in a separate process on Apple
Metal. The implementation uses half-precision weights, scaled dot-product
attention, float32 fitting and explicit checks for nonfinite values. We
discarded an earlier eager-attention run with nonfinite activations.

```sh
for i in 0 1 2 3 4 5
do
  python -c "from scripts.knowledge import portable as p; p.run(list(p.MODELS)[$i], 'mps', '/tmp/counterfact.json', '/tmp/model-$i.json')"
done
python -c "from scripts.knowledge.stream import run; run('/tmp/counterfact.json', '/tmp/stream.json', 'mps')"
```

Keep the exact validation subjects, questions and training forms. Refit
the same rule to each embedding space. No alternate answer split across
several tokens on this panel. [The six reports](run/portable/) list
revision, weight bytes, gallery size and elapsed time including loading.
All six base models scored zero and all retained 32/32 height predictions.

| Model | Subject / 128 | Direct / 32 | Paraphrase / 64 |
| --- | --- | --- | --- |
| Pythia-70M | 124 | 12 | 20 |
| Pythia-160M | 122 | 11 | 21 |
| Pythia-410M | 121 | 10 | 25 |
| Qwen2.5-0.5B | 116 | 11 | 24 |
| Qwen2.5-1.5B | 117 | 11 | 23 |
| Qwen2.5-3B | 118 | 11 | 24 |

For the separate Pythia-70M capacity test assign one of four relations
and one of four corresponding values to each of 10,000 numbered names.
These are synthetic associations. Training is frozen. The only cumulative
state is an append-only gallery, so prefixes exactly represent successive
insertions. Every checkpoint tests every active subject and replaces the
oldest target temporarily. All eight replacements reached the new token.
The same-person control asks for the next relation in cyclic order.
The 100 visitor controls use unseen identities.

| Load | Direct, both orders | Transfer, A / B | Same-person changes, A / B | Visitor changes, A / B |
| --- | --- | --- | --- | --- |
| 10 | 10 | 9 / 7 | 0 / 0 | 0 / 49 |
| 100 | 100 | 71 / 79 | 0 / 0 | 16 / 4 |
| 1,000 | 1,000 | 704 / 682 | 0 / 0 | 6 / 27 |
| 10,000 | 9,968 | 6,885 / 6,885 | 11 / 7 | 26 / 26 |

[Orders 16353 and 16354](run/stream.json) retained all previous direct
successes at each next checkpoint. At 10,000 the gallery requires
20,640,000 logical bytes for float32 keys and two int64 labels each.
The last sweeps took 49.5 and 138.7 seconds, including evaluation.
Only 9,967 direct identities were correct. Retrieving a different person
with the same target can still score a hit. The nearest-key rule has no
out-of-gallery rejection test. The visitor failures rule out safe scaling.

## Largest local checkpoint

Llama 3.1 8B was the largest complete local base checkpoint tested.
Its half-precision weights used 16,060,522,496 bytes. Run on Metal with
local access to that model and the same three source files.

```python
from scripts.knowledge.largest import run

run("/tmp/counterfact.json", "/tmp/zsre.json", "/tmp/mq.json", "/tmp/largest.json")
```

Use the previous 32-subject panels and the same 163 supported chains.
No load passed the full safety criteria. We therefore test the research
panels only. [Raw results](run/largest.json) give the revision and all
869 chain decisions, including intermediate questions.

| Panel | Base | Edited |
| --- | --- | --- |
| CounterFact direct | 0/32 | 10/32 |
| CounterFact paraphrases | 0/64 | 23/64 |
| zsRE direct | 0/32 | 12/32 |
| zsRE rephrased | 0/32 | 11/32 |
| MQuAKE rewritten intermediate | 0/163 | 122/163 |
| MQuAKE other intermediate | 53/217 | 53/217 |
| MQuAKE final | 0/489 | 4/489 |

All four final hits are again cases 40 and 403. No new hit required
a different first token from the requested write. Both longer chain
groups scored zero. All 64 CounterFact and zsRE controls retained
their original top token.

Using the CounterFact gallery, check the gate at each ARC-Easy answer
boundary. The final residual can change only the first answer token.
The gate opened on five of 2,376 questions. Recompute summed option
log probabilities for those five. None changed choice. The remaining
2,371 receive identical logits by construction. The accuracy change
is zero percentage points on this panel. Eight forced interventions
also left the subsequent unmodified logits exactly unchanged.
These results support reversibility, with limited transfer and no
demonstrated multi-hop deduction. Keep production promotion disabled.
