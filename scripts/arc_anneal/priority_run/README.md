# Can an interference-first ARC repair generalise on Pythia-70M?

**The edit repaired every fitted answer under the original scoring rule.
It failed the independent zero-loss test.** On ARC-Challenge it broke
three correct answers and fixed one. None of the 24 fresh paraphrases
activated the edit. Keep the checkpoint experimental.

[Selection](selection.json) chose all three detector banks and a +0.2
bias shift after the projection. The 2,124 extra neurons preserved
all 890 original successes and repaired 1,486 errors. With the
standard score **without a newline**, accuracy went from 893 to
2,294 out of 2,376 (96.5%). The perfect fitted result depends on
the scoring rule. It is not a held-out benchmark score.

| Evaluation | Questions | Base right | Edited right | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Easy fitted test | 2,376 | 890 | 2,376 | 1,486 | 0 |
| Nearby ARC-Easy development | 1,411 | 524 | 526 | 2 | 0 |
| LAMBADA development | 1,000 | 221 | 221 | 0 | 0 |
| Earlier wording development | 500 | 186 | 271 | 85 | 0 |
| Remaining earlier wordings | 1,876 | 713 | 940 | 227 | 0 |
| Fresh paraphrases | 24 | 6 | 6 | 0 | 0 |
| ARC-Challenge after stem exclusions | 1,169 | 206 | 204 | 1 | 3 |
| Reversed physics questions | 24 | 12 | 12 | 0 | 0 |
| Remaining LAMBADA | 4,153 | 950 | 950 | 0 | 0 |

The last five rows were outside this search. The 227 additional
successes all came from questions the original model got wrong in
their fitted form. Moderate wording changes retained some repairs,
but the new paraphrases and physics problems showed no gain. The
branch changed 14 prefix states on Challenge and none on either
LAMBADA split. Four discordant Challenge results are too few to
estimate a population effect reliably. Three observed regressions
are enough to fail a strict requirement of zero losses.

The [paired results](validation.json) include a correctness bit per
question in panel order. Scores from the exported checkpoint matched
the cached edit on every target decision. Reversing option scores
left the target count unchanged. After removing the branch from the
reloaded model, all target token log probabilities matched the base
model bit for bit. We retained the first frozen selection for this
evaluation and did not tune the edit on these failures.

## How we selected the edit

We used the [three saved fits](../../../papers/arc-annealing/guard.safetensors)
from the [full ARC experiment](../../../papers/arc-annealing/README.md).
Each adds 708 neurons in parallel to the final MLP of EleutherAI/pythia-70m.
They were trained on answer tokens from the ARC-Easy test set.
A correction therefore stores information about the supplied answers.
There was no separate extraction of science facts or reasoning steps.
The exported model runs without an answer table, reader or prompt classifier.

The first screen used each bank individually and all three together.
We added −0.2, 0 or +0.2 to the detector biases. For each bank we
halved the original output weights for JumpReLU. We averaged writes
when using three banks. The unedited model competed with all 12 edits.
We ranked candidates by these criteria, in order.

1. Minimise the number of correct answers lost across the original
   2,376 targets, the existing 1,411 nearby ARC-Easy train and validation
   questions, and the first 1,000 LAMBADA examples. A gain never offsets a loss.
2. Maximise correct answers on all 2,376 original questions.
3. Maximise correct answers on the first 500 earlier wording variants.
4. Prefer fewer banks, then a smaller absolute bias shift. Exact ties
   keep the first configuration in the [search](../priority.py).

[Every initial edit](initial.json) lost at least one nearby answer.
The best complete fit gained six answers there but lost one. The rule
therefore picked the unedited model. We then added a second search
before evaluating transfer. For each neuron that fired on a nearby
prefix, we solved a minimum-norm least-squares problem. We asked for
zero change on its active fitted inputs and a new preactivation of
−0.05 on the nearby inputs that opened it. We changed only that
neuron's input weights. The [projection](../constrain.py) uses no nearby
answer labels. We scored all candidates again because these constraints
can conflict or create new openings. This makes nearby questions
development data. They cannot establish independent safety.

## What the scores mean

ARC scores sum log probabilities of every option token and a final
newline. The standard comparison omits that last term. The model
sees one option at a time. Reversing the order of the resulting scores
tests tie-breaking only. It cannot measure sensitivity to the order of
choices printed together in a prompt. LAMBADA requires greedy agreement
on every answer token. Losses count previously correct answers that
became wrong. Unchanged accuracy does not guarantee unchanged logits.

We [excluded matching stems](../transfer.py) across all three Easy
splits before scoring Challenge. Case, whitespace and punctuation do
not affect this check. We reused the previous Challenge test set and
the [reversed physics questions](../physics_testbed.py). These were
outside selection here but had been measured in earlier studies.
The remaining 1,876 earlier wording variants include simple instruction
prefixes. For a stronger check we wrote [24 new paraphrases](paraphrases.txt)
from stems alone, in order, starting at offset 500. Both wording tests
keep the original options. The new paraphrases overlap the 1,876
in source questions, so their results should stay separate.

## Reproduce

Run from the repository root with the project environment and a fresh
working directory. This run used float32 on MPS. The code checks the
source dataset hashes. The two passes share local base states. Keep
that directory specific to this checkpoint and run.

```bash
export work=$(mktemp -d)
url=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
curl -fLsS "$url/ARC-Challenge/test-00000-of-00001.parquet" -o "$work/test.parquet"
python - <<'PY'
import os
from pathlib import Path
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.arc_anneal.priority import select
from scripts.arc_anneal.priority_eval import validate

folder = Path(os.environ["work"])
runner = _load_runner(MODEL, "mps", "float32")
runner.model.eval().requires_grad_(False)
select(runner, folder)
(folder / "selection.json").rename(folder / "initial.json")
select(runner, folder, project=True)
validate(runner, folder)
PY
```

The local checkpoint includes the tokenizer and the full widened
model. Use [reload_export](../full_export.py) to load it. The
[validation script](../priority_eval.py) replays all fitted prompts
from the exported model and removes the added branch for rollback.
For the other panels it reads the exported weights and recomputes
the final block's contribution and vocabulary projection wherever
the branch changes the residual. The original model remains intact.
