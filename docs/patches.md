# Fix patches

A fix to a model is not a new model. It is a **patch**: a record that says how to change a base model, as a git commit says how to change a tree (#5229). The patched model is built only to run the fix's own checks, and it never enters the registry (#5220 §9.2). The code is in `openinterpretability/patches/`.

## The record

A patch lives at `wiki/patches/<model>/<id>.json`, and it is signed when written.

| Field | What it holds |
| --- | --- |
| `id` | The SHA-256 of the record without `id`, like a commit hash. |
| `base` | The base model and its revision, `<model>@<revision>`. |
| `parents` | The patches it builds on. A root has none, and a merge has two or more. |
| `registry_version` | The operation registry it needs. A reader refuses a newer one. |
| `ops` | Its declarative operations, applied in order after all its ancestors. |
| `message` | The failure it fixes, the explanation it rests on, and the method. |
| `evidence` | The fix's checks, and its `verdict`: `fixed` or `not fixed`. |
| `provenance` | Who or what wrote it, and when. |

Each operation has an `op_id`, a `type` from the registry (`patches/schema.py`), its `targets`, its `params` and an optional `gate`. Targets are names in the canonical model graph (`patches/graph.py`), such as `blocks.3.mlp.W_out` or `blocks.4.hook_resid_post`, so one patch format covers every architecture. Large tensors are kept by hash in the store beside the record evidence. A patch never holds code: a new operation type comes through a reviewed PR, and the registry's version goes up.

## Applying a patch

A patch applies through forward hooks, so the model's weights are never written and removing the patch is exact. Every op can name a gate, a part of the patch that decides at each position whether the op acts. The zero-start check runs the patch with every output scale at zero. It fails if any logit moves beyond float32 noise or is not finite.

A weight edit must have the shape of the parameter that it edits, and only finite values. Applying or exporting a patch that breaks this rule stops with an error that names the op (#15110).

Three op types read or change more than one place in the model (#5298):

- **`reft`** edits the state at one hook point inside a low-rank subspace (LoReFT). `R` and `W` have one row for each dimension of the subspace, and `b` has one value for each. The state `h` becomes `h + Rᵀ(W·h + b − R·h)`.
- **`datastore`** is kNN-LM's retrieval ([`literature/knn-lm.md`](literature/knn-lm.md)). It finds the `k` stored `keys` nearest to the state at `input`. Their stored next tokens (`values`) vote, and the vote is mixed into the output at `hook_logits`. The op's `scale` is the weight λ of the vote. A gate can keep it silent on other text.
- **`reroute`** weakens attention edges at `blocks.<i>.attn.hook_pattern`. `keys` (positions) or `key_tokens` choose what is read. `queries` and `heads` can limit where. At `scale` 1 the edges are cut, and the softmax gives their weight to the query's other edges. A model that generates with this op needs `use_cache=False`.

## The workflow

1. Write a **draft**: the record's JSON with no `id`, whose parents are already in the store.
2. Check that it is the identity at zero strength:

   ```bash
   uv run open-interpretability patch check draft.json --model EleutherAI/pythia-70m
   ```

   The command also prints the rank of each weight edit, and its Frobenius norm relative to the weights that it edits. These are information, not a limit.

3. Run the fix's own checks with the patch applied. Each one writes its result to a file, never to the registry:

   ```bash
   uv run open-interpretability answers review --claim claim.json --probes probes.json \
       --patch draft.json --evidence-out answers.json
   uv run open-interpretability explain "A week has seven days and a year has twelve" \
       --model EleutherAI/pythia-70m --patch draft.json --evidence-out explain.json
   ```

4. Seal the draft with its evidence and its verdict. This fixes its `id`, writes the record and signs it:

   ```bash
   uv run open-interpretability patch seal draft.json --evidence answers=answers.json \
       --evidence explain=explain.json --verdict fixed
   ```

   `fix record` seals the setting that a fix plan chose. When that setting is a stack of two arms, it first seals the first arm on its own. It then seals the stack as a child of it (#15079).

5. Score the patch on each capability benchmark ([`capability-benchmarks.md`](capability-benchmarks.md)), and commit the record:

   ```bash
   uv run open-interpretability capability run --benchmark lambada-openai --model EleutherAI/pythia-70m --patch <patch id>
   uv run open-interpretability capability run --benchmark arc-easy --model EleutherAI/pythia-70m --patch <patch id>
   ```

   The fix's page then shows the model's score before and after the patch. `open-interpretability check` fails when a `fixed` fix has no score for its chosen patch. A score is not a condition for `fixed`: a drop is published as plainly as a gain.

## Use a patch

There are two ways to use a patch outside this project (#13182):

- **Export the patched weights.** `patch export` bakes the patch chain into the base model's weights, at strength 1, and writes the model in the Hugging Face format. The output directory also gets the base model's tokenizer and a `patch.json` with the patch id and its base:

  ```bash
  uv run open-interpretability patch export 3fa9c1 --model EleutherAI/pythia-70m --out fixed-model
  ```

  Then `AutoModelForCausalLM.from_pretrained("fixed-model")` loads the fixed model. Only ungated weight ops (`dense_add`, `lowrank_add`, `sparse_add`, `replace` and `scale`) can go into weights. The command refuses any other op by its ref.
- **Load the model with the patch applied.** `load_patched` loads the base model and applies the patch with hooks for the `with` block. It accepts every op type that is built, and it makes no copy of the weights:

  ```python
  from openinterpretability.patches.export import load_patched

  with load_patched("3fa9c1", "EleutherAI/pythia-70m") as model:
      logits = model(input_ids=ids).logits
  ```

Each fix also has a page in the site's Fixes section (`fixes/<model>/<fix id>.html`). The page shows the problem with before-and-after outputs, the plan's frontier, the interference summary and the evidence. It also gives these two commands for its chosen patch.

Each patch has a page too (`patches/<model>/<patch id>.html`), and `patches/index.html` lists them by base model (#15079). The page shows:

- the base model, the setting, the verdict and the signer.
- the parents and the children. A patch with no parent says that it builds on the base model. A stack that was sealed before #15079 has no parents in its record. Its page shows what the stack was built from, and says that the record does not give these patches as parents.
- what the patch changes, as a diagram on the model's layers and as a table with the same content. A patch with a parent shows the change from the parent, and then the total change. A merge shows which parent each change comes from.
- the interference summary, and each fix that chose the patch.

## The units that a patch changes

A weight op names a whole matrix, such as `blocks.4.mlp.W_out`. Only its tensors say which heads or neurons it changes. The site build does not download tensors. So `patch seal` and `fix record` write a summary to `wiki/patch-units/<model>/<id>.json`, which holds the units of each weight op that the patch applies (`patches/units.py`, #15079).

- **Size.** The size of a unit's change is the norm of the change to its own weights, with the op's `scale`. The gate is not part of it.
- **Which units are listed.** A head is listed when its weights change at all. An edit of a whole matrix moves every neuron a little. So a neuron is listed when its change is at least half of the largest change of the same op (`NEURON_SHARE` in `core/analysis/patch_units.py`). The summary also counts every unit that changes at all.
- **What is not resolved.** The change that a `replace` or `scale` op makes depends on the base model's weights, which sealing a patch does not load. The page then says "units not resolved". It says the same for a patch with no summary.
- **An edited unit is not a footprint unit.** The footprint counts the units whose activations move on ordinary text, wherever the edit is.

Sealing a patch writes no summary when the model's `config.json` or a tensor is not on the machine. `open-interpretability check` then fails, and names this command, which downloads both:

```bash
uv run open-interpretability patch units 3fa9c1 --model EleutherAI/pythia-70m
```

With no id, the command writes each summary that is missing for the model.

## History and branches

- `patch log`, `patch show` and `patch diff` read the history.
- `patch branch NAME REF` moves a branch, and `--create` makes one. Each base model's `main` branch only moves to a patch whose verdict is `fixed`, so `main` is the accepted set of fixes.
- `patch merge` makes a merge. While two sides edit the same parameters, it needs a `--resolution` (#5298):

  | Resolution | What the merge does |
  | --- | --- |
  | `additive` | Sums the parents' changes. |
  | `mean` | Averages the changes from the common ancestor, as a model soup does ([`literature/model-soups.md`](literature/model-soups.md)). |
  | `weighted` | Gives each parent its own factor, with one `--weight` for each. `0.4 0.4` is a scaled sum. `1 -1` takes the second parent's change away. `1 -1 1` is an analogy ([`literature/task-arithmetic.md`](literature/task-arithmetic.md)). |
  | `ties` | Elects a sign for each weight and averages the changes that agree ([`literature/ties-merging.md`](literature/ties-merging.md)). `--keep` first trims each parent to that share of the entries that it changes. `--scale` multiplies the result. |

  For `mean` and `weighted`, replay multiplies the `scale` of each op that only some parents hold. An op that every parent holds keeps its scale. `ties` loads the base model. The merge patch drops the parents' weight ops and holds the result as `dense_add` ops. It refuses a gated weight op, whose change depends on the input.

  A merge also needs `--order` while ops that are not additive share a hook point. A merge always needs its own evidence.
- Two overlaps don't block a merge, but its message lists them. One is a unit in both sides' footprints. The other is a pair of gates that open together. `--gate-corpus corpus.jsonl` runs the merge on sample texts to find these pairs. It reports a pair when the gates open together at more than 10% of the rarer gate's open positions.
- `patch revert` makes a patch that drops chosen ops. `patch rebase` copies patches onto a new parent or base revision. Both need their evidence run again.

`read_adapter` and `write_adapter` are in the registry but not built, and `apply` refuses them by name. A `compiled` op holds its own adapters (#13748).
