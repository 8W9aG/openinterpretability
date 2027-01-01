# Why some stored sister references don't reproduce

[`rotation-formula.md`](rotation-formula.md) found that 293 of 413 stored Qwen2.5-0.5B → GPT-2 rows of [`sister-neurons.jsonl`](sister-neurons.jsonl) have a `rotated` value that the CPU doesn't reproduce. It suggested that Apple's GPU (MPS) was the cause. Issue #8285 tested that.

**Result.** The device is not the cause. The cause is the seed of the random rotation. On 2026-11-14, #3699 renamed the string that seeds each rotation (`harness/readouts/sisters.py::_seed`), from the project's old name to `open-interpretability sisters …`. So each layer got a different rotation. Each of the 419 stored rows of this pair equals a rerun exactly, with the seed of the day that the row was written. No sister call changes between the two seeds. The CPU and MPS give the same values, to 0.0001.

## Method

`scripts/sister_device_check.py` reads the stored rows of one pair. It runs `harness.readouts.sisters.find_sisters` for the same poles, with the rows' model revisions, over `corpus.jsonl`, in float32 on one device. That is the search that wrote the rows, before #8284 replaced the rotation with an estimate. `--seed-text` names the seed in `harness.readouts.sisters.ROTATION_SEEDS`. `--seed-text legacy` draws the rotations from before #3699. `--docs` reads only the first documents of the corpus.

Four runs, all of the Qwen2.5-0.5B → GPT-2 pair (419 rows, 192,742 positions):

1. MPS, the current seed, all 500 documents (5.8 minutes).
2. MPS, the old seed, all 500 documents (7.3 minutes).
3. MPS, the current seed, the first 50 documents (17,613 positions).
4. The CPU, the current seed, the first 50 documents.

A full CPU run was too slow for this check: it read about 2,200 positions a minute while other jobs ran. The pilot of #4018 is a full CPU run in float64, and runs 3 and 4 compare the devices directly. For each row, the git history of `sister-neurons.jsonl` gives the day that the row was first written. No stored row changed its `rotated` value after it was written.

The rows are in [`sister-rotation-seed.jsonl`](sister-rotation-seed.jsonl).

## Results

| Rows | Written | Equal to the current seed | Equal to the old seed |
| --- | --- | --- | --- |
| 312 | before 2026-11-14 | 1 | 312 |
| 107 | on or after 2026-11-14 | 107 | 0 |

"Equal" means equal to the 4 stored decimal places. One old row equals both by chance.

**The seed decides the reference, and nothing else changes.** In both full runs, every top match, every back match and the sister calls equal the stored ones. One top Pearson value differs from the stored value by 0.0001. The two seeds' references differ by a median 0.007 and by up to 0.073. Both seeds give the same 26 sisters. Every mutual match beats the reference by at least 0.086 with the old seed, and by at least 0.116 with the current seed.

**The device changes no value.** Run 1 gives the CPU pilot's `rotated` values exactly, on all 413 rows that the pilot shares. On 50 documents, the CPU and MPS give the same top match, back match, top Pearson value and sister call for all 419 rows. Two `rotated` values differ by 0.0001. So the release search doesn't need to run Qwen on the CPU, or record its device.

**Other pairs.** GPT-2 → Pythia-70m reproduced in #4018 because all its rows were written after 2026-11-14. In six pairs, 1,065 measured rows were written before that date: the six ordered pairs of GPT-2, Qwen2.5-0.5B and Qwen2.5-1.5B. These rows reproduce only with the old seed.

## The seed in each row

Issue #9040 records the seed in each row, and does not measure the rows again. Each row of the 1,065 now has `rotation_seed: legacy`. All other rows have no seed, which means the current seed. `find_sisters` and `rotation` take the seed's name, so a rerun of a legacy row draws its own rotations.

`scripts/sister_seed_rows.py` dates each measured row by the first-parent history of `sister-neurons.jsonl` on `main`. A row is legacy when its slug, other model and `rotated` value first appear in a commit that doesn't contain #3699. The counts by pair:

| Pair | Measured rows | Legacy rows |
| --- | --- | --- |
| Qwen2.5-0.5B → Qwen2.5-1.5B | 419 | 312 |
| Qwen2.5-0.5B → GPT-2 | 419 | 312 |
| GPT-2 → Qwen2.5-0.5B | 247 | 181 |
| GPT-2 → Qwen2.5-1.5B | 246 | 180 |
| Qwen2.5-1.5B → Qwen2.5-0.5B | 100 | 40 |
| Qwen2.5-1.5B → GPT-2 | 100 | 40 |

For Qwen2.5-0.5B → GPT-2, the dates agree with the reruns above on all 419 rows. No row of the other five pairs was run again.

## Caveats

- One pair was run. The other pairs' rows were dated from the git history, not run again.
- The device check used 50 documents. A full run on the CPU could differ in the 4th decimal place, as the 50-document run did.
- Rows since #8284 store an estimate (`rotated_estimate`), which uses no rotation. The seed affects only measured `rotated` values and the search's logged check of the estimate.

## Reproduce

```bash
uv run python scripts/sister_device_check.py --source Qwen/Qwen2.5-0.5B \
    --other openai-community/gpt2 --device mps --out current.jsonl
uv run python scripts/sister_device_check.py --source Qwen/Qwen2.5-0.5B \
    --other openai-community/gpt2 --device mps --seed-text legacy \
    --out legacy.jsonl
uv run python scripts/sister_device_check.py --source Qwen/Qwen2.5-0.5B \
    --other openai-community/gpt2 --device cpu --docs 50 --out cpu-50.jsonl
```
