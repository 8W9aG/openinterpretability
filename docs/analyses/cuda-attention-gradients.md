# Which models and records SDPA's fused CUDA gradients affect

Run on 2026-12-03 for #8777, with `scripts/attention_grad_check.py`. #8774 found that SDPA's fused CUDA kernels give wrong gradients for pythia-70m, and 0.6.6 fixed it: gradient passes now use SDPA's math kernel on CUDA. This page finds out which other models have the problem, and which stored records have numbers from the wrong gradients.

**Result.** The problem is in pythia-70m only. Its fused-kernel gradients differ from the math kernel's by 32% to 124% at every layer below the last. GPT-2's and the two Qwen models' differ by at most 0.06%, which is float32 rounding. 405 stored pythia-70m experiment records have fields made from the wrong gradients, but no verdict uses those fields. No stored explanation record of pythia-70m came from CUDA. #8790 measured both fields of the 405 records again on the CPU and wrote the new values into the records (*The records rewritten*).

## Method

- **Kernels** (`kernels`). On sackputer (RTX 4070 Ti, torch 2.15.0+cu132, transformers 5.23.0), each model loads in float32 with SDPA attention. For two batches of texts, the script computes the gradient of the summed next-token loss at each hidden state. These are the embeddings, then the output of each layer. It computes them once with SDPA's default kernel choice, and once with the math kernel only (`exact_attention_grads`). The gap is `‖g_default − g_math‖ / ‖g_math‖`. Batch 0 is one text with no padding. Batch 1 is three texts of different lengths, so it has padding and an attention mask. The results are in `cuda-attention-gradients.json`.
- **Records** (`records`). An experiment record keeps a gradient result in two fields only: `submission.input_attribution` (integrated gradients, `harness/input_attribution.py`) and `verdict.wiring` (activation wiring, `harness/wiring_activations.py`). A field has the error when its side of the record ran on CUDA with a version before 0.6.6. The reviewer reports the wiring and does not gate on it. No verdict status, metric or gate uses either field. `reproduce` compares neither of them.
- **Recomputation** (`recompute`). The script takes 10 affected pythia-70m records, evenly spaced in sorted order. It measures their `input_attribution` again on the CPU (Apple M1 Max), at each record's model revision and dtype. The results are in `cuda-attention-gradients-recompute.jsonl`.

## Results

### Gradient gaps between the kernels

| Model | Layers | Largest gap, batch 0 | Largest gap, batch 1 | Gap at the last layer |
| --- | --- | --- | --- | --- |
| pythia-70m | 6 | 1.19 | 1.24 | 0.00017 |
| GPT-2 | 12 | 0.000003 | 0.000004 | 0.000002 |
| Qwen2.5-0.5B | 24 | 0.000050 | 0.00010 | 0.000002 |
| Qwen2.5-1.5B | 28 | 0.00055 | 0.00056 | 0.000002 |

Pythia-70m's gaps by hidden state, batch 1: embeddings 1.13, then layers 0–5: 1.16, 1.24, 1.21, 0.92, 0.32, 0.00018. The gap at the last layer is small because its gradient goes through no attention. Each layer below it passes the gradient back through attention, so its gap is large. This matches #8774: the attribution at L5 agreed, and each layer below it was wrong.

[`pythia-float32-sensitivity.md`](pythia-float32-sensitivity.md) found that pythia-70m's attention scores reach 199,000 in layers 3–5, and GPT-2's stay below 281. That is one possible cause of the fused kernels' error. This page didn't test it. The gap is already 1.09 at the embeddings in batch 0, so the error is not only in the layers with the largest scores.

### Affected records

| Model | `input_attribution` | `wiring` | Records |
| --- | --- | --- | --- |
| pythia-70m | 269 | 326 | 405 |

The list is in `cuda-attention-gradients-records.jsonl`. GPT-2 (193), Qwen2.5-0.5B (150) and Qwen2.5-1.5B (98) have the same fields from CUDA before 0.6.6. Their kernels agree to float32 rounding, so the error is not in their fields.

The four explanation records made on CUDA before 0.6.6 are two GPT-2 and two Qwen2.5-0.5B records. #8770 reproduced them on the CPU.

### `input_attribution` measured again on the CPU

| Record | Mean distance, stored → CPU | Ablation agreement, stored → CPU | Converged examples | Same top token |
| --- | --- | --- | --- | --- |
| L0/N1021+ | 0.0 → 0.0 | 0.56 → 1.00 | 5 → 5 | 5 of 5 |
| L0/N1791+ | 0.0 → 0.0 | 0.61 → 1.00 | 5 → 5 | 5 of 5 |
| L1/N1013+ | 14.38 → 14.87 | 0.93 → 0.93 | 5 → 5 | 5 of 5 |
| L1/N1965+ | 21.29 → 17.63 | 0.78 → 0.81 | 5 → 5 | 5 of 5 |
| L2/N1405+ | 34.62 → 34.50 | 0.89 → 0.89 | 5 → 5 | 5 of 5 |
| L2/N656+ | 39.72 → 41.46 | 0.72 → 0.61 | 5 → 4 | 4 of 5 |
| L3/N168+ | 47.57 → 55.23 | 0.73 → 0.61 | 5 → 4 | 4 of 5 |
| L4/N1499− | 0.0 → 0.0 | none → none | 1 → 1 | 2 of 5 |
| L4/N812+ | 114.62 → none | 0.76 → none | 3 → 0 | 5 of 5 |
| L5/N1524+ | 98.05 → 52.38 | 0.73 → 0.96 | 3 → 1 | 5 of 5 |

8 of the 10 records change by more than float32 rounding can explain. In each, the ablation agreement moves by more than 0.05 or the mean distance by more than 10%. Or the converged examples or the top token change. The two layer-0 neurons show the error clearly. Their attributions agree with single-token ablation almost exactly on the CPU (ρ ≈ 1.0), but only at ρ ≈ 0.6 in the stored records. The CPU and CUDA forward passes also differ by float32 rounding. So a small change, such as L1/N1013's, doesn't prove the kernel error by itself.

### The records rewritten

The maintainer chose to fix the records in place (#8790). `scripts/attention_grad_check.py rewrite` measured each listed field again on an Apple M1 Max CPU, at each record's model revision and dtype, as the audit measures it:

- `input_attribution`: integrated gradients at the first five top examples, with the record's first-token floor.
- `wiring`: activation wiring over the counterfactuals' base prompts and the probes that the claim predicted active, at the policy's activation threshold times `max_activation`.

Only these two fields changed in each record. The script signed the 343 signed records again. `open-interpretability check` allowed this one exception to write-once while the rewrite merged (#9102). It no longer allows it, so each of these records is write-once again (#9127).

| Field | Records | Changed beyond rounding | Agreement moved > 0.05 | Mean distance moved > 10% | Converged examples changed | Top token changed |
| --- | --- | --- | --- | --- | --- | --- |
| `input_attribution` | 269 | 201 | 146 | 108 | 94 | 70 |

`wiring` hardly changed. In all 326 records, the strongest upstream and downstream neuron stayed the same. Upstream weights moved by 1.6% at most. The upstream reading takes the gradient at the unit's own layer input. In pythia-70m, attention and the MLP read the same residual stream in parallel, so that gradient does not go back through attention. The downstream readings use no gradient.

## Gradient passes in `scripts/` (#8789)

Every script that takes a gradient through a language model now runs the forward pass and the backward pass inside `exact_attention_grads`. `tests/test_script_attention_grads.py` fails when a script calls `.backward(` or `autograd.grad(` and neither names the helper nor sits on the test's exempt list with its reason.

The table says which stored results come from a CUDA run, from the commands in each paper or analysis. A CUDA result with a gradient through attention may carry the kernel error. These scripts did not use the helper before, so the stored numbers keep any such error. This audit did not re-run any of them. The next section holds the re-runs so far (#15636).

| Script | Model | Stored results | Ran on CUDA | Depends on the error |
| --- | --- | --- | --- | --- |
| `traffic_map.py` | pythia-70m | `papers/traffic-map` | yes (`--device cuda`) | likely: gradients of the peak score through attention |
| `rome_keep.py` | pythia-70m | `papers/rome-keep` | yes | likely: the edit's fit takes gradients through attention |
| `wrapper_prune.py` | Qwen2.5-0.5B | `papers/wrapper-prune` | yes | possible: the Qwen gaps are small (see *Limits*) |
| `lora_units.py` | Qwen2.5-0.5B | `papers/lora-units` | yes | possible: the Qwen gaps are small |
| `late_plasticity.py` | pythia-70m checkpoints | `papers/neuron-development` | yes (RTX 4070 Ti) | likely: fine-tuning gradients |
| `train_resting.py` (`train_resting_helpers.py`), `pretrained_push.py` | small GPT-2-style models, GPT-2, pythia-70m | `papers/why-neurons-rest` | many tables yes, some on MPS or CPU | push tables: no (see *The scripts run again*). Training tables not re-run here |
| `ln_offset.py`, `ln_offset_helpers.py` | GPT-2 | `papers/why-neurons-rest` | default CPU | not shown |
| `fix_robustness.py`, `route_checked_proxies.py` | pythia-70m | `docs/analyses/` pages | no (the pages say CPU) | no |
| `arc_easy_eval_study.py` | pythia-70m | `docs/analyses/arc-easy-evaluation-fix.md` | the page records no device | not shown |
| `sva_circuit.py` | pythia-70m | `docs/analyses/sva-circuit.md` | the page records no device | not shown |
| `train_spd.py` | pythia-70m | `docs/analyses/spd-baseline.md` | the page records no device | not shown |

Not changed, because no attention is in the graph: `copy_gate.py`, `verify_predictor.py`, `addition_skill_parts.py`, `toy_superposition.py`, `rotate_pursuit.py`, `proxy_checks.py`, `train_transcoders.py`, `resting_modules.py` and `train_spd_helpers.py`. They fit probes, heads, transcoders or weights on stored tensors.

## The scripts run again (#15636)

We compared the stored CUDA results of five scripts with the same measurement made without the fused kernels. The machine was an Apple M1 Max. The stored results files stay as they are. Each paper has an addendum or a sentence with its new numbers.

| Script | Compared | Does a claim change? |
| --- | --- | --- |
| `traffic_map.py` | the whole map on the CPU, for the same 176 poles, joined to the stored site tests | The main claims hold. The loss Fisher column was wrong, and one statement on the median route changes |
| `rome_keep.py` | the stored Apple GPU run at layer 2, on the 176 poles of the CUDA run | No. ROME flips 22 readings and not 25, and alignment predicts them less well |
| `late_plasticity.py` | 55 of the 175 fine-tunes again on the CPU. Every stored cell at seed 0, and five cells at all five seeds | No. The final checkpoint loses slightly less than stored, and still loses at every rate from 3e-6 up |
| `wrapper_prune.py` | the three stored score rows again on the CPU, for the same windows and failed-pole split | No. The top-K sets, the top-10 order and the top-500 measured candidates are the same |
| `lora_units.py` | seed 5166 trained again on the MPS GPU, with the same script and data | No. All 144 adapter tensors agree at a median cosine of 0.998 and a minimum of 0.990 |

**The loss Fisher took most of the error.** The table gives its sum over the 2,048 neurons of each layer. The loss passes back through every layer above, so the error grows from the last layer down, as the kernel gaps above do. Traffic changed much less: by 4.6% at the layer-0 neurons, 4.0% at the layer-0 heads and about 1% or less above. We didn't look for the reason.

| Layer | Loss Fisher, CUDA | Loss Fisher, CPU |
| --- | --- | --- |
| 0 | 39.4 | 13.9 |
| 1 | 31.7 | 12.1 |
| 2 | 70.7 | 22.7 |
| 3 | 26.2 | 16.5 |
| 4 | 22.4 | 20.9 |

Layer 5 has the same sum in both, because no attention lies above its MLP.

**The plasticity test changes at the final checkpoint only, and by little.** The three earlier checkpoints agree with the stored runs of the same seed. At rates up to $3 \times 10^{-5}$, each fall in held-out loss is within 0.02 points. At step 143,000, five of the ten seed-0 falls lay outside the stored spread between seeds, or had the other sign. So we ran the other four seeds of those five cells.

| Step 143,000: rate, warmup | Fall (%), CUDA | Fall (%), CPU |
| --- | --- | --- |
| $10^{-6}$, none | −0.00 (0.01) | 0.03 (0.01) |
| $3 \times 10^{-6}$, none | −1.44 (0.03) | −1.40 (0.02) |
| $10^{-5}$, none | −6.55 (0.05) | −6.42 (0.10) |
| $10^{-6}$, 30 updates | 0.04 (0.02) | 0.07 (0.01) |
| $3 \times 10^{-6}$, 30 updates | −1.19 (0.02) | −1.14 (0.02) |

Each value is the mean over five seeds, with the standard deviation in brackets. The final checkpoint still loses at every rate from $3 \times 10^{-6}$ up. At $10^{-6}$ without a warmup, it gains about an eighth of what the other checkpoints gain. At $10^{-4}$ single runs differ by up to 9.7 points, but the spread between seeds there is 4 points and every checkpoint loses. The new curves are in `papers/neuron-development/results.plasticity.exact.jsonl`.

**`wrapper_prune` keeps every selection.** We measured the `write`/`base`, `input`/`base` and `write`/`failed` score rows again on the CPU. The sets of the top 5, 15, 50, 150 and 500 neurons are the same in all three variants, and so is the top-10 order. The 500 candidates of the measured-drop ranking are the same set. The stored forward-pass results therefore stand. The largest absolute score differences are $1.21 \times 10^{-5}$, $2.42 \times 10^{-5}$ and $2.46 \times 10^{-5}$. At 8 decimals, between a third and a half of the scores agree. `papers/wrapper-prune/addendum-exact-scores.jsonl` holds the new rows.

**`lora_units` trains the same adapter.** The first seed (5166) trained on a CUDA GPU. We trained it again with the fixed script on an Apple M1 Max GPU. All 144 adapter tensors agree with the stored ones at a median cosine of 0.998 and a minimum of 0.990. For the 20 drawn `down_proj` directions the median is 0.998 and the minimum is 0.990. The held-out loss before training is 1.38520 against 1.38529, and after training 1.13020 against 1.13049. The medians of the cosine to the random start are 0.048, 0.0415 and 0.0145 against 0.047, 0.0431 and 0.0144. The stored audit results therefore stand. `papers/lora-units/addendum-exact-seed-5166/` holds the new adapter.

**`why-neurons-rest`: the push tables match, and the training tables could not run here.** We ran the push tables again with `scripts/pretrained_push.py` on an Apple M1 Max MPS, which uses no fused CUDA kernels. The results agree with the stored rows:

- **GPT-2 (Table 14).** The eval loss differs by $3.6 \times 10^{-7}$, and every layer keeps its signs. The `train` row uses dropout, so it differs only by a fresh dropout draw.
- **Pythia-70m (Table 15).** The 10 checkpoints differ in loss by at most $3.4 \times 10^{-7}$ and in median push ratio by at most $8.9 \times 10^{-4}$. All 60 layer push signs and every Table 15 count stay the same.
- **Pythia-70m early steps (Table 32).** The five steps differ in loss by at most $2.2 \times 10^{-6}$ and in median push ratio by at most $2.3 \times 10^{-4}$. The largest relative gap is 0.36%, at L0 of step 512. All counts stay the same. They are 11 of 30 checkpoints and layers with the push down, median correlation +0.01, 14 of 24 above 0, and 51% median sign match.

The training tables of `scripts/train_resting.py` (Tables 21–24 and 26–32) could not be re-run here. `torch.cuda.is_available()` is false, and `sackputer` and `sackputer.hopto.org` do not resolve from this network. The largest run took 6.3 hours per seed on a 12 GB CUDA GPU. Several read 262 million to 1 billion tokens, so a CPU or MPS repeat is not practical. The paper already has non-CUDA repeats of some Table 23 conditions: `push_spread_bins` on the CPU (Table 16) and `push_norm_pairs` on the Apple GPU (Table 25). Their spread-bin shares and up-push shares agree with the stored Table 23 rows within the reported tolerances. On this evidence no claim of `why-neurons-rest` changes, with the limit that we did not measure the CUDA training tables again. #15636 closed on this record.

## Limits

- Two batches of short texts, and one loss. The fused kernels choose by shape, so other lengths could use another kernel. The two Qwen models' and GPT-2's gaps are small with and without a mask.
- One GPU and one torch version. A different GPU or torch version can choose other kernels.
- The first recomputation covered `input_attribution` only, in 10 of 269 records. The rewrite (#8790) covers both fields in all 405 records. It shows that `wiring` takes no gradient through attention, so the kernel error hardly touched it.
