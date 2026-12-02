# A formula for the sister search's rotated reference

Each row of [`sister-neurons.jsonl`](sister-neurons.jsonl) has `rotated`: the best correlation that the pole reaches with a pole of a Haar-random rotation of its top match's layer (`harness/sisters.py`). The search builds a width × width rotation for each layer, caches it on disk and runs the rotated activations through the correlations. Issue #4018 asked whether a formula from random matrix theory could replace the rotation.

**Result.** On two model pairs, 644 rows, the formula changes none of the 51 sister calls. But it isn't a faithful estimate of the reference. The exact value is a median 1.13 to 1.22 times the formula's, with a wide spread, and the largest error is 0.21. The calls don't change because every mutual match beats the exact reference by at least 0.086, and typically by 3 to 4 times. So the formula meets the issue's rule for the calls, but not as a stand-in for the number. The issue's switch, with its trade-off, is #8284.

## Method

**The formula.** Take a pole $x$ and its match layer's activations $a$, with $w$ units. Let $c = \mathrm{Cov}(x, a)$, and let $\mathrm{tr}\,\Sigma$ be the sum of the units' variances. A random unit vector $r$ gives the unit $r \cdot a$. Its correlation with $x$ is about $(r \cdot c) / \sqrt{\mathrm{var}\,x \cdot \mathrm{tr}\,\Sigma / w}$. Over the $w$ orthogonal units of one rotation, $r \cdot c$ behaves like $|c|\,z/\sqrt{w}$ with $z$ standard normal. A rotated pole keeps one sign, $\max(0, \pm r \cdot a)$. For a zero-mean Gaussian that scales a correlation by $\kappa = 0.5/\sqrt{0.5 - 1/2\pi} \approx 0.856$. So:

$$
\hat{\rho}_{\text{rotated}} = \kappa \, M_w \, \frac{|c|}{\sqrt{\mathrm{var}\,x \cdot \mathrm{tr}\,\Sigma}}
$$

Here $M_w$ is the expected maximum of $w$ absolute standard normals, found by simulation: 3.625 for 2,048 units and 3.727 for 3,072. The three inputs come from an unrotated pass, so the formula needs no rotation.

**The pilot.** `scripts/sister_rotation_formula.py` runs both models of one pair over `corpus.jsonl` on the CPU, in float32. It pairs positions as the search does (`paired_rows`). For each stored row it measures the exact reference again, with the same seeded rotation, and the formula's inputs. Two pairs were run: GPT-2 → Pythia-70m (231 rows, 3,072 → 2,048 units, 6.5 minutes) and Qwen2.5-0.5B → GPT-2 (413 rows, 20 minutes). A sister call is a mutual top match above the reference (`SisterRow.sister`). The rows are in [`rotation-formula.jsonl`](rotation-formula.jsonl).

## Results

| Pair | Rows | Exact ÷ formula, median (10th–90th percentile) | Median and largest error | Sister calls | Calls changed |
| --- | --- | --- | --- | --- | --- |
| GPT-2 → Pythia-70m | 231 | 1.22 (0.97–1.61) | 0.025, 0.211 | 26 | 0 |
| Qwen2.5-0.5B → GPT-2 | 413 | 1.13 (0.99–1.37) | 0.012, 0.110 | 25 | 0 |

The formula is low on most rows. The likely reason is that the activations aren't Gaussian. MLP poles are sparse and heavy-tailed, so a one-sign pole of a rotated unit keeps more of the correlation than $\kappa$ predicts. The bias differs between the pairs, so one constant can't correct it.

No call changes, even uncorrected. Every mutual match beats the exact reference by at least 0.086 on the first pair and 0.115 on the second. The median match is 2.8 and 4.0 times the reference. No mutual match lies within 0.05 of its reference. So the reference decides almost nothing here: the matches that are mutual are far above any rotated unit.

**The stored rows of the second pair don't all reproduce.** The exact reference recomputed on the CPU equals the stored value within 0.0001 on all 231 rows of the first pair. On the second pair, 293 of 413 rows differ by more than 0.001, by up to 0.058. The rows record the same model revisions and corpus. The search has no lower-precision path, so the most likely cause is the device. The stored rows were probably computed on Apple's GPU, and Qwen2.5's very large activations are sensitive to precision. #8285 holds that question. The comparison above uses the CPU values on both sides, so it doesn't depend on it.

## Caveats

- Two pairs of the 12, both with small target layers. A pair into Qwen2.5-1.5B (8,960 units) is untested.
- The formula's error is larger than the smallest margin seen (0.086), so a closer call could flip in a pair not tested here.
- It doesn't measure the speed-up. The rotation's cost is in `harness/sister_passes.py`, and #8284 would measure it.

## Reproduce

```bash
uv run python scripts/sister_rotation_formula.py --source openai-community/gpt2 \
    --other EleutherAI/pythia-70m --out gpt2-pythia.jsonl
uv run python scripts/sister_rotation_formula.py --source Qwen/Qwen2.5-0.5B \
    --other openai-community/gpt2 --out qwen05-gpt2.jsonl
```
