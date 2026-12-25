# Pole patches are linear in the dose, and the frozen/unfrozen gap is a fixed linear coupling

Run on 2026-12-26 for #15672, with `scripts/dose_ladder.py`. The sample is in `dose-ladder-sample.jsonl`, the curves in `dose-ladder.jsonl` and the summary in `dose-ladder.json`. The review of Ahmad, Seth and Sankarapu (arXiv:2610.02173) in [`every-ablation-is-a-dose.md`](../literature/every-ablation-is-a-dose.md) proposed this test.

**Result.** In logit space, a single-pole patch is linear across the whole dose ladder, even past full swap (`λ = 2`). Across 20 VERIFIED non-final poles in GPT-2 and Qwen2.5-0.5B (131 scored minimal pairs), the median held-out R² on `λ ∈ {0.25, 0.75}` is `0.99995` unfrozen and `0.99997` for the frozen/unfrozen gap (`unfrozen − frozen`). The gap has a negative slope along the pole's direct-effect direction on 18 of 20 poles (median `−51%` of the frozen slope), so later MLPs act as a linear counterweight along that direction. Yet the same linearity (`R² = 0.99999`) and relative counterweight (`−41%`, 20 of 20) appear on the 32 matched comparison units per pair. Raw `next_token_kl` gives R² ≈ `0.82` because KL scales as `λ²` for small logit changes; `sqrt(KL)` recovers R² > `0.995` and grows when MLPs unfreeze (`+33%` median) because later MLPs also write along other vocabulary directions.

## Method

- **Sample.** Fixed before the run, seed `15672` (`dose-ladder-sample.jsonl`). Ten VERIFIED non-final MLP neuron poles from `openai-community/gpt2` (layers 1 to 10, 56 scored pairs) and ten from `Qwen/Qwen2.5-0.5B` (layers 1 to 21, 75 scored pairs). Final layers (`L11` in GPT-2, `L23` in Qwen2.5-0.5B) are excluded because `freeze_downstream` holds no later MLPs there. Every sampled pole has `target = "next_token_kl"` in its stored `causal_metrics`.
- **Dosed patch.** For each scored minimal pair, we patch the requested pole in the necessity direction (`clean + λ·(corrupted − clean)`) at `λ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}`, leaving the opposite pole intact. At `λ = 1`, this matches `harness/causal.py` (`replace_pole`). Each pair uses the same patch position and 32 dose-matched comparison units (`_matched_units`) as `harness/causal.py`. Run on MPS in float32.
- **Modes.** Every `(unit, λ)` runs under three modes from `harness/downstream.py`: `direct` (`direct_effect=True`), `frozen` (`freeze_downstream=True`), and `unfrozen` (neither).
- **Metrics.** Each pass records three observables at the scored position:
  1. `kl`: `KL(target ‖ patched)`, the harness causal target.
  2. `sqrt_kl`: `sqrt(kl)`, which removes KL's quadratic curvature (`KL ≈ ½·λ²·ΔzᵀFΔz`).
  3. `proj`: signed projection of the centred logit change onto the unit vector of that unit's `λ = 1` direct-effect logit change. A negative frozen/unfrozen gap (`unfrozen − frozen < 0`) in `proj` means later MLPs oppose the pole's direct write (counterweight). A positive gap means they reinforce it (relay).
- **Fits.** For each pair and unit, we fit an OLS line on `λ ∈ {0, 0.5, 1.0}` and score held-out R² on `λ ∈ {0.25, 0.75}`. We also compute saturation ratios `observed / predicted` at `λ = 1.5` and `λ = 2.0`. Each pole's value is the median over its scored pairs; each null value is the median over all `32 × pairs` matched units.

## Results

### Linearity and saturation across both models (n = 20 poles)

| Metric | Group | Series | Held-out R² median [IQR] | Rel. gap to frozen [IQR] | Sat. at λ = 1.5 | Sat. at λ = 2.0 |
| --- | --- | --- | --- | --- | --- | --- |
| `proj` | Pole | Direct | `1.00000` [`1.00000`, `1.00000`] | — | `1.0000` | `1.0000` |
| `proj` | Pole | Frozen | `1.00000` [`1.00000`, `1.00000`] | — | `1.0006` | `1.0012` |
| `proj` | Pole | Unfrozen | `0.99995` [`0.99967`, `1.00000`] | — | `1.0002` | `1.0003` |
| `proj` | Pole | Gap (`unf − frz`) | `0.99997` [`0.99965`, `0.99999`] | `−0.508` [`−0.776`, `−0.089`] | `0.9998` | `0.9994` |
| `proj` | Null | Unfrozen | `0.99999` [`0.99993`, `1.00000`] | — | `1.0000` | `1.0000` |
| `proj` | Null | Gap (`unf − frz`) | `0.99999` [`0.99993`, `0.99999`] | `−0.407` [`−0.762`, `−0.135`] | `0.9997` | `0.9994` |
| `sqrt_kl` | Pole | Unfrozen | `0.99955` [`0.99805`, `0.99987`] | — | `1.0062` | `1.0082` |
| `sqrt_kl` | Pole | Gap (`unf − frz`) | `0.99531` [`0.90527`, `0.99886`] | `+0.331` [`+0.035`, `+0.987`] | `1.0097` | `1.0148` |
| `sqrt_kl` | Null | Gap (`unf − frz`) | `0.99416` [`0.82829`, `0.99823`] | `+0.346` [`+0.133`, `+0.734`] | `0.9958` | `0.9939` |
| `kl` | Pole | Unfrozen | `0.81667` [`0.81189`, `0.82404`] | — | `1.5993` | `2.1074` |
| `kl` | Pole | Gap (`unf − frz`) | `0.81464` [`0.78386`, `0.82366`] | `+0.845` [`+0.077`, `+2.958`] | `1.6106` | `2.1336` |
| `kl` | Null | Gap (`unf − frz`) | `0.82065` [`0.80072`, `0.82431`] | `+0.814` [`+0.283`, `+2.008`] | `1.5850` | `2.0787` |

### By model (`proj` and `sqrt_kl`, poles vs matched nulls)

| Model | Group | `proj` unfrozen R² | `proj` gap R² | `proj` rel. gap [IQR] | `sqrt_kl` gap R² | `sqrt_kl` rel. gap [IQR] |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 (10 poles) | Pole | `0.99999` | `0.99997` | `−0.312` [`−0.677`, `−0.089`] | `0.98758` | `+0.165` [`+0.035`, `+0.544`] |
| GPT-2 (10 poles) | Null | `0.99999` | `0.99999` | `−0.349` [`−0.651`, `−0.135`] | `0.99790` | `+0.346` [`+0.133`, `+0.477`] |
| Qwen2.5-0.5B (10 poles) | Pole | `0.99992` | `0.99994` | `−0.663` [`−0.827`, `−0.174`] | `0.99650` | `+0.620` [`−0.141`, `+1.348`] |
| Qwen2.5-0.5B (10 poles) | Null | `0.99996` | `0.99999` | `−0.604` [`−0.874`, `−0.197`] | `0.99053` | `+0.481` [`+0.119`, `+1.041`] |

## Findings

- **Single-pole patches are linear past `λ = 2`.** In `proj`, every pole has held-out R² above `0.988` (median `0.99995`), and the median saturation ratio at `λ = 2.0` is `1.0003`. Unlike Ahmad et al.'s multi-direction or large-dose (`λ = −7`) swaps, a single neuron pole stays in the local linear regime of the residual stream all the way to twice the full swap.
- **Raw `next_token_kl` looks nonlinear only because KL is quadratic.** An exact quadratic `c·λ²` fitted by a line on `{0, 0.5, 1}` gives held-out R² = `1 − 50/288 = 0.8264` and ratios `1.588` at `λ = 1.5` and `2.087` at `λ = 2.0`. The measured `kl` medians (`0.817`, `1.599`, `2.107`) sit right on those numbers, while `sqrt_kl` restores R² = `0.9996` and ratio `1.008` at `λ = 2.0`.
- **The frozen/unfrozen gap is a fixed linear coupling, not a thresholded repair.** In `proj`, the gap has median held-out R² = `0.99997` and saturation `0.9994` at `λ = 2.0`. It is negative on 18 of 20 poles (9 of 10 in each model) and grows smoothly from `λ = 0`. That matches Ahmad et al.'s counterweight picture: later MLPs hold a fixed linear coupling that opposes the pole's direct write (`−31%` in GPT-2, `−66%` in Qwen2.5-0.5B). The opposition is strongest at early layers (`−64%` to `−97%` at L1 to L5) and near zero near the end (`−5%` to `+5%` at L9 to L10 and L19 to L21).
- **The same gap appears in total KL with the opposite sign.** While later MLPs cut the pole's projection along its own direct direction, they raise `sqrt_kl` on 17 of 20 poles (median `+33%`, and `+85%` in raw KL). Later MLPs read the pole and write into other vocabulary directions, increasing total distribution shift even as they cancel the direct component. Three late Qwen poles (`L16/N167`, `L18/N2588`, `L19/N4688`) still show net reduction in `sqrt_kl` (`−14%` to `−38%`).
- **Matched null units show the same linear counterweight.** Across the 32 matched comparison units per pair, the gap has median R² = `0.99999` and relative slope `−0.407` in `proj` (20 of 20 negative) and `+0.346` in `sqrt_kl`. So a large frozen/unfrozen gap is a generic property of how later MLPs respond to residual perturbations at that depth, not evidence of a repair mechanism specific to an interpretable pole.

## What changes

- **Reading the frozen/unfrozen gap.** `.agents/skills/activation-patching-practice/SKILL.md` now notes that the frozen/unfrozen gap scales linearly with dose (`R² ≈ 1` out to `λ = 2`) and appears at the same relative size on matched null units. Read it as a fixed linear downstream coupling that the patch releases (opposing the pole's direct write while adding orthogonal writes), not as a reactive self-repair mechanism specific to the pole.
- **No protocol change.** `causal_metrics` is reported, not gated, so `PROTOCOL_VERSION` does not change.

## Limits

- Twenty poles across two models (`gpt2` and `Qwen2.5-0.5B`), all scored with `next_token_kl`. Lookahead poles scored on `claimed_tokens` were not present among VERIFIED non-final records in these two models, so signed logit behaviour was measured via `proj` along each unit's direct-effect direction.
- The ladder stops at `λ = 2.0`. Saturation may appear at larger doses (such as `λ = 5` or `7`), which lie far outside minimal-pair swaps.
- Only the necessity direction (`clean + λ·(corrupted − clean)`) was run.
