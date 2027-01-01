# Does causal scrubbing separate VERIFIED from REJECTED records?

This analysis answers option 1 of [issue #8747](https://github.com/8W9aG/openinterpretability/issues/8747), a follow-up to #3210. Causal scrubbing shipped in #8743 as a diagnostic with no gate (`docs/PROTOCOL.md` §4). Here it runs on the stored records, to find whether it could become a gate. Reported, not gated.

The rows are in `scrubbing-calibration.jsonl`, one per record. The summary is in `scrubbing-calibration.json`. `scripts/scrubbing_calibration.py` writes both:

```bash
uv run python scripts/scrubbing_calibration.py run --device mps \
    --out docs/analyses/scrubbing-calibration.jsonl
uv run python scripts/scrubbing_calibration.py summarise \
    docs/analyses/scrubbing-calibration.jsonl --out docs/analyses/scrubbing-calibration.json
```

## Method

**The records.** Every record in `wiki/experiments/` for a neuron pole with a VERIFIED or REJECTED verdict and stored detection windows with the judge's answers. That is 1,286 records: GPT-2 458, Qwen2.5-0.5B 697 and Qwen2.5-1.5B 131. NEEDS_REVISION records are left out.

**The scrub.** For each record, the script runs `harness.patching.scrubbing.causal_scrub` on the stored detection windows with the stored seed. This is the code that `open-interpretability score` runs. The judge's answers are the labels, and the stored activations give each window's site and value. The script makes no LLM call. The forward passes ran in float32 on MPS.

For 253 records the judge gave one label to every window, so there is no result. That leaves 1,033 records: 507 VERIFIED (473 poles) and 526 REJECTED (489 poles).

**The measures.** If an explanation captures what the later layers use, the same-label KL and the simulated KL are small next to the other-label KL. So the two ratios, same / other-label and simulated / other-label, are the candidate gates. A lower ratio should mean VERIFIED. Each AUROC below is the chance that a VERIFIED record has the lower value, so 0.5 is chance. The 95% intervals come from 2,000 bootstrap samples of the poles, not the records, because some poles have more than one record.

## Results

| Model | Records scrubbed (V / R) | Same / other-label | Simulated / other-label | Same-label KL | Other-label KL |
| --- | --- | --- | --- | --- | --- |
| GPT-2 | 181 / 187 | 0.48 (0.42–0.55) | 0.44 (0.38–0.50) | 0.25 (0.20–0.30) | 0.24 (0.19–0.29) |
| Qwen2.5-0.5B | 294 / 262 | 0.51 (0.46–0.57) | 0.50 (0.45–0.55) | 0.28 (0.23–0.32) | 0.25 (0.21–0.30) |
| Qwen2.5-1.5B | 32 / 77 | 0.46 (0.35–0.58) | 0.53 (0.41–0.65) | 0.39 (0.29–0.50) | 0.39 (0.28–0.50) |
| All | 507 / 526 | 0.50 (0.47–0.54) | 0.48 (0.45–0.52) | 0.28 (0.25–0.31) | 0.27 (0.24–0.30) |

**Neither ratio separates the two groups.** The pooled AUROC is 0.50 for the same-label ratio and 0.48 for the simulated ratio. Each interval holds 0.5, for each model and pooled. The median simulated ratio is 0.33 for VERIFIED and 0.35 for REJECTED.

**The raw KLs separate the groups, but the wrong way for a gate.** VERIFIED poles have the larger KLs (AUROC 0.27–0.28 for each raw KL). The median other-label KL is 6.3e-5 for VERIFIED and 9.5e-6 for REJECTED. This says that VERIFIED poles change the output more. It does not say that their explanations are right. The same-label KL grows with the other-label KL: their logs correlate at 0.92.

### Is the same-label KL below the other-label KL?

| Rows | VERIFIED | REJECTED |
| --- | --- | --- |
| All scrubbed | 64% of 507 | 44% of 526 |
| No tie | 68% of 473 | 60% of 387 |
| Measurable effect (other-label KL ≥ 1e-4) | 82% of 191 | 74% of 84 |

As a test, "same below other-label" gives an AUROC of 0.60 (0.57–0.63). Most of this gap comes from ties. `CausalScrub` rounds each KL to 6 decimals, and REJECTED poles have tiny KLs. So 139 REJECTED rows and 34 VERIFIED rows round to a tie, and a tie counts as "not below". With the ties left out, the gap falls from 20 to 8 points. On the rows with a measurable effect it is 8 points with wide intervals, and on GPT-2 it is 1 point (89% and 88%).

## What this means

- **No gate.** The plan on #8747 set the bar for a gate at an AUROC of at least 0.7, with an interval clear of 0.5. No scrubbing measure meets it. The rule and `PROTOCOL_VERSION` do not change. This matches the decision on explanation scores in #3209.
- **Window-level labels do not test the explanation's mechanism.** The labels say only "active" or "inactive". Any explanation that tracks activity, right or wrong in its details, sorts the windows nearly as well. So the same-label KL is below the other-label KL for most REJECTED explanations too.
- **The KLs are near the rounding.** 758 of the 1,033 scrubbed records have an other-label KL below 1e-4. At 6 decimals a ratio there has one or two digits. A future version should store more digits, or the log of each KL.
- **The token-level labeller is the next test.** Option 2 of #8747 labels each token with a simulator that reads only the explanation. Then the labels carry the explanation's details, not only "active". That follow-up has its own issue.
