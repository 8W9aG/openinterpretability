# How much of a pole's effect lies below the firing line? Ablation by band

Run on 2026-12-17 for issue #7327, with `scripts/band_ablation.py`. There is one row per pole in `band-ablation.jsonl`. The summary rows are in `band-ablation-summary.jsonl`.

## Why

The review counts a pole as active at a token when its part reaches 0.25 of the pole's maximum: the *firing line* (`docs/PROTOCOL.md` §1). Every verdict ignores what the pole does below that line. Gao (2026) expects that weak activations matter, and that ablating them degrades the model (`docs/literature/not-already-clean.md`). Tigges et al. (2026) and Burian (2026) mean-ablate a middle band of the activations of a whole model and find a small cost (`docs/literature/neurons-as-an-interpretable-basis.md`, `docs/literature/atlas-circuits-manifolds.md`). Neither measures single poles. This analysis measures, for each VERIFIED pole of Pythia-70m, the share of its causal effect that comes from tokens below the line.

## Method

- **Poles.** All 890 VERIFIED poles of `EleutherAI/pythia-70m`, in six layers. The baseline is 890 random poles, from the other poles with a nonzero max (seed 0). Each layer has as many as its VERIFIED ones.
- **Windows.** Windows of 128 tokens from the registry corpus. 128 test windows come from documents that give no fit or max window. 64 fit windows set the band means.
- **Max.** Each pole's max is its largest part over the 64 fit windows and 512 more. The same rule applies to VERIFIED and random poles. As a check, the script measured a VERIFIED pole again with its record's `max_activation` when that differed by more than 1%. That was 650 poles, with a median ratio of 1.005.
- **Bands.** Each token goes in a band by `|part| / max`: below 0.05, 0.05 to 0.25, 0.25 to 0.5, and 0.5 or more. The first two bands are below the line.
- **Two ablations, one band at a time.**
  - *Band-zero* sets the pole's part to 0 at the tokens in the band. The four band ablations change disjoint tokens, and together they make the zero ablation of the pole. So their effects divide what the pole does, compared with silence.
  - *Band-mean* sets the part to the band's mean over the fit windows. This is the ablation of Tigges et al. and Burian, applied to one pole. It removes only the variation inside the band, and keeps which band each token is in.
- **Effect.** The next-token KL from the clean model, as a mean per token over the test windows. The change in loss is also stored. Per pole, it is about 1e-6 nats and can be negative, so it is not used for the shares.
- **Share below the line.** The effect of the two bands below the line, over the sum of the four band effects. We give it two ways. One is the median of the poles' own shares. The other is the ratio of the sums over all poles, which weighs poles by effect. Intervals are 95% bootstrap intervals over poles (2,000 resamples). They do not include the sampling of the test text.

## Result

**Table 1.** Share of the KL effect from tokens below the line. "Tokens below" is the share of fit tokens below the line.

| Set | Layer | Poles | Band-zero, median of poles | Band-zero, ratio of sums | Band-mean, median of poles | Tokens below |
| --- | --- | --- | --- | --- | --- | --- |
| VERIFIED | all | 890 | 30.6% (29.5–31.5) | 10.1% (5.9–19.7) | 69.5% (68.6–70.4) | 93.6% |
| VERIFIED | 0 | 235 | 30.4% (27.7–32.4) | 9.3% (6.5–14.7) | 68.2% (65.3–70.0) | 93.1% |
| VERIFIED | 1 | 140 | 33.5% (31.6–35.3) | 30.3% (27.8–33.0) | 71.7% (69.4–72.9) | 97.5% |
| VERIFIED | 2 | 104 | 38.8% (34.3–41.2) | 4.6% (1.6–34.8) | 75.4% (71.8–78.0) | 95.7% |
| VERIFIED | 3 | 115 | 29.8% (26.9–32.5) | 21.2% (17.9–25.9) | 70.4% (65.4–73.4) | 92.0% |
| VERIFIED | 4 | 129 | 28.9% (26.6–31.5) | 7.4% (2.5–31.4) | 69.4% (66.2–73.1) | 93.6% |
| VERIFIED | 5 | 167 | 24.9% (23.2–27.0) | 17.5% (13.0–23.4) | 65.0% (62.5–67.9) | 90.8% |
| VERIFIED, record max | all | 890 | 32.6% (31.4–33.5) | 10.7% (6.2–20.8) | 71.6% (70.5–72.4) | 93.8% |
| Random | all | 890 | 1.7% (1.4–2.8) | 6.6% (2.9–18.6) | 15.8% (14.5–19.7) | 64.0% |

- **About a third of a typical VERIFIED pole's effect lies below the line.** The median pole takes 30.6% of its band-zero KL from tokens below 0.25 of its max. Each layer is between 25% and 39%. With the record's max, the median is 32.6%.
- **Almost all of it comes from the weak band, 0.05 to 0.25.** Over all VERIFIED poles, the four bands carry 0.2%, 9.9%, 39.2% and 50.7% of the summed band-zero KL. Tokens below 0.05 do almost nothing.
- **Per token, the line still separates what matters.** 93.6% of tokens are below the line, and they carry about 31% of the effect. So one token above the line carries roughly 30 times as much effect as one token below it.
- **The poles with the largest effects lie further above the line.** Ten poles carry 58% of the summed VERIFIED effect. Their effect is mostly above the line, so the ratio of sums (10.1%) is lower than the median. Its interval is wide because it depends on those few poles.
- **Band-mean ablation costs little, as in the published numbers.** It removes only the detail inside each band. For VERIFIED poles, its four band effects sum to 3.2% of the band-zero sum. Most of that small detail is below the line (median 69.5%). This agrees with Tigges et al. and Burian: replacing the middle activations with their band's mean costs little. It does not show that weak activations do little. Band-zero shows that they carry about a third of a pole's effect.
- **Random poles are different, not a null for the line.** Most random poles in Pythia-70m are dense: 36% of their tokens are above 0.25 of their max, against 6.4% for VERIFIED poles. So their effect is mostly above the line (median 1.7%). The review picks sparse poles, which have more of their range below the line.

## What it means for the line

The line leaves out a real part of what a VERIFIED pole does. For the median pole, it is about 30% of the effect on the next-token distribution. The review tests only the tokens above the line, so a verdict says nothing about that part. `papers/below-the-line/` finds that the explanations keep 28% of their judge lift in the same weak band. So the weak band carries a similar share of the pole's effect and of the explanation's lift. This supports the reading that a weak activation is a weaker form of the same concept, not a different concept (Shone and Dunlap, 2026). This analysis does not test the concept.

For the line itself (`papers/conformal-line/`): in Pythia-70m, a lower line, for example 0.05 of max, would include almost all of a pole's effect. It would also make about 2.7 times as many tokens active (17.0% against 6.4%). A pole that fires more often is harder to explain and to test. The conformal line measures that cost. This analysis does not choose a line. It gives the size of what the current line leaves out.

## Limits

- **One model.** In Pythia-70m the fixed line fires on a median 23.1% of held-out text, and in Qwen2.5-1.5B on 0.7% (`papers/conformal-line/`). So the share below the line can be very different in other models.
- **One pole at a time.** Each ablation changes one pole. The weak activations of many poles together can have an effect that a sum of single-pole effects does not show.
- **KL, not loss.** Per-pole loss changes are too small and noisy to share. The band-zero loss share over the sums is 10.7% (6.1–20.9) for VERIFIED poles, which agrees with the KL.
- **Zero is not the pole's resting value for every pole.** Band-zero compares each band with silence. A pole whose part is rarely 0 has no silent state, so for it the comparison is with a value it seldom takes.
- **Intervals over poles only.** They do not include the sampling of the 128 test windows.

## Reproduce

```bash
uv run python scripts/band_ablation.py run --device cuda --layer 0 \
    --poles-cache /tmp/poles.json --out /tmp/L0.jsonl   # one call per layer; --shard/--shards split one
uv run python scripts/band_ablation.py summary docs/analyses/band-ablation.jsonl
```

The run took about 70 minutes on an RTX 4070 Ti. The registry has more VERIFIED poles after 2026-12-17, so a run on a later commit can measure more poles.
