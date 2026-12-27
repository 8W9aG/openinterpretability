# Real pole strengths

Run on 2026-12-25 for issue #9046, step 1, with `scripts/real_pole_strengths.py`. The numbers are in `real-pole-strengths.json`. Reported, not gated.

The question: how strong are the active and the inactive tokens of real poles? The injection-recovery run of #3565 used synthetic units whose active tokens are 0.5–1.5 and whose background is under about 0.4. Its completeness (15 of 16) is only a rate for units that easy (`injection-recovery.md`, *Limits*). #9046 asks for the rate at the strengths of real poles. This page is step 1: the strengths.

## Method

- **Data.** Each experiment record in `wiki/experiments/` holds `activation_histogram`. It counts every scanned token, about 200,000 for each pole, in 30 bins of equal width from 0 to the pole's maximum. A record with `first_token_floor` is left out, because its maximum is the first token's. The script reads only the repo and needs no model.
- **Scale.** Each pole is in units of its own maximum. The protocol reads activations the same way: `activation_threshold` is 0.25 of the scale.
- **Active and background.** A token at or above 0.25 of the maximum is *active*. A token below it is *background*. This is the protocol's cut. It is not the rule of any one explanation. A bin that crosses 0.25 is shared out by width.
- **Pooling.** The poles of one model count once each, whatever their token count. The 95% interval of the median active strength is a bootstrap over poles (1,000 draws, seed 9046).

## Result

| Model | Poles | Active share of tokens | Active strength: 10%, median, 90% | Median, 95% interval | Background above 0.1 |
| --- | --- | --- | --- | --- | --- |
| gpt2 | 1,667 | 6.72% | 0.29, 0.56, 0.97 | 0.53–0.59 | 4.8% |
| pythia-70m | 5,525 | 6.46% | 0.27, 0.40, 0.91 | 0.39–0.41 | 8.4% |
| Qwen2.5-0.5B | 2,182 | 1.98% | 0.27, 0.35, 0.63 | 0.35–0.36 | 4.9% |
| Qwen2.5-1.5B | 595 | 0.52% | 0.26, 0.33, 0.53 | 0.32–0.34 | 2.0% |
| Qwen2.5-3B | 274 | 0.34% | 0.26, 0.32, 0.49 | 0.31–0.32 | 2.6% |
| arwen-gpt2-medium-x21 | 173 | 1.52% | 0.26, 0.35, 0.55 | 0.34–0.35 | 2.9% |
| OLMo-2-1B | 19 | 0.17% | 0.26, 0.31, 0.47 | 0.30–0.31 | 2.5% |

The JSON holds the background quantiles too.

- **Real active tokens sit near the threshold.** Outside gpt2, the median active token is 0.31–0.40 of the maximum, just above the 0.25 cut. In gpt2 it is 0.56. In #3565's synthetic units, an active token is 0.5–1.5 and the maximum is about 1.5. That is 0.33–1.0 of the maximum, with a median of about 0.67. The synthetic units are stronger than the real poles of every model, most of all for the models that are not gpt2.
- **Real background is mostly small, with a tail.** The share of background tokens above 0.1 of the maximum is 2–8% in the real poles. The noisy synthetic units (σ = 0.12) have about 21% of background tokens above 0.1 of the maximum, and the clean ones (σ = 0.03) have none.
- **The synthetic units fit gpt2 best, and they are easier than the others.** What this means for the completeness is the question of step 2. Here only the inputs are measured.

## Limits

- **The first bin hides the background.** It covers 0 to 1/30 of the maximum, so all of the background below 0.033 shows as one lump. The background quantiles below that are the bin's width spread evenly, not measured. Only the share above 0.1 is read from the data.
- **Active is the protocol's cut, not an explanation's.** A pole whose explanation covers tokens at 0.15 has them in the background here. A pole with a few tokens at the maximum and the rest in a long tail has most of its active mass near the cut.
- **A pole's histogram holds all of its tokens.** The pooled active share is therefore the share of all scanned tokens. Poles with dense activations weigh more than they would in a count of verdicts. It is a distribution of poles, not of VERIFIED poles.
- **Studied poles are not a random sample.** Experiments choose poles by the `next` draw, which favours some and skips others. The proportions across models follow the registry, not each model's neurons.
- **No joint distribution.** Active and background strengths of one pole are pooled apart. A synthetic unit in step 2 should draw both from one pole's histogram, so that the link between them stays.

## Reproduce

```bash
uv run python scripts/real_pole_strengths.py
```

The script is deterministic. Its numbers move as the registry grows.
