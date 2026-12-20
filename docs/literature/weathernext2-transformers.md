# Forecasting weather with Transformers (WeatherNext 2)

**Citation.** Emma Scharfmann and Kashif Rasul. "Forecasting weather with 🤗 Transformers". Hugging Face blog, community article under the `huggingface` organisation, published 14 December 2026. The page gives no affiliations. [Post](https://huggingface.co/blog/huggingface/forecasting-weather-with-transformers). Not peer reviewed. The post adds Google DeepMind's WeatherNext 2 to Transformers v5.26.0. It links these:

- the [model docs](https://huggingface.co/docs/transformers/main/en/model_doc/weathernext2).
- the `weathernext-community/weathernext2-mini` checkpoint.
- a [wave fine-tuning notebook](https://colab.research.google.com/drive/1Gw_e0Bq77oJv-TQLZ38uvhiRSowKOkUu) and a demo Space.
- Google's own demo notebook in `google-deepmind/weathernext`.

The code is Apache 2.0, and the weights are CC BY 4.0. The model docs call [arXiv:2506.10772](https://arxiv.org/abs/2506.10772) the model's technical report. That report is "Skillful joint probabilistic weather forecasting from marginals" (Alet, Price, El-Kadi et al., v1 12 June 2025). Its abstract names the Functional Generative Network (FGN), not WeatherNext 2. The post states no funding and no tool use.

**Status.** Not applicable. The repo studies language models and has no weather model. The two ideas that bear on the fix campaign exist here already. These are a zero-strength identity check and a measure of what a change moves outside its target. The post's versions of both are weaker than the repo's.

**Read.** On 2026-12-17 a `web-fetch` subagent read the post in full, the model docs in two parts, and the arXiv abstract page. A model read it for us. We have the post's text and the model docs' text verbatim. We did not see the figures, which hold the per-lead-time fine-tuning results. We did not read the Colab notebook, the demo Space or the technical report beyond its abstract.

## Summary

**Claim.** WeatherNext 2 now runs in Transformers. A small LoRA fine-tune of its 1° Mini checkpoint adds a new variable, significant wave height. The tuned model's wave error is about 70% below persistence.

**Method.**

- **Model.** WeatherNext 2 is an ensemble forecaster built on FGN. It encodes the grid onto an icosahedral mesh, runs local attention on the mesh, and decodes back to the grid. Each forward pass advances the atmosphere 6 hours. A 32-dimensional noise vector conditions the normalisation layers, one draw per ensemble member.
- **Checkpoints.** Mini is 1° with 56.7M parameters. The full model is 0.25° with 183.8M parameters, and comes as four independently trained runs.
- **Inputs.** Two frames 6 hours apart, of pressure-level and surface fields. The outputs are 13 pressure levels, surface fields, precipitation and cyclone diagnostics.
- **Fine-tune.** Wave height is added as one input and one target variable, with placeholder normalisation values. Two layers are widened: the first input layer (`grid_encoder.mlp.fc1`) gains two channels, and the last output layer (`head.mlp.fc2`) gains one. The pretrained weights are copied in, and the new weights start at zero. Both widened layers train in full. LoRA (r = 16, α = 32) goes on the mesh attention and MLP, the mesh-to-grid update and `head.mlp.fc1`. The optimiser is AdamW at a learning rate of 2e-4.
- **Data.** ERA5 for 2019–2020, one 6-hour step per example. The evaluation uses 72-hour forecasts from March to December 2021. The loss is the ensemble CRPS, with masks where waves are missing (land and sea ice).
- **Baseline.** Persistence for waves, and the model before the fine-tune for the other variables.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Wave height, tuned Mini, 72-hour forecasts, March–December 2021 | error "about 70% lower than persistence at every lead time" |
| 2 m temperature and 10 m wind, tuned against untuned, scored against ERA5 | errors "drop by 15–30%" |
| 500 hPa geopotential, same comparison | "gets 5–9% worse" |
| Widened model at zero, before training | "reproduces Mini's weather forecasts to within small numerical differences" (no number) |
| Trainable share | the adapters and widened layers "represent about 4% of the model's parameters" |
| Operational ensemble mean, 850 hPa temperature, Brightband leaderboard | second of ten, 1.27 K RMSE over days 1–7 (28 cycles to 13 November 2026) |

## Where the claims go beyond the evidence

- **The "off-target" changes mix two causes.** The tune trains on ERA5, but the checkpoint was tuned for HRES analysis. The authors say so: "the model also adapts to ERA5". So the 15–30% gains are partly a change of data. They are not only a side effect of learning waves. The post has no arm that tunes on ERA5 without waves to split the two.
- **No null and no floor.** The post compares with persistence only. It has no random adapter and no run that repeats the tune at another seed. So we can't tell whether a 5–9% change in geopotential is larger than tune-to-tune noise.
- **No intervals or sample size.** The post gives ranges ("15–30%", "5–9%") with no lead times in the text, no count of forecasts and no interval. The wave metric is not named.
- **The zero-start check has no number.** "Within small numerical differences" is not a tolerance.
- **The text disagrees with itself.** The method trains LoRA adapters on a frozen model, but the results section says "we decided to fine-tune all the model". The "about 4%" sentence is also unclear about which parts it counts.
- **Credit.** The authors report the geopotential loss themselves, and they say how to avoid it: freeze more of the model, or tune against HRES. They also state the 1° model's limit: it "tends to blur the wind".

## Use in this repo

- **The zero-init widening is the patch format's zero-start check.** A patch must be the identity with every output scale at zero. `patch check` fails it if any logit moves beyond float32 noise (`docs/patches.md`). The post makes the same argument for its new channels but gives no tolerance. The repo's version is stricter, and it applies to every op of a patch, not only to new channels.
- **The post's off-target table is a footprint with no floor.** `open-interpretability interference` reports what a change moves against two noise floors: the base against itself, and a random change of the same size (`docs/analyses/interference.md`). A change counts only above both. On Qwen2.5-1.5B against its instruct model, the random floor alone flips 3 of 59 VERIFIED poles. So a keep test with no floor would have counted them. The post's 5–9% has no such floor.
- **The direction of a change is a separate question.** The post scores off-target variables against truth (ERA5). So a change can count as a gain. The repo's footprint and token KL measure movement away from the base, whatever its direction. That is the right rule for a fix: a fix should change only its target. But a fix that trains on new data will also move the model towards that data, as this tune did. A fix arm with training data should then have a control: the same tune on the same data, with no target signal. #13180 and #13182 are closed, and no open issue plans such an arm. So this page opens no issue.
- **Nothing to run here.** The model is a graph network on weather fields, with no tokens and no MLP neurons that the registry could audit.
