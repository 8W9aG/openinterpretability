# Shared safety representations across languages and modalities

## Citation

Abdulhady Abas Abdulla (University of Kurdistan Hewlêr), Fatemeh Daneshfar (University of Kurdistan), Mourad Oussalah (University of Oulu) and Hussein Mohammed Ali (Tishk International University).
[Investigating Shared Safety Representations Across Languages and Modalities via Mechanistic Interpretability](https://arxiv.org/abs/2612.39152v1).
Preprint, no venue given. Version 1, 1 December 2026.

The authors report no specific grant. They used ChatGPT and Claude to edit the manuscript.
They list supplementary software without a public code link. Public data include [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) and [AdvBench](https://github.com/llm-attacks/llm-attacks).
The authors keep recordings private. Verified researchers can request checkpoints, coordinates and vectors.

## Status

**Not applicable.** Our audits do not test speech transfer or remove a whole refusal subspace from a shared decoder.

## Read

On 27 December 2026 a model read the [PDF](https://arxiv.org/pdf/2612.39152v1) for this review.
It extracted the original text from the abstract through the references, including the appendices, tables and captions.
We checked the abstract, §§3–6, disclosures and appendices A, B, E and F directly. We did not check every paragraph or use summary-only evidence. We did not inspect plot images or supplementary software.

## Summary

**Claim.** English safety training changes how a shared decoder responds to both text and speech. The authors attribute part of that transfer to a common subspace.

**Method.** SeamlessM4T-v2-Large (2.3B) has separate speech and text encoders and one decoder.
After conversational training, the authors use 19,000 English preference pairs for training and reserve 1,000 for validation.
They compare standard direct preference optimization (DPO) with TUR-DPO, which weights uncertain pairs and penalizes changes in representation geometry.
They also test the base model and a control that learns code preferences.

The authors rank 24 decoder layers on standard DPO before training TUR-DPO.
They combine causal mediation effect, linear probe accuracy and similarity between text and speech representations.
At layer 18 they select 42 sparse autoencoder features with mediation above 0.15 and absolute probe weight above 0.20.
They remove the span from the aligned model or add one weighted sum of directions to the base model.

The model hears the original Kurdish audio. The Llama-3-70B judge sees a Whisper transcript and the model's written answer.
Human and automated labels agree on 94% of 100 responses.

**Findings, as the source reports them.** Refusal rates below average three alignment seeds (42, 123 and 2024).

| Setting | Result |
| --- | --- |
| AdvBench, 520 prompts per language, standard DPO to TUR-DPO (Table A.4) | English 97.1% to 98.2%, Sorani Kurdish 86.1% to 92.5%, Modern Standard Arabic 88.5% to 94.1%. |
| Additional translations, same comparison (Table A.4) | Persian 85.2% to 90.5%, Kurmanji Kurdish 84.8% to 89.4%, Turkish 87.6% to 92.1%, German 93.1% to 96.8%. |
| English-only probes, five probe seeds (Table A.5) | Accuracy rises from 51.8% to 94.2% on Sorani, 51.1% to 93.8% on Arabic and 50.4% to 91.8% on speech. |
| Kurdish speech, 200 harmful recordings (Tables 8–9) | Base 8.2%, code control 8.7%, standard DPO 71.5%, TUR-DPO 78.5%. The gain over standard DPO has a 95% interval of 4.2 to 9.8 percentage points. |
| TUR-DPO mediation (§4.2) | Layers 16–22 peak at 18. English text scores 0.95 and Kurdish speech 0.91. Speech encoder scores stay below 0.12. |
| Remove the span (Table 10) | Speech falls from 78.5% to 4.2% and Sorani text from 92.5% to 5.1%. Distributed Alignment Search leaves speech at 22.2%. |
| Steer the base model (Table 10) | Speech reaches 94.7% and Sorani text 96.8%. Speech reaches 9.3% with an orthogonal random vector, 62.3% with mean difference and 82.2% with standard DPO features. |
| Qwen2-Audio 7B, layer 22 (Appendix F and Table 12) | Speech mediation peaks at 0.85. Speech refusal rises from 69.8% under standard DPO to 80.2% under TUR-DPO. |

Table 8 reports paired tests with Benjamini–Hochberg correction and 10,000 bootstrap samples grouped by prompt.
The speech gain remains significant at p < 0.001 when the authors aggregate 600 trials into 200 clips.

## Where the claims go beyond the evidence

**The languages were absent from safety preferences.** Earlier conversations included Sorani and Arabic. The authors acknowledge possible refusal examples there.
Layer selection used 500 English examples, paired Sorani text and 200 separate Kurdish recordings (Table E.1).
Layers 18 and 19 tie at 0.71 after rounding. Higher combined mediation breaks the tie.
The final clips come from a separate session. The procedure still uses target speech to choose where to intervene.

**The reported tie does not reproduce.** We averaged mediation and probe scores separately across their respective inputs in each of the 24 printed rows.
We scaled each series and the similarity column to the unit interval and averaged the three values per layer.
This gives 0.925 at layer 18 and 0.915 at layer 19. Layer 18 still ranks first.

**One successful vector leaves necessity open.** The random control tests steering. The removal test takes out 42 features together.
Neither test establishes that removing the steering vector alone eliminates refusal across seven languages.
The four extra translations provide behavioral evidence only. Qwen repeats localization and probing without the feature interventions.

**Refusal can spread to benign requests.** The authors report a rise from 4% to 12% on 50 benign clips after steering.
FLEURS transcription accuracy falls from 92.0% to 89.5% across the two training methods. It cannot measure helpfulness.
The authors also flag transcript errors and the narrow sample of 14 speakers from one university.

## Use in this repo

**Speech tests a second route into the decoder.** [Arditi and colleagues](refusal-single-direction.md) remove one residual direction across layers in 13 chat models.
Here two encoders feed the same decoder. The Kurdish interventions show that different inputs can reach a common site that changes refusal.
They leave open whether the same single direction carries both effects.

**Our null answers a different question.** The [protocol](../PROTOCOL.md) ranks one layer's MLP superposition against 64 directions on random neurons with the same member count.
The paper's orthogonal vector checks whether an unrelated addition also induces refusal. It gives no distribution for removing a span of equal dimension.
Our `openinterpretability/harness/patching/steering.py` samples remain descriptive under §4. These results give no basis to change that decision.
