# NLA pilot for Qwen2.5-0.5B: reconstruction improves with data, unit readings stay at the null

Run on 2026-12-26 for issue #8917, with `scripts/nla_pilot.py`. The numbers below come from the script's `results.json` and `readings.1.0.json`. These files and the trained LoRA weights are not in git. The explanations are the pilot data of the issue.

## Scale

**This is a reduced-scale pilot. A weak result here is not evidence against NLAs in general.** The paper (Fraser-Taliente, Kantamneni, Ong et al., 2026) trains on 250,000 explanations for each half, then adds reinforcement learning. This pilot differs in these ways:

- **Data.** 15,791 explanations by `claude-sonnet-5-6`, from 1,592 documents. They are the rows of `scripts/nla_datagen.py` that exist. No new API call ran.
- **Split by document.** 178 documents (1,766 rows) are held out. 720 documents (7,142 rows) train the AV. 694 documents (6,883 rows) train the AR. No document is in two sets.
- **LoRA.** Both halves train a rank-64 LoRA update on the frozen base model. They do not train all weights. Another process held 7 GB of the GPU.
- **No RL stage.** Both halves have only the supervised stage. Training is 3 epochs, with a batch of 16 and a learning rate of 2e-4.
- **Exact gradients.** Training uses `exact_attention_grads` (#8777). A first run with the fused kernels gave the same AR results to within 0.03 FVE (0.24, 0.38, 0.45).
- **Layer 16.** The residual after 16 of 24 blocks, at the last token of each prefix.

## Method

- **AR.** The first 16 layers of the model, and a linear head. It reads an explanation and predicts the unit-norm residual. The loss is the squared error.
- **AV.** The full model. A unit-norm vector, scaled to the mean norm of a token embedding, replaces the embedding of one placeholder token. The model writes the explanation. The loss is the next-token loss on the explanation.
- **Fractions.** Each half trains on 25%, 50% and 100% of its documents. Each smaller set is inside the larger one.
- **FVE.** The fraction of variance explained, around the mean of the held-out vectors. A prediction of the mean scores 0.

## Result

**Table 1.** Held-out results, by the share of the training documents.

| Share | AR rows | AR FVE | AV rows | AV loss, true vector | AV loss, shuffled vector |
| --- | --- | --- | --- | --- | --- |
| 25% | 1,727 | 0.23 | 1,798 | 3.53 | 3.70 |
| 50% | 3,448 | 0.38 | 3,580 | 3.40 | 3.63 |
| 100% | 6,883 | 0.45 | 7,142 | 3.28 | 3.61 |

- **More data helps.** The AR's FVE rises with each doubling (0.23, 0.38, 0.45). The AV's gain from the true vector over a shuffled one also rises (0.17, 0.23, 0.33 nats). Neither has levelled off.
- **The AV uses the vector, but little.** With a shuffled vector the loss is 3.61 and with the true vector 3.28 (100% of the data). A reading is mostly a guess from the style of the prompt.
- **The round trip fails.** On 150 held-out rows, the AV writes a reading and the AR (trained on all its documents) reconstructs the vector. The FVE is -6.5 at 100% of the AV, against -7.2 with shuffled vectors. A reading is fluent and detailed, but its content is wrong more often than not. The AR on the gold explanations scores 0.41.

**Table 2.** Readings of 15 Qwen2.5-0.5B poles from layers 0 to 15 (the AV at 100%). For each pole, the AR re-encodes each reading, and the cosine is taken with the pole's signed `w_out`. For the overlap, a reading's content words are counted that the pole's submitted explanation also has.

| Reading of | Cosine with `w_out` | Overlap with the explanation |
| --- | --- | --- |
| `w_out` | 0.001 | |
| random direction of the same norm | 0.017 (with the direction itself) | |
| residual at the pole's top tokens | 0.002 | 0.030 |
| residual at random tokens | -0.011 | 0.027 |

- **At the null.** The reading of `w_out` re-encodes to a direction no closer to `w_out` than the reading of a random direction does to its own. The top-token readings beat the random-token ones in 9 of 15 poles. The mean difference is 0.013, with a standard deviation of 0.037. The sample is small, and the effect is much smaller than the spread between poles.
- **Not scored by a judge.** Detection and fuzzing scores need a judge, and a judge costs tokens. That step waits for the maintainer's decision on #8917.

## What this does not show

The readings sit at the null at this scale, with a LoRA, one layer and no RL. The held-out reconstruction still rises with data. So the pilot cannot say whether 10 to 40 times more data would lift the readings above the null.
