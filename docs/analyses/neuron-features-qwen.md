# Neuron features of Qwen2.5-0.5B's VERIFIED poles

Shabalin and Piotrowski (arXiv 2610.24521) call a transcoder feature a *neuron feature* when its encoder and its decoder both align with one MLP neuron (`docs/literature/neurons-in-disguise.md`). On GPT-2 small, which has no gate, 6.6% of a transcoder's latents are neuron features at 0.7 (`neuron-features.md`). The paper's models are all gated. Issue #3218 asks the question for a gated model, Qwen2.5-0.5B, and from the registry's side:

1. How many VERIFIED poles have a transcoder latent that is a neuron feature of the pole?
2. Does that latent agree with the pole's explanation?
3. How many neuron features fall on poles the registry has not studied?

The transcoders are our Qwen2.5-0.5B skip transcoders, `qwen2.5-0.5b-transcoders`: 24 layers of 16,384 JumpReLU latents.

## Method

**The score.** `scripts/neuron_features.py --dictionary qwen2.5-0.5b-transcoders` scores every latent as for GPT-2 (`neuron-features.md`, *Method*). One thing changes for a gated MLP: a neuron reads with two channels, `gate_proj` and `up_proj`, each with the input RMSNorm folded in. The read cosine toward a pole is the larger of the two channels' oriented cosines. Crossref orients the gate + for both poles and the up channel with the pole's sign (`openinterpretability/harness/readouts/crossref.py`, `orientation`). The write is the pole's signed `down_proj` column. Random read and write pairs score at most 0.105 to 0.108 at the 99th percentile in each layer.

**The poles.** VERIFIED means VERIFIED under the standing rule (`openinterpretability/builder/standing.py`), not the newest record. That gives 407 Qwen2.5-0.5B poles. For each one, `scripts/pole_features.py` lists the latents whose score toward that pole is at least 0.6.

**Agreement.** The registry has audited no latent of these transcoders, so no latent has an explanation of its own. The test of agreement is the pole's own probes, without a judge:

- The probes are the hard negatives and the positive holdouts of the pole's lead record. Each one's label is what our explanation predicts.
- The latent is active on a probe when its peak there is at least a share of its largest activation on the scan corpus sample. The share is the record's `activation_threshold`. The sample is that of the default scan: seed 0, 200k tokens, 512-token windows with a stride of 256.
- The latent agrees when it clears the record's `min_specificity` (0.8) and `min_sensitivity` (0.6). The pole had to clear those gates to be VERIFIED.
- **The control.** For each pair, one random latent of the same layer, tested the same way.
- **Correlation.** The Pearson correlation of the pole's strength and the latent's activation, over the same scan.

The transcoders were trained without each piece's first token, so every measure here leaves it out.

The rows are in `pole-features-qwen.jsonl` (one for each VERIFIED pole and one for each layer) and `neuron-features-qwen.jsonl` (the whole dictionary, layer by layer).

## The VERIFIED poles

| Threshold | Pairs | Poles with a neuron feature | Pairs that agree | Poles with one that agrees | Controls that agree |
| --- | --- | --- | --- | --- | --- |
| 0.6 | 59 | 54 of 407 (13%) | 39 | 37 | 0 of 59 |
| 0.7 | 20 | 18 of 407 (4.4%) | 13 | 12 | 0 of 20 |
| 0.8 | 3 | 3 of 407 | 1 | 1 | 0 of 3 |
| 0.9 | 0 | 0 | 0 | 0 | — |

- **Few VERIFIED poles have one.** At the paper's 0.7, 18 of 407 do. The best score is 0.84 (L22/N1629−). No pole reaches 0.9.
- **Where one exists, it mostly does the same job.** Two of three pairs agree with our explanation, at 0.6 and at 0.7. No control agrees: the controls' median balanced accuracy is 0.5, and two of them at 0.6 never fire on the scan. The latents that agree have a median balanced accuracy of 0.875 on the probes, the same as the poles' own (0.875 to 0.878).
- **They fire with the pole.** The median correlation with the pole's strength is 0.82 at 0.6 (lowest 0.58) and 0.87 at 0.7 (lowest 0.62).
- **Disagreement is mostly specificity.** Of the 20 pairs at 0.6 that disagree, 14 fail specificity and 6 fail sensitivity. At 0.7 the counts are 6 and 1. The latent fires on hard negatives that the pole stays quiet on. This fits the paper's finding that a transcoder often mixes a few neurons into one feature: the latent reads the pole's neuron and something more.
- **Where they are.** The 18 poles at 0.7 are in layers 1 to 22, with no layer holding more than 3.

## The whole dictionary

| Layer | Median score | Share at 0.6 | Share at 0.7 | Share at 0.9 | Gate alone at 0.7 | Up alone at 0.7 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.13 | 0.5% | 0.2% | 0.0% | 0.2% | 0.0% |
| 1 | 0.17 | 4.5% | 1.1% | 0.0% | 1.0% | 0.1% |
| 2 | 0.17 | 5.4% | 1.7% | 0.0% | 1.6% | 0.2% |
| 3 | 0.19 | 12.1% | 4.9% | 0.0% | 4.9% | 0.1% |
| 4 | 0.14 | 13.6% | 5.4% | 0.0% | 5.0% | 0.5% |
| 5 | 0.11 | 9.8% | 3.6% | 0.0% | 3.4% | 0.2% |
| 6 | 0.11 | 6.8% | 2.0% | 0.0% | 1.9% | 0.2% |
| 7 | 0.10 | 5.0% | 1.5% | 0.0% | 1.3% | 0.2% |
| 8 | 0.10 | 3.2% | 1.0% | 0.0% | 0.9% | 0.1% |
| 9 | 0.10 | 3.3% | 1.3% | 0.0% | 1.1% | 0.2% |
| 10 | 0.10 | 3.4% | 1.5% | 0.0% | 1.2% | 0.3% |
| 11 | 0.10 | 1.6% | 0.5% | 0.0% | 0.4% | 0.1% |
| 12 | 0.10 | 2.4% | 1.0% | 0.0% | 0.7% | 0.3% |
| 13 | 0.10 | 2.6% | 0.9% | 0.0% | 0.7% | 0.3% |
| 14 | 0.10 | 3.1% | 1.1% | 0.0% | 0.7% | 0.4% |
| 15 | 0.10 | 3.3% | 1.2% | 0.0% | 1.0% | 0.3% |
| 16 | 0.10 | 7.2% | 2.3% | 0.0% | 1.9% | 0.5% |
| 17 | 0.11 | 8.5% | 2.7% | 0.0% | 2.2% | 0.5% |
| 18 | 0.12 | 8.4% | 3.3% | 0.0% | 2.8% | 0.6% |
| 19 | 0.11 | 8.7% | 3.9% | 0.0% | 3.4% | 0.5% |
| 20 | 0.11 | 7.3% | 3.0% | 0.1% | 2.6% | 0.6% |
| 21 | 0.13 | 4.4% | 1.7% | 0.0% | 1.1% | 0.6% |
| 22 | 0.11 | 2.0% | 0.8% | 0.0% | 0.4% | 0.5% |
| 23 | 0.11 | 0.2% | 0.1% | 0.0% | 0.1% | 0.0% |

- **The share is small.** Over all 393,216 latents, 1.95% (7,661) are neuron features at 0.7. No layer passes 5.4%. That is lower than GPT-2's 6.6%, and far below the paper's 14% to 59% of active late-layer features on gated models. Fewer than 1% of these latents are dead, so the share among active latents is about the same.
- **The gate carries the match.** At almost every layer, the gate channel alone finds most of the neuron features. The up channel alone finds few.
- **Almost all fall on unstudied poles.** The 7,661 neuron features have 7,424 distinct best poles. Only 44 of the features (0.57%) are on a pole the registry has studied. The registry has studied 1,075 of the model's 233,472 poles (0.46%), so neuron features are no more common on studied poles than chance predicts.
- **Unsigned scores change nothing.** No layer's share at 0.7 changes by more than 0.04 points.

## Mixes of two to four neurons

The paper also says that a transcoder often mixes two to four neurons into one feature (issue #8708). `scripts/neuron_mixes.py` fits each latent with a set of k = 1 to 4 neuron poles of its layer:

- **The atoms.** Each pole gives a read atom and a write atom, oriented as above. The read atom is the pole's input channel, gate or up, with the larger oriented cosine to the latent's read. So the fit at k = 1 is the single-neuron score, floored at 0.
- **The fit.** On each side, the fit is the cosine between the latent's vector and its projection onto the cone of the set's atoms. This is non-negative least squares: each pole must push the latent the same way. The set's fit is the smaller of its read fit and its write fit. One set serves both sides, as one neuron does for a neuron feature.
- **The search.** Greedy forward selection over the latent's 64 best poles by single score, with at most one pole of each neuron. So each fit is a lower bound on the best set's fit.
- **The null.** 4,096 random read and write pairs for each layer, through the same search.

| k | Share at 0.6 | Share at 0.7 | Share at 0.9 | Latents at 0.7 | With a VERIFIED pole at 0.7 | Null share at 0.7 | Null 99th percentile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.30% | 1.95% | 0.01% | 7,657 | 20 | 0 | 0.105 to 0.107 |
| 2 | 6.91% | 2.91% | 0.02% | 11,449 | 58 | 0 | 0.143 to 0.145 |
| 3 | 7.79% | 3.53% | 0.02% | 13,890 | 99 | 0 | 0.170 to 0.172 |
| 4 | 8.40% | 4.00% | 0.02% | 15,744 | 154 | 0 | 0.191 to 0.193 |

The rows, one for each layer, are in `neuron-mixes-qwen.jsonl`. The shares are of all 393,216 latents. "With a VERIFIED pole" counts the latents at 0.7 whose chosen set holds a VERIFIED pole.

- **Mixes double the share, but it stays small.** At k = 4, 4.0% of latents fit at 0.7, against 1.95% for one neuron. About half of the latents that fit four poles fit one already. The largest layer share is 10.0%, at layer 4, against 5.4% at k = 1. This is still below the paper's 14% to 59% for gated models.
- **The null stays far below the line.** No random pair reaches 0.7 at any k, and the 99th percentile rises only from 0.11 to 0.19. Each added pole raises the fit of a random pair by 0.02 to 0.04, so the mixes that pass 0.7 are not chance.
- **Few mixes hold a VERIFIED pole.** At k = 4, 154 latents at 0.7 hold one, against 20 at k = 1. That is 1.0% of the latents at 0.7. The 407 VERIFIED poles are 0.17% of the model's 233,472 poles, so four poles chosen at random hold one about 0.7% of the time. Mixes hold VERIFIED poles a little more often than chance, not much more.
- **The layers keep their shape.** The share rises at every layer, most at the layers that already had the most neuron features (3 to 5 and 16 to 20).

## What it means

The learned-basis comparison on Qwen2.5-0.5B is not neurons against neurons either. Fewer than 5% of the VERIFIED poles have a neuron feature at 0.7, and 2% of the dictionary is one. With mixes of up to four neurons, 4% of the dictionary is one. So "neurons against small groups of neurons" describes only 4% of these latents: the rest are not close to any small set of neurons. Where a latent is a neuron feature of a VERIFIED pole, it usually passes the pole's own probes, and a random latent never does. So the weight test does pick out latents that do the pole's job. The explanation carries over to the latent in two of three cases.

## Caveats

- **The agreement test isn't an audit.** It reuses the pole's probes and its thresholds, so it asks "does the latent pass our explanation's test", not "what does the latent do". A latent that fails here may have an explanation of its own. Full audits of the aligned latents are issue #8580.
- **The line is relative.** A latent counts as active on a probe at a share of its scan maximum. A latent with a rare large peak can look quiet on every probe.
- **One transcoder, one model.** These are our own skip transcoders. The paper's numbers come from other dictionaries, and its active share uses a different sample. The difference from the paper may come from the dictionaries and not from the model.
- **The mixes are a lower bound.** The search is greedy and keeps to 64 poles for each latent, so a better set can exist. A mix passes on its weights alone. No test here asks whether the latent does what its poles do. And a set can pass with one pole that carries most of the fit.

## Reproduce

    uv run python scripts/neuron_features.py --dictionary qwen2.5-0.5b-transcoders \
        --out docs/analyses/neuron-features-qwen.jsonl
    uv run python scripts/pole_features.py --corpus corpus.jsonl \
        --out docs/analyses/pole-features-qwen.jsonl

    uv run python scripts/neuron_mixes.py --out docs/analyses/neuron-mixes-qwen.jsonl

The first reads the cached transcoders on the CPU. The third does the same, and fits the mixes on a GPU when there is one (about 2 minutes on an RTX 4070 Ti). The second also needs the scan corpus (`corpus.jsonl`, the one the records name), and uses a GPU when there is one.
