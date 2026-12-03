# Sister superpositions across models

`open-interpretability superposition-sisters` matches each studied superposition with the neuron poles of another model whose activity tracks it best (#4439). It is the method of [sister neurons](sister-neurons.md), with a superposition as the source. This note reports the first run. Rows: `sister-superpositions.jsonl`. Run 2026-12-02.

## Method

The sources are the 29 superpositions that the registry studies. All of them are Qwen2.5-0.5B's, and 5 of them stand VERIFIED. Each one is matched against the three other models: pythia-70m, GPT-2 small and Qwen2.5-1.5B. That gives 87 rows.

A superposition's series is its strength `max(0, ŵ · a)` (`docs/PROTOCOL.md` §1). Here `a` is the layer's MLP hidden activation and `ŵ` the unit vector of the member weights. Every pole of every layer of the other model is a candidate. The 5 best by Pearson correlation are kept. The two models are compared at the token ends that both tokenizations share, as for neurons.

Two tests put a match in context. The first is the rotated reference: the best correlation that the superposition reaches with a unit of a random rotation of the match's layer. The second is the mutual test. Each match is correlated back with every pole of the superposition's own model. A match is mutual when no such pole tracks it better than the superposition does. A *sister* is a mutual best match above the reference.

The run read the first 100 documents of `corpus.jsonl`, about 46,000 tokens, in float32 on the CPU. It did not read the full 500. The full corpus takes 5 times as long. Coverage was 93% to 100%.

## Results

| Other model | Rows | Median best r | Median back r | Median rotated | Above rotated | Sisters |
| --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 29 | 0.20 | 0.60 | 0.15 | 26 | **0** |
| GPT-2 | 29 | 0.22 | 0.58 | 0.14 | 29 | **0** |
| Qwen2.5-1.5B | 29 | 0.22 | 0.57 | 0.11 | 29 | **0** |

**No superposition has a sister pole.** Every best match is above its rotated reference in 84 of the 87 rows. But in every row, a pole of Qwen2.5-0.5B tracks the match better than the superposition does. The median is 0.58, against 0.21. So the matched pole is the sister of a single Qwen2.5-0.5B pole, not of the direction.

**The strongest matches are single features.** The best one is Qwen2.5-0.5B's L7/S`b300af20679a`. It matches GPT-2's L3/N813 at r = 0.67, and pythia-70m's L3/N191 at 0.67. Even there, a pole of Qwen2.5-0.5B tracks GPT-2's neuron at 0.77. Qwen2.5-0.5B's L22/S`5b727827e901` matches Qwen2.5-1.5B's L27/N8080 (negative pole) at 0.61. Its own best pole tracks that neuron at 0.80.

**The best matches sit at about the same relative depth.** The median gap in relative depth is 0.09 for Qwen2.5-1.5B, 0.13 for GPT-2 and 0.22 for pythia-70m.

## Limits

- **One source model.** Only Qwen2.5-0.5B has studied superpositions. So the other models' superpositions are not candidates yet, and no pole is searched for a superposition. A follow-up issue holds both.
- **The mutual test is strict.** A superposition sums poles, so a pole of its own model can track a match better than the sum does. The test then rejects the match. A looser test, such as a superposition against the other model's superpositions, needs a second model with superpositions.
- **A shorter corpus.** The run read 100 documents. The correlations of the pole search are stable at that size, but a rerun on all 500 documents is cheap to queue.
- **Strength, not meaning.** Two series that track each other can still mean different things. Whether a sister does the same is a further test: the explanation tested on the sister.

## Reproduce

```bash
head -100 corpus.jsonl > corpus-100.jsonl
open-interpretability superposition-sisters --model Qwen/Qwen2.5-0.5B --corpus corpus-100.jsonl --device cpu
```

The run resumes: a superposition with a row in `docs/analyses/sister-superpositions.jsonl` for a model is skipped.
