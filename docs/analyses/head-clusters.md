# Clusters of a head's top pairs, and the rounds that the head needed

Built on 2026-12-04 for issue #8936, with `scripts/head_clusters.py`. The rows are in `head-clusters.jsonl`, one for each head, and the summary is in `head-clusters.summary.json`.

**Registry read:** commit `99f743530` (2026-12-04), 5,521 records.

## The question

HeadVis (Luger, Kamath et al., 2026) runs a PCA on a head's Q, K and O at its top (query, key) pairs. In Claude Haiku 3.5, a head with several behaviours split into clusters in all three PCAs. `docs/literature/headvis.md` reviews the paper. Can such a split, measured before the audit, tell the proposer that a head's top examples hold more than one behaviour?

The issue registered two predictions:

- **P1.** Heads that needed more than one round to reach VERIFIED have higher cluster scores than heads VERIFIED in round one.
- **P2.** For a head that splits, an explanation that names each cluster scores higher on held-out detection than the record's explanation. [`head-cluster-explanations.md`](head-cluster-explanations.md) tests P2 (#8993).

## The measure

`openinterpretability/harness/readouts/head_clusters.py` defines it. `HeadClusters` in `core/profiles.py` describes each field.

1. **Pairs.** Each top example's peak token is the query. Its keys are the 3 tokens, up to the query, with the highest `attention × |W_O v|`. Twenty examples give up to 60 pairs.
2. **Vectors.** Q is the head's query at the query token, once for each query, because a query's pairs share it. K is the key at the key token. O is `attention · W_O v`. The measure reads Q and K before rotary position embeddings, so they show what the head computes from the token and not its position.
3. **Score.** The vectors of each set go through a PCA to 3 components. Then k-means runs for k = 2, 3 and 4. The score is the best mean silhouette. A k counts only when each of its clusters holds at least 10% of the points, and at least 3.
4. **Null.** The null keeps each point's distance from the centre, in units of the set's covariance, and gives the point a random direction. Each draw is one elliptical cloud with the covariance and the tails of the set. The null value is the 95th percentile of the score over 50 draws. A set splits when its score is higher than this value. The *margin* of a head is the best score minus its null, over the three sets.

## How the measure was chosen

The plan named a Gaussian null and no size floor. The first run showed that this measure gave the same answer for every head, so two changes followed. These changes were chosen after the first run, on the same 56 heads.

| Run | Null | Size floor | Heads that split | AUC (P1) | p (P1) |
| --- | --- | --- | --- | --- | --- |
| 1 | Gaussian | none | 56 / 56 | 0.475 | 0.63 |
| 2 | Gaussian | 10%, at least 3 | 53 / 56 | 0.519 | 0.40 |
| 3 | elliptical | 10%, at least 3 | 51 / 56 | 0.541 | 0.30 |

**Table 1.** The three runs. Run 3 is the shipped measure.

- **The size floor.** In run 1, O was the best set in 49 heads, with splits such as 53 / 1 / 1. O is attention times the write, so a few pairs with high attention lie far from the rest, and k-means splits them off. One or two outlying pairs are not a separate behaviour.
- **The elliptical null.** A cloud with heavy tails beats a Gaussian null even when it is one cloud. The elliptical null has the same tails as the data.
- **The null is not too easy.** On 60 synthetic draws of one Gaussian cloud (60 points, 3 dimensions), 1 draw beat the elliptical null. On 60 draws of one cloud with heavy tails, no draw beat it.

## Results

The registry has 84 heads. Of these, 56 have a VERIFIED record, and each of the 56 has 20 top examples. The measure ran on the top examples of each head's first record, which are the examples that the first proposer saw. Every model ran in bfloat16 on the GPU. In float32, 18 of the 51 heads that split get other clusters (#8993).

| Model | Heads | Verified in round one | Q splits | K splits | O splits | Any set splits |
| --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 44 | 20 | 18 | 33 | 28 | 39 |
| GPT-2 | 8 | 3 | 4 | 8 | 8 | 8 |
| Qwen2.5-0.5B | 2 | 2 | 1 | 2 | 2 | 2 |
| Qwen2.5-1.5B | 2 | 2 | 0 | 2 | 1 | 2 |
| **All** | **56** | **27** | **23** | **45** | **39** | **51** |

**Table 2.** The heads that split, by model and by set (run 3).

- **Most heads split.** 51 of 56 heads split in at least one set. The best set is O in 28 heads, K in 23 and Q in 5. Of the splits shown to the proposer, 26 have 2 clusters, 12 have 3 and 13 have 4.
- **P1 is not supported.** The 29 heads that needed more than one round have a median margin of 0.19. The 27 heads verified in round one have 0.15. The one-sided Mann–Whitney test gives an AUC of 0.54 and a permutation p of 0.30. In run 1, the measure that the plan named, the AUC was 0.475.
- **K splits most often.** In early layers, K depends mostly on the key token. So pairs that share a key token, such as a run of spaces, fall into one cluster. That is real structure, but it is token identity, and not always a separate behaviour.

## What this means for the proposer

The clusters go into the head's profile and into the proposer's prompt. Each cluster comes with the 3 pairs nearest its centre. Most heads split, so a split doesn't show that a head has several behaviours. The prompt says this, and asks the proposer to check whether the clusters differ in kind. The audit reports the measure but doesn't gate on it.

## Limits

- **56 heads, mostly from one model.** 44 of the heads are from pythia-70m. Rounds to VERIFIED also depend on the protocol version and the agents of each round, and this test doesn't control for them.
- **The floor and the null came from the test data.** The floor and the null were chosen after run 1, on the same heads. P1 failed under each of the three versions.
- **No rotary embeddings.** Q and K leave out the position, so two clusters that differ only by position merge.
- **P2 is not supported.** An explanation that names each cluster scores 0.058 lower on held-out detection than the record's ([`head-cluster-explanations.md`](head-cluster-explanations.md), #8993).
