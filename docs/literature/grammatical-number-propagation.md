# Encoding and propagation of grammatical number in large language models

**Citation.** Jacob Solinsky and Serguei Pakhomov (University of Minnesota). "Encoding and Propagation of Grammatical Number in Large Language Models". [arXiv:2611.07283](https://arxiv.org/abs/2611.07283), version 1 of 5 November 2026, 50 pages, under arXiv's non-exclusive distribution licence. Preprint, no venue given: the PDF's footer names the Association for Computational Linguistics with a 2005 date, which looks like a leftover from a template. The paper links its code at `github.com/solin020/dissertation_sae`, but that repository returned 404 when read. It states no funding. Its acknowledgements say that ChatGPT helped write code, mostly for the figures, and not prose. Section 3.2 says that ChatGPT also helped generate one of the four sentence sets.

**Status.** Planned. #3224 would use its sentence sets and its finding that plural is the marked number. It would search Pythia-70m's own neurons for that asymmetry, where the paper used features of its own sparse autoencoders. No code, skill or protocol here depends on it yet.

**Read.** On 2026-12-02, a model (Claude) read the whole PDF from its extracted text: every section, the references, the acknowledgements and Appendix Tables A.2–A.4. It saw the figures only through their captions and the circuit diagrams' text. It couldn't read the code, which wasn't public.

## Summary

**Claim.** Language models encode grammatical number privatively: plural is marked and singular is the default. A plural subject suppresses a feature of the unembedding that selects singular verbs by default. The number reaches the verb along one-hop or two-hop paths through attention.

**Method.**

- **Models.** Pythia-70m at its final checkpoint, with the untrained step 0 as a comparison. Gemma-2-2b and Llama-3.1-8b are used only to repeat the embedding-layer result.
- **Units.** Features of sparse autoencoders that the authors trained. They trained TopK and Matryoshka autoencoders on each sublayer's output, per-head ones on the values, and ones on the embedding and unembedding matrices. The paper argues against reading single neurons.
- **Data.** English sentence pairs that differ only in the subject's number. Three sets come from Marks et al. (2025): nounpp, rc and within_rc. One new set, long_rc, has 200 pairs of 11 tokens.
- **Measure.** The log ratio of a singular to a plural verb, over 367 verb pairs, with penalties for non-verbs. A feature is kept when three things hold. Its activations separate singular from plural (Cliff's delta above 0.7), and its gradient attribution ranks high. Patching it to the other number also recovers at least 20% of the gap. Edges between features are found by patching, and pruned when a mediating feature explains them.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Autoencoder fit (§4.1) | 80–90% of the variance on most sublayers, and 95.8% and 94.3% on Gemma's and Llama's embeddings |
| Pythia-70m's strongest embedding feature, we:97 (Table 1) | Patching it recovers 0.64, 0.63 and 0.74 of the singular gap on rc, nounpp and within_rc |
| Features that make a verb singular when active | Only one found, on Llama, against 7–8 plural features per set on Pythia-70m |
| The main mechanism (Figure 13) | Plural nouns suppress wu:3016, an unembedding feature that selects singular verbs by default |
| Circuit depth | One-hop and two-hop paths, and none longer |
| One edge, layer 0 MLP feature 134 to layer 5 attention feature 966 | Strength 0.75 on rc, and head 5.5 carries 56% of it |

## Where the claims go beyond the evidence

- **No statistics.** It reports no seeds, intervals or tests, and each autoencoder was trained once. The feature thresholds were chosen by hand.
- **The units depend on the dictionaries.** The authors write that their autoencoders "spuriously split features that should have been reckoned as one", which complicates the circuits. A circuit of features from one training run may not recur in another.
- **The larger models are only checked at the embedding.** Gradient attribution failed on Gemma and Llama, so the authors computed the embedding features' strengths by brute force there. The circuit itself is shown only for Pythia-70m.
- **No comparison with other methods or earlier work.** Raw neurons and linear probes aren't compared. The earlier work on agreement neurons and circuits (Finlayson, Lakretz, Ferrando) isn't cited.
- **Inconsistencies.** The text calls the model "Pythia-70B" twice. An autoencoder's size is 32,768 in the text and 16,384 in a table. One table's column header doesn't match its values.
- **The code isn't available.**

The authors name the feature splitting, the failed gradients on larger models and the fixed sentence length as limits.

## Use in this repo

- **The registry has the paper's main model.** Pythia-70m is a configured model, with the most VERIFIED poles of the four. The paper never reads its neurons, so its question can be asked here at the neuron level: do Pythia-70m's own poles show the same asymmetry? The paper predicts many poles that fire on plural subjects or push plural verbs, and few singular ones. This is what #3224 sets out to test, with Universal Dependencies' number labels and `sparse-probing-search`. This page adds the prediction and the sentence sets to #3224 as a comment.
- **The circuit has a neuron-level counterpart.** `docs/analyses/sva-circuit.md` finds an agreement circuit in Qwen2.5-0.5B's MLP neurons, following Arora et al.'s method (`neuron-basis-circuits.md`). #7186 would follow that circuit across Pythia-70m's checkpoints (`sva-circuit-emergence.md`). The paper's step-0 comparison and its one-hop and two-hop paths through attention are details that #7186 could check against.
- **A default-singular readout is a lookahead claim.** The paper's central feature lives in the unembedding: it selects singular verbs unless a plural suppresses it. In this repo, that is a question for a pole's output side, which `vocab-projection-lookahead` reads. A plural pole whose output direction lowers singular verbs would match the paper's mechanism.
- **Its view of neurons isn't evidence against them.** The paper argues that neurons aren't meaningful units, but it never measures one. So it doesn't bear on the registry's premise. The registry's own comparison of neurons with dictionary features is in `docs/dictionaries.md`.
