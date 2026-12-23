---
name: interpretability-illusions-review
description: Reviewer's checklist of documented ways neuron explanations fool their authors, used to write adversarial probes and judge submissions. Use whenever acting as the reviewer agent, writing hard negatives or positive holdouts, or sanity-checking a VERIFIED result that seems too clean.
---

# Interpretability illusions: reviewer checklist

The `neuron-reviewer` subagent doesn't read this skill. `openinterpretability/agents/reviewer_method.py` distils the checklist for writing probes into every reviewer prompt (#8812). Change a rule here first, then in `REVIEWER_METHOD`.

## Papers

- Bolukbasi et al., 2021, *An Interpretability Illusion for BERT*, arXiv:2104.07143. The same neuron gets a different "meaning" depending on the dataset used to find its top activations.
- Huang, Geiger, D'Oosterlinck, Wu & Potts, 2023, *Rigorously Assessing Natural Language Explanations of Neurons*, arXiv:2309.10312. Confident explanations had precision of about 0.64 and recall of about 0.5. Under interchange interventions they did no better than random neurons, except on numbers, and no single neuron changed the model's behaviour (`docs/literature/rigorously-assessing-neuron-explanations.md`).
- Makelov, Lange & Nanda, 2023, *Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching*, arXiv:2311.17030. Patching can activate a dormant pathway and produce an effect the component doesn't have in normal use.
- Sutter, Yao, Boguraev, Minder, Di Maio, Hofmann, Mahowald & Pimentel, 2026, *Parasite Features: Causal Abstraction Through Spurious Pathways*, arXiv:2611.26711. A learned alignment map can join a direction that tells inputs apart with an unrelated direction that steers the output. The pair passes interchange tests, although the model does not use it. Ablate a learned direction and check that the behaviour drops (`docs/literature/parasite-features.md`).
- Sun, Chen, Kolter & Liu, 2024, *Massive Activations in Large Language Models*, arXiv:2402.17762. A few activations are enormous at fixed positions (first token, delimiters) and act as biases.
- Goodfire, *Neural Networks Are Already Clean* (2026). Misreadings come from short context, narrow data, backward-only tools, unknown motifs and miscalibrated explainers.

## Checklist when writing probes

1. **Same token, other senses.** Use the claimed trigger token in unrelated senses (for "including": *"the price including tax"*, *"Including him was a mistake"*).
2. **Same topic, no feature.** Keep the domain and vocabulary but remove the claimed feature.
3. **Feature in an unusual position.** Sentence-initial, after a newline, at the end of a long document, inside code comments.
4. **Paraphrase holdouts.** Express the claimed concept with words absent from the top examples ("for example", "among them", "like"). This is where `L11/N4255` failed.
5. **Cross-dataset holdouts.** Draw at least one holdout from a different genre than the scan corpus (Bolukbasi).
6. **Position and massive-activation controls.** Some units have a first-token floor: they are active at the first position on most of the vocabulary. Such a unit is not measured at a probe's first token (protocol 0.8). So the floor can't make a probe fire, and a one-token probe counts for nothing. Other units are measured at every token, so a peak on the first token can be real. Probe it with the same opening token in mid-sentence. If peaks cluster on delimiters, add probes with the same delimiter and none of the claimed content (Sun et al.).
7. **Long-context probe.** Put the feature deep inside a ≥ 512-token passage. Short probes can miss long-context neurons (Goodfire).
   The prompt's *input attribution* lists the tokens driving each top example's peak. Sometimes replacing one token alone removes most of the peak (second number near 1). The hypothesis must account for that token. Write hard negatives that change only it and keep the peak token. Sometimes most attribution sits far back but no single far token matters. Then the pole reads the context as a whole, so long passages matter more than any one word.
8. **Make every probe count.** Since protocol v0.3, probes sharing most of their words (Jaccard ≥ 0.5) cluster into one observation. Ten variations of one sentence count as one probe, so vary the wording, topic and structure.
9. **Beat the trivial baselines.** The `beats_confound_baseline` gate compares the hypothesis with "fires on its trigger tokens", position and never-active baselines. Include hard negatives that contain the trigger tokens in the wrong context, and holdouts that express the feature without them.
10. **Label by the hypothesis.** Every probe's `expected_active` is what the hypothesis text implies, even if you suspect the neuron disagrees. That is the point of the test.
11. **A broad hypothesis.** Some hypotheses say the unit is active on most text, and name a few narrow inactive classes. Generic early attention heads are an example (`attention-head-audit`, *Broad early heads*). That is a legitimate claim. Test it on its own terms:
    - Never use plain prose as a hard negative when the hypothesis says prose is active.
    - Draw hard negatives from every inactive class that it names, not from one class only. Test each class's edges, as in item 1.
    - Keep hard negatives and holdouts the same length. A narrow inactive class is often short ("Water."), so use its longer forms, or the probe-length baseline wins.
    - Read each class's stated exceptions, and keep them out of the negatives.
12. **A two-concept hypothesis.** A hypothesis can name two unrelated concepts and the context that selects each one (#3216). An example is cars and driving, and music. That is a legitimate claim. Test each concept on its own. Write at least two positive holdouts and two hard negatives for each concept. A probe set that tests one concept only does not test the claim. Also write a probe in which the context selects the other concept's sense of a shared word. Label it by what the hypothesis says for that context. An example is the golf sense of "drive" against a cars-and-driving concept (`docs/analyses/two-concept-census.md`). If the hypothesis states no context for a concept, read it as "any context", and test that.
13. **Separate the claim from its strongest rival.** Name the strongest rival: another reading that also fits the evidence you were shown. Write down what the claim and the rival each predict on a probe. A probe on which they agree doesn't tell them apart, so write at least one on which they differ. This is the third criterion for a prompt pair in lecture 9 of CS 221M (`docs/literature/cs221m-mechanistic-interpretability.md`).
    - *A unit.* The claim is "words for birds", and the rival is "animals that fly". "A bat hung from the beam" separates them: the claim says inactive, and the rival says active.
    - *An answer's route.* Make at least one corrupted prompt separate the two routes (#15122). A claim says that the route adds the numbers in "2 + 3 =". A rival counts up from the last number. On "6 + 1 =", the claim predicts " 7" and the rival " 2". The model must give the claim's answer on that prompt, or the patch shows nothing.

## Checklist when judging

- **Selection.** Was the neuron chosen at random, or picked because it looked clean? (`provenance.selection`)
- **Scan breadth.** Corpus diversity and `snippet_tokens`. Under 256 tokens is a reason to ask for a rescan.
- **Counterfactuals.** The proposer measured these before submitting, so they are a reproduction check, not a prediction (`docs/PROTOCOL.md` §4).
- **A readable low tail.** A reliable token list doesn't show that a unit means something. At GPT-2 L9, random directions in the MLP's input have the same split-half reliability by token as default-on neurons. Some of their lists suggest a theme too (`papers/default-on-poles/README.md`). Compare a claim from a tail with random directions at the same share of tokens.
- **Patching effects.** If only patching, and not ablation, shows an effect, suspect a dormant pathway (Makelov et al.).
- **A condition control for patching.** A random-unit null keeps the inputs and changes the units. Also ask for the other null: the same units, patched between two inputs where the claim predicts no effect. If the effect is as large there, the units carry any difference between the inputs, not the claimed one. See Uprety et al. (`docs/literature/localising-order-effects.md`) and the measure on answer routes (`papers/patching-condition-null/`).
- **Independence.** Prefer a reviewer model that differs from the proposer's. It is recorded as `independent_review` but no longer gated (protocol 0.4), so say in the PR when the same model did both.
