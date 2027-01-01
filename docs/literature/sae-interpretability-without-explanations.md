# Evaluating SAE Interpretability Without Explanations

**Citation.** Gonçalo Paulo and Nora Belrose (EleutherAI). "Evaluating SAE interpretability without explanations". arXiv 2507.08473v1, 11 July 2025. [Paper](https://arxiv.org/abs/2507.08473). Preprint, no venue given. The two scorers are in EleutherAI's [delphi](https://github.com/EleutherAI/delphi) pipeline. The paper gives no dataset link. Open Philanthropy funded the work, and CoreWeave gave the compute.

**Status.** Planned. Issue #15455 would build the paper's intruder test for neuron poles. It would give a score of how readable a pole is, apart from any explanation.

**Read.** On 2026-12-24, a `web-fetch` subagent (a model) read the arXiv abstract page and the HTML full text of v1. It reported Sections 1–6, the code note and the references, with no section summarised. It saw no figure images, only their captions. It did not read the PDF, the full judge prompt or the few-shot examples. The quotes and numbers below are from that report, so small wording differences from the PDF are possible.

## Summary

**Claim.** The interpretability of a sparse-coder latent can be measured with no natural-language explanation. A judge model's intruder accuracy tracks human intruder accuracy closely.

**Method.**

- **Units.** 56 latents, about 14 from each of four TopK SAEs (k = 32). The SAEs read the MLP outputs of SmolLM2 135M at layers 9, 15, 21 and 27. The authors trained them on 10 billion tokens.
- **Intruder detection.** For each prompt, the scorer picks one of ten activation deciles at random. It shows four activating examples from that decile and one intruder, which activates other latents but not this one. The judge names the intruder, so chance is 20%. The scorer marks activating tokens. The intruder gets random marks, as many as the activating examples' mean, rounded down. Each example has at most 32 tokens.
- **Example embedding scoring.** No judge. A small sentence encoder (all-MiniLM-L6-v2) embeds activating examples from one decile and random non-activating contexts. Each query's mean cosine to its own class, minus its mean cosine to the other class, gives an AUROC.
- **Judges and baselines.** Claude Sonnet 3.5 is the main judge, with four open and closed models beside it. The authors labelled prompts by hand. The comparison is with the detection and fuzzing F1 scores of Paulo et al. (2024). The only baselines are chance levels.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Human intruder accuracy, 56 latents | Mean 65%. On the highest decile, 78% |
| Distribution over latents, humans | "one third of latents had a score of over 80%, and only one in seven had a score lower than 30%" |
| Claude Sonnet 3.5 against humans, 56 latents | Correlation 0.84 (Table 1, Pearson). The text gives 0.85 and calls it Spearman |
| Two human labellers, 40 latents | Correlation 0.87 |
| Other judges against humans (Table 1) | Gemini Flash 2.0 0.83, QwQ 32B 0.78, Llama 3.1 70B 0.77, Llama 3.1 8B 0.64 |
| Decile effect | The highest decile "can have up to 20% higher accuracy" than the lowest |
| Intruder from a high decile, others from a low one (Llama 3.1 70B) | About 13%, below chance |
| Example embedding scoring | AUROCs "fairly close to that of random guessing (0.5)". Only the highest decile reaches 0.64–0.70 |
| LLM intruder accuracy against fuzzing F1 and detection F1 (Table 2) | 0.74 and 0.59 |
| Fuzzing F1 against detection F1 (Table 2) | 0.71 |

## Where the claims go beyond the evidence

- **One small model, one SAE type, 56 latents.** All units are TopK SAE latents of SmolLM2 135M. The paper says nothing about neurons, transcoders or a larger model.
- **No null below chance level.** There is no random-init model, no random latent and no shuffled-unit control. A random-init model's units can score well on such tests (Heap et al., `random-transformers-autointerp.md`).
- **The intruder's marks may leak.** The intruder gets the activating examples' mean mark count, rounded down. So on average it has fewer marks than the others. A rule that picks the example with the fewest marks could beat chance without reading the text. This is our inference: the paper reports no such rule.
- **Inconsistent counts and statistics.** The text says 50 prompts for each LLM, and the table captions say 100. The text calls the 0.85 correlation Spearman, and Table 1 says Pearson.
- **No intervals, seeds or corrections.** The dots in one figure scale with the prompt count, not with an interval.
- **Human labels come from the authors.** The authors say the human and the explanation tasks were "not exactly the same". They also say intruder scoring "is entirely correlational, and may not capture the causal effects".

The authors also state that the embedding score has "low sensitivity to the activating token". They suspect that the small encoder underrates latents.

## Use in this repo

**The repo scores explanations, not units.** `open-interpretability score` gives detection, fuzzing and embedding scores for one explanation (`openinterpretability/harness/scoring/explanation_scores.py`). Its embedding score compares the explanation with each window. The paper's embedding score compares windows with windows and needs no explanation. The decision rule uses probes, not these scores (`docs/PROTOCOL.md`).

**The decile effect matches ours.** `docs/analyses/score-by-range.md` finds that detection recall rises from 0.38 in the weakest of 5 bins to 0.51 in the strongest. The paper's "up to 20% higher" on the top decile points the same way. Both show that a test drawn from top examples overrates a unit.

**Our fuzzing decoys already copy the real marks.** Since #3505, decoys copy the count and spacing of the real marks (`scoring-explanations-without-reading-them.md`). The paper's rounded-down intruder marks are the kind of cue that this fix removed. A port of the intruder test must copy marks in the same way.

**What would change.** A low detection score cannot tell "this pole has no readable pattern" from "this explanation is wrong". An intruder score separates them. Issue #15455 builds intruder items from stored scans, runs explanation-free rules on them first, and scores VERIFIED and REJECTED poles. It also scores the trained and random-init GPT-2 units of `docs/analyses/untrained-scores.md` (#5758). There, detection and embedding scores did not separate the arms, but probes did.

**The example embedding score is not worth a separate run.** The paper finds it near chance except on the top decile, and its correlation with human accuracy is 0.48. Our own explanation embedding score was also near chance on trained GPT-2 units: mean AUROC 0.553 (`untrained-scores.md`).
