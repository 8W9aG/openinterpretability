# Knowledge Circuits for Knowledge Manipulation in Large Language Models (CaKE+)

**Citation.** Yunzhi Yao, Ningyu Zhang, Buqiang Xu, Hao Deng, Xu Wang, Shumin Deng, Mengru Wang, Xiang Wang and Huajun Chen. Ningyu Zhang is the corresponding author. Xu Wang's affiliation is printed as "HongKong Univesity". Xiang Wang is at the University of Science and Technology of China, and the others are at Zhejiang University. "Knowledge Circuits for Knowledge Manipulation in Large Language Models". [arXiv:2612.09775](https://arxiv.org/abs/2612.09775) [cs.CL], version 1 of 6 December 2026, the only version. Preprint, no venue given. It extends the authors' conference paper on CaKE ([arXiv:2503.16356](https://arxiv.org/abs/2503.16356), EMNLP 2025 in its arXiv comment).

- **Code.** The paper links `https://github.com/zjunlp/CaKE+`. That address returned a 404 error on 2026-12-08. The repository of the first version, <https://github.com/zjunlp/CaKE>, exists. Its README does not mention CaKE+. We saw no link to data.
- **Tools and funding.** Gemini 2.5 Pro wrote the question templates for the training data. The HTML has no funding statement.

**Status.** Planned. It is evidence for the fix campaign (#5220), which compares a fix at explained sites with a fix at every MLP and at random sites. No code, skill or protocol in this repo depends on it. The maintainer designs the campaign, so this page does not change it.

**Read.** On 2026-12-08, the abstract page and the HTML of version 1. A `web-fetch` subagent read both for this page's author, a model (Claude Opus 5.5). The author then downloaded the HTML and checked the numbers on this page against its text. We have the paper's own text for Sections I to VI and Tables I to VII. We saw only the captions of Figures 1 to 8, so we have no values from Figure 6. The HTML has no appendix. We did not read the PDF, the code or the body of the first CaKE paper.

## Summary

**Claim.** A fact is not only a local memory in the MLP layers. A distributed circuit extracts it, moves it and uses it. An editor that changes only MLP layers can therefore pass a direct question and fail a multi-hop question. CaKE+ trains on data that uses the new fact in reasoning, and limits the update to parts of the circuit. The authors report better multi-hop answers over a sequence of edits.

**Method.**

- **Models.** LLaMA3-8B-Instruct and Qwen2.5-7B-Instruct. The stability study uses Qwen2.5-7B and three variants: instruction-tuned, math-specialised and RL-tuned.
- **Multi-hop analysis.** The data is a set of 82,021 two-hop questions from *Hopping Too Late*. PatchScope looks for the bridge entity, the second relation and the answer at two token positions. Activation patching at the last token then replaces the entity or the relation. The authors also patch failed questions, within a position and from the first hop's position to the last.
- **Circuit discovery.** EAP-IG scores each edge between components, with five integration steps. It approximates the effect of patching an edge from gradients.
- **Choosing what to edit.** A short LoRA run of 2 to 3 epochs tunes a copy of the model on the edit data. The authors compare the circuits before and after it, and find the layer that changes most. They select the nodes that connect to the changed edges. One selection serves a whole batch of facts.
- **Data.** Each fact gets plain statements and two kinds of reasoning task. One kind hides the subject behind a made-up attribute, such as the colour of a person's clothes. The other uses the new fact as a middle step, such as a page number in a book.
- **Loss.** Cross-entropy on the answer plus $\lambda$ times the KL divergence from the model before the batch. LoRA updates only the selected parts, and the authors merge it into the weights after each batch.
- **Baselines.** WISE, RECT, AlphaEdit, UltraEdit, plain LoRA and the first CaKE. ROME and MEMIT appear only in the general benchmarks and, for ROME, in the test of edit position.
- **Metrics.** The model generates a full response, and the target answer must appear in it. *Efficacy* uses the edited question, *generality* uses paraphrases, *portability* uses multi-hop or follow-up questions, and *locality* uses unrelated questions.

**Findings, as the source reports them.** All numbers are percentages.

| Setting | Result |
| --- | --- |
| Activation patching at the last token (Table I) | Entity: LLaMA3 85.35, Qwen2.5 97.29. Relation: 56.20 and 55.40 |
| Circuit overlap across Qwen2.5-7B variants (Section III-D) | Nodes over 80. Edges about 80 after SFT, and about 53 after continued pre-training or RL |
| HalluEditBench, LLaMA3, efficacy / generality / portability / locality (Table IV) | Unedited 0.10 / 13.60 / 17.64 / 72.10. LoRA 25.70 / 22.40 / 9.56 / 11.60. UltraEdit 47.40 / 35.20 / 13.28 / 35.80. CaKE+ 75.00 / 70.50 / 19.20 / 33.30 |
| The same, Qwen2.5 | Unedited 5.30 / 9.40 / 13.78 / 24.40. AlphaEdit 45.40 / 38.35 / 13.00 / 3.50. CaKE+ 51.80 / 47.20 / 17.88 / 2.30 |
| MQuAKE-T, efficacy / portability, LLaMA3 | LoRA 77.60 / 56.50. AlphaEdit 95.90 / 25.10. CaKE 85.75 / 36.80. CaKE+ 89.05 / 63.70 |
| The same, Qwen2.5 | LoRA 89.25 / 64.20. CaKE 89.50 / 66.00. CaKE+ 91.30 / 66.40 |
| WikiBigEdit, portability | LLaMA3: unedited 15.00, CaKE 17.00, CaKE+ 17.40. Qwen2.5: unedited 11.20, LoRA 14.30, CaKE+ 20.10 |
| General benchmarks, LLaMA3, CSQA / BBH / MMLU / GSM8K (Table V) | Unedited 76.09 / 67.89 / 63.83 / 75.20. UltraEdit 57.25 / 52.63 / 63.01 / 72.01. CaKE+ 62.16 / 59.16 / 58.23 / 60.05 |
| The same, Qwen2.5 | Unedited 82.31 / 33.39 / 71.80 / 82.26. UltraEdit 79.44 / 21.61 / 69.56 / 76.88. CaKE+ 79.44 / 51.16 / 69.91 / 67.55 |

The ablation is on one model and one dataset, Qwen2.5 on WikiBigEdit (Table VI):

| Arm | Efficacy | Generality | Portability | Locality |
| --- | --- | --- | --- | --- |
| Plain LoRA | 26.90 | 20.65 | 14.30 | 3.60 |
| Without circuit-aware data | 27.40 | 20.10 | 10.90 | 3.60 |
| Without circuit localisation | 34.30 | 29.10 | 18.80 | 5.00 |
| Without the KL loss | 46.60 | 17.50 | 13.92 | 6.10 |
| Full CaKE+ | 53.60 | 42.70 | 18.90 | 6.80 |

## Where the claims go beyond the evidence

**Localisation does not improve the multi-hop score in the paper's own ablation.** The full method scores 18.90 on portability, and the arm without localisation scores 18.80. Localisation raises efficacy by 19.3 points and generality by 13.6. So in this test it helps the model learn the edit and its paraphrases. The multi-hop gain goes with the training data and the KL loss: without them, portability is 10.90 and 13.92. The abstract presents the circuit constraint as part of what improves multi-hop use.

**The arm without localisation is not one clear control.** The text says that it updates "the full layers or random components". These are two different controls, and the table has one row. The paper gives no parameter count for any arm. So the row does not show that the chosen circuit beats a random set of the same size.

**The circuits have no reported test of their own.** The paper gives no faithfulness or completeness score for an EAP-IG circuit, no threshold for an edge and no random-circuit baseline. The patching in Table I tests hidden states at a position. It does not test the heads and MLP layers that the edit selects. The node overlap of over 80% has no chance level beside it.

**"Maintaining locality" does not fit the tables.** On HalluEditBench, locality falls from 72.10 to 33.30 on LLaMA3, and from 24.40 to 2.30 on Qwen2.5. GSM8K falls by about 15 points on both models. UltraEdit loses 3 to 5 points there. The authors do say that every editor, theirs included, degrades the model, and that CaKE+ loses more than UltraEdit on GSM8K.

**The portability gains are uneven.** On MQuAKE-T with Qwen2.5, CaKE+ scores 66.40, the first CaKE 66.00 and plain LoRA 64.20. On WikiBigEdit with LLaMA3, the gain over the first CaKE is 0.40. The large gain on MQuAKE-T is on LLaMA3 only.

**No seeds, no intervals and no sample sizes.** Each cell is one number. The paper does not give the number of edits in a sequence or the batch size. It also omits the value of $\lambda$ and the data for the KL term. The conclusion says "for thousands of times", and no table shows a score against the number of edits.

**The text and the tables disagree in places.**

- Section V-C claims "+17.40%" portability over CaKE on WikiBigEdit with LLaMA3. In Table IV, 17.40 is the score itself, and the gain is 0.40.
- The gain in generality over UltraEdit on HalluEditBench is printed as 25.3. The table's scores give 35.3.
- For Qwen2.5 on MQuAKE-T, the printed gains of 2.05 and 2.20 are over LoRA. The best earlier method there is CaKE, and the gains over it are 1.80 and 0.40.
- The full method's portability on WikiBigEdit with Qwen2.5 is 20.10 in Table IV and 18.90 in Table VI.
- The row "without circuit-aware data" has the same four numbers as the first CaKE in Table IV. But the introduction lists only the localisation and the constraint as new modules. So the first CaKE already had that data. So one of the two labels may be wrong, and the effect of the data in this ablation is uncertain.
- The caption of Table IV says three models, and the table has two.

**Credit to the authors.** They score generated text and not token probabilities, which is the stricter test. They include plain LoRA as a baseline, and an ablation for each part of the method. The text also names some of the cases where another editor wins.

## Use in this repo

**The paper asks the question of #5220's arms B, C and D, and does not settle it.** Arm B edits the sites that the explanation points to. Arm C edits every MLP, and arm D edits random sites with the same parameter count. The paper's one row without localisation could be like C, like D or a mix. Its result supports a localised edit on efficacy and generality, and shows no gain on multi-hop questions. The campaign's separate arms would tell these cases apart.

**It is weak evidence against Hase et al., not a refutation.** [Does Localization Inform Editing?](does-localization-inform-editing.md) found that Causal Tracing does not predict the best layer to edit. CaKE+ does not localise where the model stores the fact. It finds the parts that change most in a short trial of the edit itself. That is closer to a search for trainable sites than to an explanation of the old answer. [Mechanistic Unlearning](mechanistic-unlearning.md) has the cleaner design, with matched parameter counts and a random arm.

**The repo's explanations localise something else.** A VERIFIED route says which units make the current answer. The CaKE+ selection says which parts a trial edit moves. #5220 does not plan a trial-edit arm. This page records the difference as evidence only.

**The KL term matches the campaign's retain loss.** #5220 trains with $\lambda$ KL(base ‖ fixed) on retain prompts and sweeps $\lambda$ from 0 to 10. In Table VI, the arm without the KL term loses 25.2 points of generality and 0.7 points of locality. So in this test the term helps paraphrases more than unrelated facts. The paper gives no value of $\lambda$, so it does not help to choose one.

**Training on uses of the fact agrees with the campaign's proxy questions.** #5220 fits a fix on proxy questions and tests it on held-out ones. The CaKE+ data does a similar thing with made-up attributes. [MQuAKE](mquake.md) showed that a test on the edited fact alone overstates an edit. This paper's AlphaEdit row on LLaMA3 repeats that pattern: efficacy 95.90 and portability 25.10 on MQuAKE-T.

**Benchmarks are a coarse measure of side effects.** The paper measures unrelated questions and four general benchmarks. It does not say which units or routes broke. The repo can test that for each explanation. In `papers/rome-sequence/`, 100 ROME edits in turn at layer 2 of pythia-70m wore down the 88 explanations above that layer. Their number fell steadily with the weight distance, as $88 \, e^{-0.24 d}$. Random edits of the same norms erased them faster, at a rate of 0.34. CaKE+ has no such random control.

**Stable nodes do not show that a circuit still does the work.** The paper infers from the node overlap that edits to a circuit survive later training. It never edits a model and then trains it further. `papers/route-keep/` tested one route of Qwen2.5-0.5B on the instruct model. The route still sufficed, with 0.57 of the answer, but it was no longer necessary: its ablation share fell from 0.59 to 0.35. That is one route on a smaller model, so it is a caution and not a counterexample.

**The "Hamlet" failure looks like the #4781 failure.** In Section V-H, the model decodes "England" at layers 23 to 25 and then answers "Denmark", because the prompt names Hamlet. In #4781, pythia-70m ranks " months" fourth and answers " days" from the first clause. In both, a word in the prompt beats the right answer. The paper shows one example with a logit lens and no intervention, so it adds no mechanism to #5015.

**No new issue.** The controls that the paper lacks are already arms C and D of #5220. The evidence goes on #5220 as a comment.
