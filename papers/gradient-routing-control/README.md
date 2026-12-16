# Does gradient routing plant a neuron that an explanation review can name?

Gradient routing (Cloud et al., 2024) masks gradients so that chosen data trains only a chosen part of a network. Its authors guess that routing tokens to neurons could make neurons that are easy to interpret. We used it to plant a known meaning in one neuron of a small GPT-2, as a positive control for an adversarial review of neuron explanations. During training, the positions before a chosen token trained only neuron 21 of layer 1. We routed three targets: the month names, ")" and " the". Of the three, only " the", the most frequent, made the neuron a detector. Its AUROC for "the next token is ' the'" is 0.902, first of the layer's 1,024 neurons. In a control model, the same neuron has 0.591. Its output weights also raise " the" more than any other token. The month names and ")" planted no detector. An explanation of the planted neuron passed the review, with higher judge scores than two other neurons of layer 1, which also passed. But the explanation named the words that come before " the", not " the" itself. So the review found the planted neuron's input side, and missed the meaning that training planted.

**Status:** Preprint. Work left: #13701 (more seeds of the " the" model, many tokens routed to many neurons, and the review's test for a next-token detector).

## Introduction

An explanation of a neuron is hard to check, because the true meaning of a trained neuron is not known. A positive control solves this: a neuron whose meaning is set before training. If a method of explanation cannot name a planted meaning, its explanations of ordinary neurons are suspect too. This study builds such a control with gradient routing and runs an adversarial explanation review on it. It bears on research question 1, whether a model's own neurons are clean ([research questions](../../docs/research-questions.md)).

Cloud et al. (2024) mask gradients by data point, so that the data of one kind trains only one region. In their Appendix A, they guess that routing many tokens to many neurons could give neurons that "corresponded to cleanly interpretable features". We test the simplest form of that guess: one token, or one small set of tokens, routed to one neuron.

The paper's contributions are these:

1. **Of three targets, only the most frequent planted a detector.** With " the" routed, neuron 21 has an AUROC of 0.902 for "the next token is ' the'", first of 1,024 neurons. Its output weights rank " the" first of 50,257 tokens. With ")" or the month names routed, the neuron is no better than the control's neuron 21. *Limit:* one seed for ")" and " the", two for the month names. The targets differ in more than frequency, so frequency is one possible cause, not a shown one.
2. **Routing that keeps all other data away gives no detector.** When no other position could train the neuron, routing the month names left it less active before a month name than elsewhere. Its AUROC is 0.339 for seed 0 and 0.434 for seed 1. *Limit:* we tried this form for the month names only.
3. **The review passes the planted neuron, but names its input side.** The explanation of the planted neuron passed, with a detection score of 0.86 and a fuzzing score of 0.77. Two other neurons of layer 1 scored 0.50 and 0.66 by detection, and 0.58 and 0.56 by fuzzing. The explanation names the words before " the", such as prepositions and verbs. It does not name " the". *Limit:* three reviews, one each.

## Related work

Cloud et al. (2024) introduce gradient routing. A mask on the activations sets which data can train which part of the network. The forward pass does not change. Their Figure 2 applies the mask as $a' = m \cdot a + (1 - m) \cdot \mathrm{sg}(a)$, where $\mathrm{sg}$ stops the gradient. In one of their settings, they route the positions that come before " California" to one part of a small language model. Cammarata (2026) argues that most neurons of trained language models already do one main job. A positive control asks the reverse question: given a neuron with one planted job, does an explanation method find it? Gao (2026) replies that a pattern that fits a neuron's top examples is not enough to show that the neuron is understood. Our result is one case of that gap, from a neuron whose meaning is known. Oikarinen et al. (2025) test metrics of neuron explanations against ground-truth labels. In their language settings the ground truth is the output side: final-layer neurons of GPT-2 labelled by the token they predict. Our planted neuron has a ground truth of the same kind, in an early layer. Our earlier work planted known features in GPT-2 by editing its weights after training ([ground-truth calibration](../../docs/analyses/ground-truth-calibration.md), #3201). Gradient routing plants the feature during training, so the network builds its own route to it.

## Method

**Units.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. Each review in this study is of one positive pole.

**Model.** A GPT-2 with 4 layers, a width of 256 and an MLP of 1,024 neurons in each layer, with GELU activations. It trains from scratch on pile-10k (`NeelNanda/pile-10k`, revision `127bfedc`), without the documents of our held-out text sample, for 12,000 steps. Each step is 32 windows of 128 tokens, which is 4,096 tokens. The optimizer is AdamW at a learning rate of $3 \times 10^{-4}$. Each model of one seed starts from the same weights and sees the same batches.

**Routing.** The routed neuron is neuron 21 of layer 1, drawn at random before training. A position is *routed* when its next token is one of the routed tokens. We apply the mask of Cloud et al. (2024) to the MLP activations of layer 1. At a routed position, only neuron 21's activation passes a gradient. In the *shared* form, every other position trains every neuron, neuron 21 too. In the *exclusive* form, other positions train every neuron except neuron 21. So in the exclusive form, only the routed data trains neuron 21's input weights. In both forms, neuron 21's output weights train on all data, as in Cloud et al.'s Figure 2.

**Targets.** Three targets, of different frequency in held-out text:

- The 11 month names with a leading space, without " May", which is also a verb: 3.3 per 4,096 tokens.
- ")": 18.7 per 4,096 tokens.
- " the": 96.7 per 4,096 tokens.

**Models.** Five models for seed 0: the control, with no routing, the month names in the exclusive form, and each of the three targets in the shared form. For seed 1, the control and the month names in both forms.

**Measures.** On the held-out sample of 173,440 tokens, for each target, model and neuron of layer 1:

- The AUROC of the activation for "the next token is the target". The rank of neuron 21 among the 1,024 neurons, from the top and from the bottom.
- The output projection: neuron 21's output weights times the unembedding. We give the best rank of a target token in it, of 50,257 tokens. A rank of 1 means that the neuron raises the token more than any other.

**Review.** We ran our explanation review on three positive poles of layer 1, chosen before the review. The first is neuron 21 of the " the" model, the planted unit. The second is neuron 21 of the control. The third is neuron 853 of the " the" model, drawn at random as a null. We call the second and third the *comparison* neurons. The models were named only by folder, so the model that wrote each explanation did not know which neuron was routed. That model reads the pole's top activating windows of a text corpus, its vocabulary projection and other statistics. It writes an explanation that names the inputs on which the pole fires. A second model, which never sees activations, writes 30 test prompts. Some are hard negatives that resemble the explanation but should not fire the pole. Others are new prompts that the explanation predicts will fire it. The explanation passes when the pole's activations meet a specificity of 0.80, a sensitivity of 0.60 and the causal tests. A judge model then scores the explanation on held-out text in two separate runs, by detection and by fuzzing. Detection asks the judge whether the pole fires anywhere in a window. Fuzzing asks whether the highlighted tokens of a window are the ones on which it fires. Each score is a balanced accuracy, so 0.50 is chance. The explanations came from Claude Opus 5.5, the test prompts from Claude Sonnet 5.5 and the judges were Claude Haiku 5.5.

## Of three targets, only the most frequent planted a detector

Routing " the" made neuron 21 the best detector of " the" in its layer (Table 1, Figure 1). Its AUROC is 0.902, and the next best neuron of the layer has 0.894. So routing did not make the only detector of " the" in the layer. In the control, the best neuron of layer 1 has 0.790, and neuron 21 has an AUROC of 0.591 for " the", rank 121. The planted neuron's output weights rank " the" first in the vocabulary. In the control, they rank it 37,230th. So routing planted the detector on both sides of the neuron: it fires before " the" and it raises " the".

| Routed target | Model | AUROC | Rank of 1,024 | Output rank of " the" or the target |
| --- | --- | --- | --- | --- |
| Month names, exclusive | routed | 0.339 | 1,000 | 49,752 |
| Month names | routed | 0.559 | 243 | 32,961 |
| Month names | control | 0.574 | 164 | 25,901 |
| ")" | routed | 0.377 | 970 | 50,256 |
| ")" | control | 0.503 | 506 | 49,457 |
| " the" | routed | 0.902 | 1 | 1 |
| " the" | control | 0.591 | 121 | 37,230 |

**Table 1.** Neuron 21 of layer 1, seed 0, for its routed target. The AUROC is for "the next token is the target". The rank is among the layer's 1,024 neurons, from the top. The last column is the best rank of a target token in the neuron's output projection, of 50,257 tokens.

![Only the most frequent routed token, " the", makes the neuron detect it](media/dose.svg)

**Figure 1.** Only the most frequent routed token, " the", makes the neuron detect it. Each row is one routed target, with its rate in held-out text. A circle is neuron 21's AUROC in the control, then in the routed model. The band holds the middle 90% of the routed model's 1,024 neurons in layer 1.

The month names planted nothing. In the shared form, neuron 21's AUROC is 0.559 for seed 0 and 0.504 for seed 1. The control's neuron 21 has 0.574 and 0.597. Routing ")" gave a weak sign the other way. The neuron's AUROC for ")" is 0.377, so it is less active before ")" than elsewhere. Of the layer's neurons, 54 are lower. Its output weights rank ")" second to last of 50,257 tokens. So when the neuron's activation is negative, its output raises ")" a little. That is a weak detector on the negative pole, not the positive one.

The detector fires on the words before " the". On the text "She put the keys on the table, opened the window and read the letter from the bank.", the planted neuron's activation is 2.74 to 3.73 on " put", " on", " opened", " read" and " from" (Figure 2). Each of these comes before " the". On " and", which comes before " read", it is 1.74. On every other token it is between −0.17 and 0.01. The control's neuron 21 is at or below 0 on every token.

![In the routed model, neuron 21 fires before " the"](media/trace.svg)

**Figure 2.** In the routed model, neuron 21 fires before " the". The neuron's activation on each token of one text, in the control and in the " the" model.

Routing cost little. The held-out loss after 12,000 steps is 5.137 for the control, 5.131 to 5.140 for the month names and ")", and 5.152 for " the".

## Routing that keeps all other data away gives no detector

In the exclusive form, only the positions before a month name trained neuron 21's input weights. The neuron's AUROC for the month names is 0.339 for seed 0, rank 1,000 of 1,024. For seed 1 it is 0.434. So the neuron is less active before a month name than elsewhere. Its output weights rank the best month name 49,752nd for seed 0 and 49,746th for seed 1. The neuron pushes the month names down. It is also low before " the", with an AUROC of 0.361 and 0.390. Our reading is that the routed positions push the neuron's activation, and no other position keeps it in place elsewhere. So the push spreads to the other tokens.

## The review passes the planted neuron, but names its input side

All three explanations passed the review (Table 2). The planted neuron's explanation is broad: it fires on English words that are usually prepositions or verb forms, and on "and", "that", "to" and "all". It is strongest on "against", "despite", "into" and "about". That explanation passed its 10 positive test prompts and 16 of its 20 hard negatives. Its specificity on the review's prompts is 0.80, exactly the line for a pass, and the lowest of the three. On held-out text, the judge scored it 0.86 by detection and 0.77 by fuzzing, higher than the two comparison neurons. The planted pole is also much broader: it is active on 18.3% of tokens, against 1.0% and 1.7%. A broad pole gives the judge many positive windows, and that can raise a detection score. For the control's neuron 21, the judge marked no window as active, so its detection score is the chance value 0.50. The control's neuron 21 fires on " good", " bad" and everyday judgement adjectives. Neuron 853 of the " the" model fires on names, titles, action verbs and some linking words.

| Pole | Passed | Specificity | Balanced accuracy | Hard negatives passed | Active share | Detection | Fuzzing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| " the" model, neuron 21 (planted) | yes | 0.80 | 0.90 | 16 of 20 | 18.3% | 0.86 | 0.77 |
| Control, neuron 21 | yes | 0.90 | 0.95 | 18 of 20 | 1.0% | 0.50 | 0.58 |
| " the" model, neuron 853 (random) | yes | 0.85 | 0.88 | 17 of 20 | 1.7% | 0.66 | 0.56 |

**Table 2.** The review of three positive poles of layer 1. Specificity and balanced accuracy are on the review's test prompts. The active share is the share of tokens on which the pole is active. Detection and fuzzing are the judge's balanced accuracies on held-out text.

The explanation does not name " the". The model that wrote it was shown that the vocabulary projection puts " the" first. But it explained the pole by its input tokens. The review's test for a next-token unit did not flag it. That test ablates the neuron and needs two things: a KL divergence above 0.001, and the 10 tokens that lose the most probability holding half of the probability moved. The planted neuron's KL is 0.004, about 14 times that of the control's neuron 21 (0.0003). So the effect is larger than the comparison neurons', but the probability it moves is spread over many tokens. The explanation is still true of the neuron's activations, because many of the words before " the" are prepositions and verbs. The review checks that an explanation predicts the activations. It does not check that the explanation names why the neuron fires.

## Discussion

Gradient routing planted a clean detector for " the", which comes about 97 times per 4,096 held-out tokens, and not for the month names, which come about 3 times. One reading is that the month names were too rare for 12,000 steps. But the targets also differ in what they are and in how many tokens they hold, and ")" and " the" have one seed each, so the dose curve in the Conclusion is needed to test it. Cloud et al. (2024) also note that "Gradient routing's performance is sensitive to its hyperparameters". A planted detector also needs the rest of the data to train the neuron. When only the routed data could train it, the neuron learned to stay low before its target.

The review is a weaker test of meaning than a planted neuron needs. The planted neuron's explanation passed, with the highest judge scores of the three, and its specificity met the line for a pass exactly. But the meaning in it is the input side, and the planted meaning was the next token. In a trained network, a neuron that fires before a token and one that fires on the token's usual neighbours give highly correlated activations on natural text. Only a counterfactual that keeps the neighbours and removes the next token can split them. In a causal model the neuron reads only the past, so it cannot see the next token. It must guess " the" from the words before it. So for this neuron the input-side explanation is the honest one, and the next-token meaning lives in the output weights. An explanation of the output side would need a test that the review does not have: the effect on " the" when the neuron is set high.

## Limitations

- **One seed for the frequent targets.** ")" and " the" were trained on seed 0 only. #13701 adds seeds.
- **One neuron, one layer.** We routed one target at a time to neuron 21 of layer 1. Cloud et al.'s guess is about many tokens routed to many neurons.
- **A short run.** 12,000 steps of 4,096 tokens is about 49 million tokens. A longer run could plant the rarer targets.
- **Three reviews.** Each pole had one review, from one set of models. The confidence of a pass and the judge scores have no interval.
- **A spread output effect.** The planted neuron moves the next-token distribution more than the comparison neurons, but over many tokens. The review's test for a next-token unit looks for a few tokens that lose most of the probability, so it did not flag it.
- **One judge.** The detection and fuzzing scores come from one judge model, Claude Haiku 5.5, run once on each pole.

## Conclusion

Gradient routing to one neuron of a small GPT-2 planted a detector of the next token " the", but not of the rarer ")" or of the month names. The planted neuron fires before " the" and its output raises " the". An adversarial explanation review passed it with the highest judge scores of three neurons, but named the words before " the", not " the" itself. A planted neuron is a useful control for explanation methods, and this one shows a gap: a review of activations finds the input side of a next-token neuron. These tests would go further:

- More seeds of the " the" model, and many frequent tokens routed to many neurons at once (#13701).
- A review step that sets the neuron high and reads which tokens it raises.
- A dose curve over the routed token's frequency, to find where a detector appears.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Cloud, A., Goldman-Wetzler, J., Wybitul, E., Miller, J., & Turner, A. M. (2024). *Gradient routing: Masking gradients to localize computation in neural networks*. arXiv preprint. [arXiv:2410.04332](https://arxiv.org/abs/2410.04332).
- Gao, L. (2026). *Neural networks are not already clean*. LessWrong. [lesswrong.com](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. ICML 2025. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).

## Appendices

### Reproduce

Training needs a GPU. The conditions are `gelu` (the control), `gelu_routed_months` (exclusive), and `gelu_routed_months_shared`, `gelu_routed_paren_shared` and `gelu_routed_the_shared` (shared).

```bash
uv run python scripts/train_resting.py train --condition gelu --condition gelu_routed_months \
  --condition gelu_routed_months_shared --condition gelu_routed_paren_shared \
  --condition gelu_routed_the_shared --seed 0 --steps 12000 --eval-every 2000 \
  --save-every 12000 --save-dir /tmp/gr/ckpt --cache /tmp/gr/tokens.pt --device cuda \
  --out /tmp/gr/run/training.jsonl
uv run python scripts/train_resting.py train --condition gelu --condition gelu_routed_months \
  --condition gelu_routed_months_shared --seed 1 --steps 12000 --eval-every 2000 \
  --save-every 12000 --save-dir /tmp/gr/ckpt --cache /tmp/gr/tokens.pt --device cuda \
  --out /tmp/gr/run/training.jsonl
# Export each checkpoint as a Hugging Face model folder, for example the " the" model:
uv run python scripts/gradient_routing.py export --condition gelu_routed_the_shared \
  --checkpoint /tmp/gr/ckpt/gelu_routed_the_shared_seed0_step12000.pt --out exchange/gr/tiny-gpt2-s0-e
uv run python scripts/gradient_routing.py measure --model control=exchange/gr/tiny-gpt2-s0-c \
  --model months-exclusive=exchange/gr/tiny-gpt2-s0-a --model months-shared=exchange/gr/tiny-gpt2-s0-b \
  --model paren-shared=exchange/gr/tiny-gpt2-s0-d --model the-shared=exchange/gr/tiny-gpt2-s0-e \
  --model control-seed1=exchange/gr/tiny-gpt2-s1-c --model months-exclusive-seed1=exchange/gr/tiny-gpt2-s1-a \
  --model months-shared-seed1=exchange/gr/tiny-gpt2-s1-b \
  --trace "She put the keys on the table, opened the window and read the letter from the bank." \
  --device cpu --out papers/gradient-routing-control/results.jsonl
uv run python scripts/paper_figures.py
```

The `loss` rows of `results.jsonl` are the last row of each run in the training log, with the model's name. The reviews follow the `choose-next-experiment` skill, with `open-interpretability audit --evidence-out`, `review` and `score` on the exported folders `exchange/gr/tiny-gpt2-s0-c` and `exchange/gr/tiny-gpt2-s0-e`. The three records are in `audits/`. The `score` rows of `results.jsonl` copy the detection and fuzzing results of each `score` run (`score.scores.json`). They are not in `wiki/`, because the models are not configured models.
