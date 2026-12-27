# Native neurons against learned dictionaries, at equal effort

Do a model's own neurons explain it as well as a learned dictionary does? We put random neuron poles and random transcoder latents through one adversarial review, with one audit per unit. On GPT-2 small, 93% of the latents that fire pass, against 50% of the positive poles. On Qwen2.5-0.5B the order is the same, 93% against 75%, but the gap is not significant, and the agents used more tokens on the latents. The passing poles explain more of the MLP output's variance at 40 audits each: about ten times as much as the passing latents on GPT-2, and about twice as much on Qwen2.5-0.5B. A pass also has limits. On other parts of the scanned text, most explanations that pass on Qwen2.5-0.5B barely find their unit's active text, in both bases. On the same model, native poles beat a random rotation of themselves, 18 of 30 against 1 of 30. A decomposition of GPT-2's weights finds no basis better than the neurons. So the neurons are a privileged basis. A learned dictionary gives narrower units, which are easier to explain on GPT-2 but carry less of the model.

**Status:** Published 2026-12-23. Changes since are in the addenda at the end.

## Introduction

Much interpretability work on language models does not explain the model's own neurons. It first learns a dictionary, a wider set of sparse units trained to reconstruct one layer, and then explains those units. The usual reason is that a single neuron often responds to several unrelated things, so that a short explanation of it seldom holds. A dictionary is meant to split such mixtures into narrower units. The dictionary is a second model, though, and it reconstructs the layer only in part. If a model's own neurons can be explained about as often, the case for that extra step is weaker.

Earlier comparisons leave this question open, because they measure different things. Some count how many units a task's circuit needs. Others judge whether a unit looks readable. We know of no study that puts native neurons and dictionary units through one adversarial test of their explanations, with the same agents and the same effort for each unit. A fair comparison must also count a whole layer, because a dictionary has many more units than the layer has neurons.

This paper makes that comparison on two models, GPT-2 small (Radford et al., 2019) and Qwen2.5-0.5B. Following Cammarata (2026), we study each neuron one sign at a time, and call one sign of a neuron a *pole*. We compare random positive poles with random latents of a transcoder, a dictionary trained to stand in for the MLP (Dunefsky et al., 2024). An explanation of either kind of unit *passes* when it survives an adversarial review, in which a second model writes test prompts meant to break it. We then ask whether the native basis is special at all. One test audits a random rotation of the neurons of Qwen2.5-0.5B, so that model carries both comparisons. Another decomposes GPT-2's weights with no basis given in advance.

The question is research question 3, *Do native neurons explain a model as well as learned dictionaries do?* ([research questions](../../docs/research-questions.md)).

The paper's contributions are these:

- A comparison of 40 transcoder latents that fire and 40 positive neuron poles of GPT-2 small, under one review protocol, one agent pair and one audit per unit.
- The same comparison on Qwen2.5-0.5B, the model of the rotation test, with each explanation also scored on new text that neither agent chose.
- A record of the effort per audit in each arm, measured as the size of each agent's prompt.
- An extrapolation of the per-unit shares to a whole layer. It shows that the comparison turns over when the cost and the yield of a layer are counted.
- A measure of how much of the MLP output the passing units of each basis explain, which is additive over units, and its value for both arms at an equal number of audits.
- Two tests of whether the native basis is privileged: a random-rotation null on Qwen2.5-0.5B, and a parameter decomposition of GPT-2 small.

## Related work

**Superposition and dictionaries.** Elhage et al. (2022) show in toy models that a network can store more features than it has dimensions, which they call superposition. In their models, superposition gives polysemantic neurons. They write that in large language models "it actually seems rare for neurons to correspond to clean features". That view motivates learned dictionaries. Dunefsky et al. (2024) train transcoders, wide and sparse MLPs, "to faithfully approximate the original narrower MLP sublayer’s output" (§1), and they read circuits through the transcoders' latents. Marks et al. (2025) build circuits from the features of sparse autoencoders, in place of what they call "polysemantic and difficult-to-interpret units" such as neurons. For their editing method, they judge that "essentially none of the neurons are interpretable". We do not repeat their test. We instead give a written explanation of each kind of unit the same adversarial review, and count how often it survives.

**The case for the neuron basis.** Recent work finds more structure in neurons than that view expects. Arora et al. (2026) find that circuits are sparse in the neuron basis. On Llama 3.1 8B, a circuit of MLP neurons is about 100 times smaller than a circuit of MLP outputs at the same faithfulness. They call neurons "as sparse a feature basis as SAEs". Shabalin and Piotrowski (2026) split each gated neuron by the sign of its activation, as our poles do. They find that many transcoder features are neuron features, whose encoder and decoder both align with one neuron. Only those features match the MLP in the same way across training runs. They conclude that neurons are "a stronger basis for interpretability than commonly assumed". Tigges et al. (2026) also read each pole apart, on a large mixture-of-experts model. They report that a pole's positive and negative values "usually (but not always)" have unrelated roles. In their count, 69% of poles have one mode that causes at least 90% of the KL damage when the pole is ablated. We measure a different quantity from these studies: how often a unit gets an explanation that survives review.

**Privileged bases and parameter decomposition.** Elhage et al. (2022) call a basis privileged when an activation function breaks the rotation symmetry of a layer. They also note that "having a privileged basis doesn't guarantee that features will be basis-aligned". A random rotation of a layer's neurons is therefore a direct null for the native basis. Arora et al. (2026) do not compare the neuron basis with such a rotation, and we run one. Stochastic Parameter Decomposition (Bushnaq et al., 2025) gives a second test. It splits each weight matrix into rank-one subcomponents that sum to the matrix. If it found the neurons from a random start, the neurons would be special to the weights themselves, and not only to the reader.

## Method

**Units.** A neuron in a transformer's MLP can carry one meaning when its activation is strongly positive and another when it is strongly negative. We study one side at a time, and call it a *pole*. We write L3/N47+ for the positive pole of neuron 47 in layer 3. A *transcoder latent* is one hidden unit of a transcoder. A transcoder is a wide MLP with sparse ReLU units, trained to give the original MLP's output from the original MLP's input (Dunefsky et al., 2024). We write L9/F6460 for latent 6460 in layer 9. Below, a *unit* is a pole or a latent.

**The audit and the review.** Each unit gets one *audit*. One agent reads the unit's strongest examples on a scan of text, and writes an explanation. The explanation is a sentence that says on which text the unit fires. A second agent then writes test prompts meant to break the explanation, without access to the unit's activations. *Hard negatives* are near misses that the explanation says should not fire the unit. *Positive test prompts* are new texts that it says should fire the unit. A test prompt fires the unit when the unit's peak on it reaches 0.25 of the unit's maximum, which we call the *threshold*. *Specificity* is the share of hard negatives that stay below the threshold, and *sensitivity* is the share of positive test prompts that reach it. The *balanced accuracy* of an explanation is the mean of its sensitivity and its specificity.

**Tests and verdicts.** The review's *tests* are what an explanation must pass. The main tests ask for a specificity of at least 0.80 and a sensitivity of at least 0.60, with enough hard negatives and positive test prompts. Other tests ask that the first agent's predicted counterfactual pairs reproduce on the model, and that the explanation beats a baseline of token identity. A further test compares any claim that the unit anticipates the next token with a measured profile. An explanation *passes* when every test passes, and we then call its unit *passing*.

**Dead draws.** Units are drawn at random by layer and index. A *dead draw* is a unit that never fires on the scan. It has no strongest examples, so it cannot be audited.

**Shares and tests.** For $k$ passing units out of $n$, the share is $\hat{p} = k/n$. We give each share a 95% Wilson score interval. With $z = 1.96$, it is

$$
\frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \pm \frac{z}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}
$$

We compare two independent arms with the two-sided Fisher exact test on their $2 \times 2$ table. We compare paired arms with the two-sided sign test on the pairs whose verdicts differ. The p-values are those of the source analyses.

**Setup of the dictionary comparison on GPT-2 small.**

- **Model.** GPT-2 small, with 12 layers (Radford et al., 2019, Table 2). Its released weights have 3,072 neurons in each MLP.
- **Dictionary.** The transcoders of Dunefsky et al. (2024), repackaged as [`jacobdunefsky/gpt2small-transcoders`](https://huggingface.co/jacobdunefsky/gpt2small-transcoders) at revision `8f254a3a`. They have 24,576 latents per layer, which we read from the weights. On the scanned layers, the transcoders explained 70% of the MLP output's variance, with a mean of 54 active latents per token. The model card names no licence and no citation, only the paper.
- **Draws.** Latents were drawn uniformly at random from the `gpt2-small-transcoders` dictionary, seeds 1–61, until 40 fired on the scan. Positive poles were drawn uniformly at random, seeds 1–40. No seed was skipped, and none was audited twice. The draws and verdicts are in [`transcoder-baseline.jsonl`](../../docs/analyses/transcoder-baseline.jsonl). [The baseline write-up](../../docs/analyses/transcoder-baseline.md) gives the setup in full.
- **Positive poles only.** GPT-2's negative poles cannot pass this protocol, because most of them are default-on: they sit above the threshold on most tokens.
- **Scan.** Every scan read the same 200,000-token sample of the corpus, in 128-token windows with a stride of 64, because the transcoders fit no longer context.
- **Review.** Protocol 0.7, the same in both arms. Claude Opus 5.5 wrote the explanations, Claude Sonnet 5.5 the test prompts, and Claude Haiku 5.5 judged. Before each review, we compared the test prompts' labels with the submitted explanation, the threshold and GPT-2's token splits. A label that contradicted the explanation went back to the model that wrote it.
- **Review under a later protocol.** We measured each audit's stored test prompts again under protocol 0.11, with no new test prompts and no agent. Protocol 0.12 came later. It asks for a second, independent set of test prompts before a pass, so it cannot apply to stored test prompts. The Reproduce appendix gives the command.
- **Coverage.** We measured how much of each MLP layer's output the audited units explain, on held-out text that no scan read. Its definition follows below.
- **Effort.** Each record keeps the size of every agent's prompt in its provenance (`costs.llm_calls`). `scripts/native_vs_learned.py` takes the median of each arm.

**Setup of the dictionary comparison on Qwen2.5-0.5B.** [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) has 24 layers of 4,864 gated neurons each. We trained its dictionary, [`sackfield/qwen2.5-0.5b-transcoders`](https://huggingface.co/sackfield/qwen2.5-0.5b-transcoders), with 16,384 latents per layer. They are *skip transcoders* (Paulo et al., 2025): a linear path from input to output runs beside the latents. Units were drawn as on GPT-2 small, until each arm had 40 that fire. The agents were the same, but three things differ. Each explanation first met a trial set of test prompts, and could be revised once if it failed. The review followed protocol 0.12, with an automatic screen of the test prompts' labels. The scans read windows of 1,024 tokens. So we test the two arms against each other within each model. Where we set the two models side by side, it is a description and not a test. The appendix *Setup on Qwen2.5-0.5B* gives the details.

**Scores on new text.** By *new text* we mean text from the scanned documents that the explanation writer did not see. On Qwen2.5-0.5B, we cut the scan's text outside each unit's strongest examples into 4,000 windows of 32 tokens. A judge, Claude Haiku 5.5, read an explanation and up to 50 windows, half of them active. It marked those in which it expected the unit to fire. The *detection* score is the balanced accuracy of those marks. *Fuzzing* is the same test on marked tokens. Chance is 0.50 for both. A unit that fires in none of the 4,000 windows gets no score.

**Setup of the basis tests.**

- **Rotation null.** It is in [`null-calibration.md`](../../docs/analyses/null-calibration.md). 30 units of [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) were drawn at random, from 20 distinct layers. Each was audited twice: as a native positive pole, and as a unit of a random rotation of the same layer. The rotation is a Haar-random orthogonal matrix, seeded per layer. A rotated unit's strength is the positive part of the projection of the MLP's hidden activations onto one rotated direction. The same agents audited both arms, Claude Opus 5.5 proposing and Claude Sonnet 5.5 reviewing with 20 test prompts. The arms were hidden from them. Each scan read 200,000 tokens in 512-token windows.
- **Parameter decomposition.** It is in [the SPD baseline](../../docs/analyses/spd-baseline.md) and [the SPD paper](../spd-input-projections/README.md). SPD gives each subcomponent a causal importance $g \in [0, 1]$ on each token, which says how far the subcomponent can be ablated there. Each site has $C = 3{,}072$ subcomponents, as many as the neurons. Each run trained for 50,000 steps on a Colab A100, with one seed per start.

**Coverage of the MLP output.** Let $y_t$ be a layer's MLP output at token $t$, and $w_t$ the summed write of a set of units. A positive pole $i$ writes $\max(a_{t,i}, 0)\, W_{\mathrm{out}}[i]$, where $a_{t,i}$ is the neuron's activation and $W_{\mathrm{out}}[i]$ its output weights. A latent $j$ writes $f_{t,j}\, W_{\mathrm{dec}}[j]$, where $f_{t,j}$ is its activation and $W_{\mathrm{dec}}[j]$ its decoder row. The target is the model's own MLP output in both arms. With $\tilde{y}_t$ and $\tilde{w}_t$ the vectors centred on their means over the text, the *share* of the output variance that the set explains is

$$
S = \frac{\mathbb{E}_t\left[\langle \tilde{w}_t, \tilde{y}_t \rangle\right]}{\mathbb{E}_t\left[\lVert \tilde{y}_t \rVert^2\right]}
$$

The share is linear in the write, so a set's share is the sum of its units' shares, and the shares of all the neurons of a layer, with their whole activations, sum to 1. A model's share is the mean of its layers' shares, 12 for GPT-2 small and 24 for Qwen2.5-0.5B. A layer in which an arm has no passing unit adds zero. To expose interference between units, we also give the fraction of variance that each layer's passing set reconstructs alone. The text is documents 501–1,000 of the corpus, which no scan read, in windows of 128 tokens with the first token of each left out. That gives 1,604 windows on GPT-2 small and 1,441 on Qwen2.5-0.5B. The Qwen2.5-0.5B transcoders were trained on those documents, which favours the latents. We therefore repeat the measure on the 100 documents that their training left out (290 windows). For a skip transcoder, only the latents' writes count, and not the linear path, which belongs to no unit. The ratio of the two arms' shares gets a 95% bootstrap interval from 20,000 resamples of each arm's 40 units.

**Figures.** Figure 1 moves. It reveals the arms one at a time, so that a reader meets each share before the next.

## Per unit, how often does each basis verify?

The first question is how often one audit of a random unit ends with a pass, in each basis. If neurons were as easy to explain as transcoder latents, the two shares would be close. They are not. Among the latents that fire, 37 of 40 pass the review, a share of 0.93 (95% CI 0.80–0.97). Among the positive poles, 20 of 40 do, a share of 0.50 (0.35–0.65). The difference is significant (Fisher $p = 4.3 \times 10^{-5}$). Table 1 gives every arm, and Figure 1 shows the same shares with their intervals.

![Per unit audited, learned latents verify most often, and the native basis beats a random rotation of it](media/shares.svg)

**Figure 1.** Per unit audited, learned latents verify most often, and the native basis beats a random rotation of it. The share of units that pass the review in each arm, with its 95% Wilson interval. The upper three rows are GPT-2 small: transcoder latents that fire, the same latents with dead draws counted as failures, and positive neuron poles. The middle three rows are the same arms on Qwen2.5-0.5B. The lower two rows are the rotation test on Qwen2.5-0.5B: native positive poles, and units of a random rotation of the same layers. Each unit had one audit, and the arms of one group had the same agents and protocol. The arms appear one at a time.

| Arm | Model | Passed | Share (95% CI) |
| --- | --- | --- | --- |
| Transcoder latents that fire | GPT-2 small | 37 of 40 | 0.93 (0.80–0.97) |
| Transcoder latents, dead draws counted | GPT-2 small | 37 of 61 | 0.61 (0.48–0.72) |
| Positive neuron poles | GPT-2 small | 20 of 40 | 0.50 (0.35–0.65) |
| Transcoder latents that fire | Qwen2.5-0.5B | 37 of 40 | 0.93 (0.80–0.97) |
| Transcoder latents, dead draws counted | Qwen2.5-0.5B | 37 of 42 | 0.88 (0.75–0.95) |
| Positive neuron poles | Qwen2.5-0.5B | 30 of 40 | 0.75 (0.60–0.86) |
| Native positive poles, rotation test | Qwen2.5-0.5B | 18 of 30 | 0.60 (0.42–0.75) |
| The same layers, rotated at random | Qwen2.5-0.5B | 1 of 30 | 0.03 (0.01–0.17) |

**Table 1.** The share of units that pass the review, by arm. A dead draw is a latent that never fires on the scan, and the rows with dead draws count each one as a failure. The last two rows are the rotation null of the last experiment, which had its own agents' settings and draws.

The comparison above is among units that fire. 21 of the 61 latent draws never fired on the scan, and no neuron draw was dead. Over the scanned layers, the drawn latents' scans put the dictionary's dead share at 29% on average. When each dead draw counts as a failure, the latents pass the review 37 of 61 times, a share of 0.61 (0.48–0.72). That is still above the poles' 0.50, but the gap is no longer significant ($p = 0.31$). So the advantage per unit belongs to the latents that fire, and about a third of the drawn latents do not fire on 200,000 tokens.

The verdicts hold when the stored test prompts are measured again under protocol 0.11, which adds a stricter baseline. Live latents then pass 36 of 40 times and positive poles 21 of 40 times (Fisher $p = 3.9 \times 10^{-4}$). The appendix *The GPT-2 arms under protocol 0.11* gives the shares and the two verdicts that changed.

A passing pole is about as sharp as a passing latent. The mean balanced accuracy is 0.90 for the poles and 0.95 for the latents. Most poles that failed still scored between 0.75 and 0.86. The two arms differ in how they fail. Most latents got narrow lexical or syntactic explanations, such as a detector of one token, and none failed on specificity. Of the 20 poles that failed, 13 failed on specificity. Their explanations described a family, and the second model found members of the family outside it. Six more failed because the explanation stated a floor that every prompt clears, so the second model could write no hard negative. The appendix *How each arm failed* gives each failure. The gap is thus in how often a neuron has one narrow meaning, not in how well a good explanation fits.

## Was the effort per audit equal?

A higher share per unit means little if one arm received more effort. The second question is whether the agents had the same input in both arms. Their token counts were not recorded, but each record keeps the size of every prompt. We use the median prompt size per arm as the measure of effort (Table 2).

| Arm | Explanation writer's prompt (median characters) | Test writer's prompt | Audits |
| --- | --- | --- | --- |
| Transcoder latents | 17,417 | 8,239 | 40 |
| Positive neuron poles | 17,877 | 9,392 | 40 |

**Table 2.** The median size of each agent's prompt, in characters, by arm. Each unit had exactly one audit, by the same two models.

The explanation writer's prompts differ by about 3% between the arms, and the test writer's by 14%. In both cases the poles' prompts are the larger, and no unit had a follow-up audit. The higher share of the latents does not come from more effort per audit.

## What would a whole layer cost and give?

A share per unit does not settle the choice of basis, because the two bases have different numbers of units. A GPT-2 layer has 24,576 latents and 3,072 positive poles, eight latents for each neuron. The third question is what an audit of every live unit in one layer would cost, and how many passing units it would give. Let $N$ be the units per layer, $f$ the share of units that fire on the scan, and $s$ the share of live units that pass the review. Then the audits and the expected passing units are

$$
A = N f, \qquad V = A s
$$

For the latents, $f = 0.66$ and $s = 0.93$. For the poles, $f = 1.00$ and $s = 0.50$. Table 3 gives the result, and Figure 2 draws it.

![To audit a whole GPT-2 layer, latents need five times the audits and give ten times the passing units](media/layer.svg)

**Figure 2.** To audit a whole GPT-2 layer, latents need five times the audits and give ten times the passing units. The audits needed to cover every live unit of one GPT-2 small layer once, and the passing units to expect, for transcoder latents and for positive neuron poles. The values are an extrapolation of the measured shares, not a run.

| | Transcoder latents | Positive neuron poles |
| --- | --- | --- |
| Units per layer | 24,576 | 3,072 |
| Share that fire on the scan | 0.66 | 1.00 |
| Audits to cover every live unit once | 16,115 | 3,072 |
| passing units to expect | 14,907 | 1,536 |

**Table 3.** The cost and the yield of one GPT-2 small layer in each basis. The shares that fire and that pass the review come from the draws of Table 1. A dead draw is assumed to cost only a scan.

At the measured rates, the latents of one layer need 16,115 audits, against 3,072 for its positive poles. They would give about 14,907 passing latents, against 1,536 passing poles. A dictionary thus costs about five times the audits, and gives about ten times the passing units. This is our extrapolation, not a measurement, and it assumes that the shares hold in every layer.

The two bases give different things for that cost. A dictionary splits a layer into many more units, and more of those units are narrow, so it gives many more passing explanations. Those explanations describe the dictionary's own reconstruction of the MLP, though. On the scanned layers, that reconstruction held 70% of the MLP output's variance. A neuron, by contrast, is part of the model itself. One passing pole covers less of its layer's work than its latent counterparts together, but it covers that work exactly.

## How much of the MLP output do the passing units explain?

A passing unit has one accurate explanation, but that does not say how much of its layer's computation the unit carries. The fourth question asks what share of GPT-2's MLP output variance the passing units of each arm explain, at the same 40 audits per arm. The verdicts are those under protocol 0.11, which gave 36 passing latents and 21 passing poles. If one latent carried as much of the output as one pole, the latents would explain more, because more of them pass.

They explain much less (Figure 3, Table 4). The 21 passing poles explain 0.055% of the model's MLP output variance, and the 36 passing latents explain 0.0052%, about a tenth as much. The reconstructions of each layer's passing set give the same order, 0.064% for the poles against 0.0078% for the latents, so the additive share does not hide interference between units.

![At equal audits, fewer poles pass the review, but they explain ten times as much of the MLP output](media/coverage.svg)

**Figure 3.** At equal audits, fewer poles pass the review, but they explain ten times as much of the MLP output. Left, the number of units that passed the review out of 40 audits per arm on GPT-2 small, under protocol 0.11. Right, the share of the MLP output variance on held-out text that the passing units' writes explain, in percent of all 12 layers.

| | Transcoder latents | Positive neuron poles |
| --- | --- | --- |
| Units that passed, of 40 audited | 36 | 21 |
| Share of MLP output variance, passing units | 0.0052% | 0.055% |
| Reconstruction by each layer's passing units alone | 0.0078% | 0.064% |
| Share of MLP output variance, all 40 audited units | 0.0059% | 0.097% |
| Median share of one passing unit, in its layer | 0.0011% | 0.017% |
| Mean share of a random unit of the basis, in its layer | 0.0024% | 0.026% |

**Table 4.** How much of GPT-2 small's MLP output the audited units explain, on held-out text. The first four rows are shares of all 12 layers' output variance. The last two rows are shares of one layer's output variance.

The gap comes from the size of each unit's write, not from which units pass. A random latent explains about a tenth as much of its layer as a random pole, because a layer has eight times as many latents and they reconstruct only part of the output. A passing unit is a typical unit of its basis: the median passing latent explains about half of the mean latent, and the median passing pole about two-thirds of the mean pole. The latents' higher share of passes, 90% against 53%, does not make up for their smaller writes. So at equal effort, the native basis gives fewer explanations, but each one accounts for more of the model.

## Does the comparison hold on a second model?

The results so far come from one dictionary on one model. The fifth question is whether they hold on Qwen2.5-0.5B, whose neurons are gated and whose transcoders have a linear path beside their latents. The audits, the effort and the coverage are measured as above. Each explanation is also scored on new text.

**Per unit, the order is the same, but the gap is not significant.** 37 of the 40 latents that fire pass the review, a share of 0.93 (0.80–0.97), and 30 of the 40 poles do, a share of 0.75 (0.60–0.86). The difference is not significant (Fisher $p = 0.066$). Only 2 of the 42 latent draws were dead, against 21 of 61 on GPT-2 small. Counting them gives 37 of 42 against 30 of 40 ($p = 0.16$). The passing explanations are about equally sharp, with a mean balanced accuracy of 0.92 for the latents and 0.88 for the poles. Of the ten poles that failed, five failed on specificity, which one of the three failed latents did.

**The effort was not equal here.** The poles again had the larger prompts, by 21% for the explanation writer and 17% for the test writer. These records also keep the tokens that each agent read over its whole session, which counts its own experiments on the unit. By that measure, the latents got more from the explanation writer: a median of 992 thousand tokens against 819 thousand, at \$1.50 against \$1.11. The test writer read more for the poles, 143 thousand against 116 thousand. So part of the latents' lead on this model may come from effort.

**The passing poles again explain more.** Table 5 gives the coverage. The 30 passing poles explain 0.0100% of the model's MLP output variance and the 37 passing latents 0.0046%, 2.2 times as much (95% CI 1.1–5.4). On GPT-2 small, the same ratio is 10.5 (4.2–23.3). The intervals overlap, and the audits differ, so we do not read the smaller ratio as a property of the model. Few latents carry the latents' share. 26 of the 40 explain less than 0.0001% of their layer each, against one of the 40 poles.

| | Transcoder latents | Positive neuron poles |
| --- | --- | --- |
| Units that passed, of 40 audited | 37 | 30 |
| Share of MLP output variance, passing units | 0.0046% | 0.0100% |
| The same, on text the transcoders never saw | 0.0036% | 0.0096% |
| Reconstruction by each layer's passing units alone | 0.0047% | 0.0120% |
| Share of MLP output variance, all 40 audited units | 0.0046% | 0.0126% |
| Median share of one passing unit, in its layer | 0.000006% | 0.0071% |
| Mean share of a random unit of the basis, in its layer | 0.0023% | 0.0094% |

**Table 5.** How much of Qwen2.5-0.5B's MLP output the audited units explain. The rows are those of Table 4, with one more for the 100 documents that the transcoders' training left out. The other rows use documents 501–1,000 of the corpus, which are among the transcoders' training text.

The advantage of the poles does not depend on the transcoders' training text. The transcoders were trained on the coverage text, which should help the latents. On the 100 documents that their training left out, the passing poles explain 2.7 times as much (1.3–9.9). That text is short, with 290 windows, so its interval is wide.

**A pass does not mean that the explanation predicts the unit on new text.** Figure 4 plots each unit's detection score against the number of new windows in which it fires. Detection has a median of 0.52 for the latents and 0.54 for the poles, where 0.50 is chance. Fuzzing has medians of 0.50 and 0.55, over the 22 latents and 33 poles with enough active windows. The passing units do little better, with detection medians of 0.54 and 0.56. Of those that fire on the new text, 20 of 29 latents and 22 of 29 poles score 0.60 or less. The low scores come from missed activity, not from false alarms. The judge found a mean of 24% of the active windows for the latents and 20% for the poles.

![In both bases, most explanations that pass the review barely find the unit's active text in new text](media/prediction.svg)

**Figure 4.** In both bases, most explanations that pass the review barely find the unit's active text in new text. Each point is one audited unit of Qwen2.5-0.5B that fires in at least one of 4,000 new windows. Its height is the detection score, where 0.50 is chance, and its place across is the number of windows in which it fires. A filled point passed the review, and an open point failed it.

The two tests ask different things. The review asks whether the unit behaves as the explanation says on prompts written about the explanation. Detection asks whether the explanation covers the text on which the unit fires. An explanation can hold for one narrow case and miss the rest of the unit's activity, and most of these do. The latents are also much rarer. Their median is 6.5 active windows of 4,000, against 94.5 for the poles, and 8 of the 40 latents fire in none, against 1 pole. So a latent's score rests on little text, and the two medians should not be ranked.

**Over a whole layer, latents again cost more and give more.** At the measured rates, a Qwen2.5-0.5B layer needs 15,604 audits for its live latents and 4,864 for its positive poles. They would give about 14,434 passing latents and 3,648 passing poles. That is 3.2 times the audits for 4.0 times the passing units.

## Is the native basis privileged?

The first five experiments ask which basis is easier to explain, not whether the neurons are a special basis at all. If they were not, a random rotation of a layer would explain as well as its neurons. The sixth question tests this in two ways: with a random rotation of the neurons, and with a decomposition of the weights that may find any basis.

**The rotation null.** On Qwen2.5-0.5B, 18 of 30 native positive poles pass the review, a share of 0.60 (0.42–0.75). In a random rotation of the same layers, 1 of 30 units does (Table 1, Figure 1). Table 6 pairs each native unit with its rotated counterpart. In 17 pairs only the native unit passed the review, and in no pair did only the rotated unit. The sign test on those 17 discordant pairs gives $p = 1.5 \times 10^{-5}$.

| Native unit | Rotated unit | Pairs |
| --- | --- | --- |
| passed | passed | 1 |
| passed | failed | 17 |
| failed | passed | 0 |
| failed | failed | 12 |

**Table 6.** The 30 pairs of the rotation null on Qwen2.5-0.5B, by the verdicts of the native positive pole and of the unit at the same index in a random rotation of its layer. The same agents audited both units, without knowing which arm each was in.

Density does not explain the gap. In both arms, about half of all tokens have a positive value, and no unit in either arm was dead or default-on. The rotated units fail on specificity instead: 29 of 30 fail that gate, with a median specificity of 0.50. Their explanations cover the strongest examples, and the positive test prompts fire, with a median sensitivity of 1.00. The hard negatives fire as well. A rotated unit mixes thousands of native neurons, so its strongest examples have no common theme. Any account of them is either too broad or too narrow. The one rotated unit that passed the review has a broad explanation, of the kind that a mixture can satisfy.

**The parameter decomposition.** SPD was free to choose any basis for GPT-2 small's MLP weights. On the down projections, it keeps whichever basis it starts in. A run from random directions converged, but its subcomponents stayed close to their start, at a median cosine of 0.53–0.64, and none lines up with a neuron. A run from the neurons kept them, at a median cosine of 0.91–0.996 with the closest neuron. Both runs need about 2–3 times fewer active units than the neurons at the same fit. The run from the neurons has the same lead, so the lead comes from SPD's gate and not from its directions.

The input projections give a sharper test, because GELU acts on each neuron apart. There, at about the same total of active subcomponents, 5,186 against 5,152, the start from the neurons fits better. Its KL from the model is 0.093, against 0.158 from a random start. The random start does not turn towards the neurons, though. Its closest-neuron cosine stays at 0.07–0.10, near the 0.07 of a random direction. The objective also favours the neurons with the down projections alone, by less: it is 27% lower from the neurons with both projections, and 13% lower without the input projections. So SPD's losses favour the neurons, but its training does not find them. The decomposition finds no basis better than the neurons.

Taken together, the two tests suggest that the neuron basis is privileged.

## Discussion

The results fit one picture. The neurons are a privileged basis: they are far easier to explain than a random rotation, and a decomposition of the weights prefers them. A learned dictionary is easier still per unit on GPT-2 small, because it splits the neurons into narrower units. On Qwen2.5-0.5B the order is the same, but our sample cannot separate the two arms. Many of the poles that failed had an explanation that was true but too broad. The second model found members of the described family that the explanation did not separate. Such a pole may hold several narrow features, which a dictionary can give units of their own.

This reading agrees with the modes of Tigges et al. (2026). They find one dominant mode in most poles of their model, but not in all of them. A pole with two modes would get an explanation that covers both, and that explanation would fail specificity on test prompts of one mode. It also agrees with Elhage et al. (2022), who note that a privileged basis does not guarantee that features align with it. The native basis beats a random rotation by a wide margin, yet half of the random positive poles in GPT-2 still fail one audit.

Three other explanations need to be ruled out. First, the comparison could be one of neurons against neurons. Shabalin and Piotrowski (2026) find that many transcoder features on gated models are neuron features. On these GPT-2 transcoders, which have no gate, one of the 40 audited latents is a neuron feature at their threshold of 0.7, and 37 of the other 39 passed the review ([neuron features](../../docs/analyses/neuron-features.md)). So the comparison is not neurons against neurons. On Qwen2.5-0.5B, which is gated, 1.95% of the whole dictionary are neuron features at that threshold ([neuron features on Qwen](../../docs/analyses/neuron-features-qwen.md)). Second, the agents may write better explanations for sparse units. That bias is part of what we measure, because an interpretable unit is one with a short and testable description. Third, six poles in layers 1 and 2 failed because their explanations stated a floor that every prompt clears. Without those six, the poles pass the review 20 of 34 times, or 59%, which narrows the gap but does not close it.

The balanced accuracies support the verdicts, but we give them less weight. Oikarinen et al. (2025) show that balanced accuracy barely falls when random positive labels are added to a rare concept. A set of test prompts holds both positive and negative ones by design, so its concept is not rare in that sense. We still rest the comparison on the verdicts, which require every test.

The results do not conflict with those of Arora et al. (2026). They measure how many units a task's circuit needs, and they find neurons as sparse as dictionary features. We measure how often one unit gets an explanation that survives review. A basis can do well on one measure and poorly on the other. Arora et al. state that "the amount of uplift from SAEs is unknown". On our measure, the uplift per unit from a transcoder on GPT-2 small is large among the latents that fire, and small when the dead draws count. On Qwen2.5-0.5B it is 18 points, or 13 with the dead draws, and neither is significant. Per layer, it depends on whether a reader wants many explanations of a reconstruction or fewer explanations of the model itself.

The coverage measure qualifies the per-unit result. Per audit, the latents give more passing explanations, but the passing poles explain more of the MLP output, about ten times as much on GPT-2 small and about twice as much on Qwen2.5-0.5B. A reader who counts explanations would choose the dictionary, and a reader who counts how much of the model is explained would choose the neurons. Both readings rest on the same audits, 80 per model. Neither reader should take a pass as a full account of a unit. On new text, most of the explanations that passed on Qwen2.5-0.5B barely find their unit's activity, in either basis. The paper does not show anything about sparse autoencoders, other dictionaries or other models.

## Limitations

- **One dictionary per model.** Each model has one set of transcoders, and we trained those of Qwen2.5-0.5B ourselves, on 13.5 million tokens. A larger dictionary, or one trained for longer, could give other latents.
- **No test between the two models.** Their audits differ in the protocol, the context length, the trial round and the dictionary's design. So the smaller gap on Qwen2.5-0.5B may come from any of these, and not only from the model.
- **Unusual layers.** On layers 2, 3 and 21 of Qwen2.5-0.5B, all the positive poles together explain only 12–27% of the output variance, against 46–53% on every other measured layer. A few tokens with very large outputs would give this pattern. Without those three layers, the passing poles explain 2.1 times as much as the passing latents, against 2.2 times with them.
- **The linear path is left out.** The Qwen2.5-0.5B transcoders give much of the MLP's work to a linear path that has no units. In our coverage text, the latents alone reconstruct between 9% and 79% of a layer's output variance, with a median of 37%. On the documents that their training left out, the median is 25%, and on layer 23 they add error, at −64%. A pole's write includes the linear part of its neuron's work, and a latent's does not. That favours the poles in the coverage of this model.
- **Short windows for the scores on new text.** Those windows have 32 tokens. An explanation that needs more context than that cannot show its worth there. The first token of a window counts for a pole and not for a latent, as in the review. It decides the label of 23 windows, all from three poles.
- **One set of test prompts.** The GPT-2 audits were judged under protocol 0.7. Under 0.11, their stored test prompts give the same comparison (Table 7). New test prompts, written by a reviewer with today's prompt, could still move both arms. Each pass also rests on one set of test prompts, whereas protocol 0.12 asks for a second set that also passes. In a sample of 40 passes across four models, a second set from the same reviewer kept 21 ([new test prompts](../../docs/analyses/reprobe-verdicts.md)). The shares of both arms would likely fall under that rule. The verdicts on Qwen2.5-0.5B are from protocol 0.12, but they too count the first set only. The rotation null's test prompts were not kept, so it was not measured again.
- **Negative poles left out.** GPT-2's negative poles cannot pass this protocol, because most of them are default-on. Counting them would lower the native share.
- **One agent pair.** Verdict rates move with the agents. Both arms had the same pair, so the comparison holds within that pair. The rotation null's native share of 60% is also well above our 31% for random Qwen draws, which suggests an effect of the agents.
- **An automatic screen of the test prompts.** On Qwen2.5-0.5B, the screen changed some test prompts in both arms. Pole L14/N4747+ passed specificity exactly at the limit, 16 of 20, after the screen had replaced six of its hard negatives. Without that pass, the poles' share would be 29 of 40.
- **Effort by prompt size only on GPT-2 small.** Those agents' token counts and costs were not recorded, only the size of each prompt. On Qwen2.5-0.5B, where both are known, the two measures disagree. So equal prompts on GPT-2 small do not show that the agents did equal work.
- **Coverage reads the output variance only.** The share counts each unit's whole activation, not only the activations that its explanation predicts. It does not measure the effect on the next token, so a latent with a small write can still matter to the loss. A few units carry most of each arm's share, so the ratios between the arms are rough, as their intervals show.
- **The layer figures are an extrapolation.** They apply two measured shares to a whole layer. The transcoder also explains only part of the MLP: 70% of its output's variance on the scanned layers.
- **Small samples.** Each arm of the two dictionary comparisons has 40 units, and the rotation null has 30 pairs with one rotation seed. The native shares have wide intervals.
- **The SPD result is from our own runs.** It used one seed per start, and a decomposition with as many subcomponents as neurons. [The SPD baseline](../../docs/analyses/spd-baseline.md) and [the SPD paper](../spd-input-projections/README.md) give its other limits.

## Conclusion

Per unit, a model's own neurons do not explain it as well as a learned dictionary does on GPT-2 small. There, 37 of 40 live transcoder latents pass the review, against 20 of 40 positive neuron poles, with prompts of about the same size. On Qwen2.5-0.5B the order is the same, 37 of 40 against 30 of 40, but the gap is not significant, and the latents' explanation writer used more tokens. In both models, the passing poles explain more of the MLP output at the same 40 audits, about ten times as much on GPT-2 small and about twice as much on Qwen2.5-0.5B. So the answer depends on whether one counts explanations or the share of the model explained.

The neurons are nonetheless a privileged basis. On Qwen2.5-0.5B, the same model as the second comparison, a random rotation of the neurons passes the review once in 30. A decomposition of GPT-2's weights finds no better basis. A dictionary splits the neurons into narrower units, but those units explain a reconstruction. In both bases, most explanations that pass still miss most of the new text on which their unit fires. Explanations that cover a unit's activity, and not only survive a review, are the next thing that either basis needs.

## References

- Arora, A., Wu, Z., Steinhardt, J., & Schwettmann, S. (2026). *Language model circuits are sparse in the neuron basis*. ICML 2026. [arXiv:2601.22594](https://arxiv.org/abs/2601.22594).
- Bushnaq, L., Braun, D., & Sharkey, L. (2025). *Stochastic parameter decomposition*. [arXiv:2506.20790](https://arxiv.org/abs/2506.20790).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dunefsky, J., Chlenski, P., & Nanda, N. (2024). *Transcoders find interpretable LLM feature circuits*. NeurIPS 2024. [arXiv:2406.11944](https://arxiv.org/abs/2406.11944).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2025). *Sparse feature circuits: Discovering and editing interpretable causal graphs in language models*. ICLR 2025. [arXiv:2403.19647](https://arxiv.org/abs/2403.19647).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. ICML 2025. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Paulo, G., Shabalin, S., & Belrose, N. (2025). *Transcoders beat sparse autoencoders for interpretability*. [arXiv:2501.18823](https://arxiv.org/abs/2501.18823).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. [OpenAI](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Shabalin, S., & Piotrowski, M. (2026). *Comparing sparsified MLPs and transcoders: Many transcoder features are neurons in disguise*. NeurIPS 2026 workshop on interpretability as a science. [arXiv:2610.24521](https://arxiv.org/abs/2610.24521).
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an interpretable basis*. Goodfire Research. [goodfire.com](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).

## Appendices

### Reproduce

The audits are records under `wiki/experiments/`. The draws, with their seeds, are listed in `docs/analyses/transcoder-baseline.jsonl`, `docs/analyses/transcoder-baseline-qwen.jsonl` and `docs/analyses/null-calibration-basis.jsonl`. Then:

    uv run python scripts/native_vs_learned_reevaluate.py --out docs/analyses/transcoder-baseline-reevaluated.jsonl
    uv run open-interpretability corpus --dataset pile-10k --first --ascii --docs 1000 --out pile1000.jsonl
    uv run python scripts/native_vs_learned_coverage.py --corpus pile1000.jsonl --out docs/analyses/transcoder-baseline-coverage.jsonl
    uv run python scripts/native_vs_learned_coverage.py --corpus pile1000.jsonl --rows docs/analyses/transcoder-baseline-qwen.jsonl --dictionary qwen2.5-0.5b-transcoders --out docs/analyses/transcoder-baseline-qwen-coverage.jsonl
    uv run python scripts/native_vs_learned_unseen_text.py --corpus pile1000.jsonl --out unseen.jsonl
    uv run python scripts/native_vs_learned_coverage.py --corpus unseen.jsonl --rows docs/analyses/transcoder-baseline-qwen.jsonl --dictionary qwen2.5-0.5b-transcoders --out docs/analyses/transcoder-baseline-qwen-coverage-unseen.jsonl
    uv run python scripts/native_vs_learned.py --out papers/native-vs-learned/results.jsonl
    uv run python scripts/paper_figures.py

The `native_vs_learned.py` command downloads GPT-2's layer-0 transcoder to read its width. The first coverage command reads GPT-2 small and its transcoders on documents 501–1,000 of pile-10k, and no scan read those documents. The second does the same for Qwen2.5-0.5B, and the third uses the 100 documents that the Qwen2.5-0.5B transcoders were not trained on. The commands of the rotation null are in [`null-calibration.md`](../../docs/analyses/null-calibration.md), and those of the decomposition are in [the SPD baseline](../../docs/analyses/spd-baseline.md).

### The GPT-2 arms under protocol 0.11

The verdicts hold under protocol 0.11 (Table 7). Its stricter confound baseline adds test-prompt length: "active if the test prompt has at least $n$ tokens", with the best $n$. Under it, live latents pass 36 of 40 times and positive poles 21 of 40 times, a gap that stays significant (Fisher $p = 3.9 \times 10^{-4}$). With the dead draws counted, it is 36 of 61 against 21 of 40 ($p = 0.54$). Two verdicts changed, one in each direction. Test-prompt length explains the test prompts of latent L6/F502 as well as its explanation does, at a balanced accuracy of 0.90, so the latent now fails. Pole L3/N47+ ties the baseline of token identity, at 0.91, and a tie has passed since protocol 0.8.

| Arm | Model | Passed under 0.7 | Passed under 0.11 | Share under 0.11 (95% CI) |
| --- | --- | --- | --- | --- |
| Transcoder latents that fire | GPT-2 small | 37 of 40 | 36 of 40 | 0.90 (0.77–0.96) |
| Transcoder latents, dead draws counted | GPT-2 small | 37 of 61 | 36 of 61 | 0.59 (0.47–0.70) |
| Positive neuron poles | GPT-2 small | 20 of 40 | 21 of 40 | 0.53 (0.38–0.67) |

**Table 7.** The GPT-2 arms of Table 1, with their stored test prompts measured again under protocol 0.11.

### Setup on Qwen2.5-0.5B

- **Dictionary.** Revision `d10da828`, with about 32 latents active per token, trained on 13.5 million tokens. With the linear path, the transcoders explain 59–93% of the MLP output's variance on the scan text.
- **Draws.** Latents were drawn uniformly at random, seeds 1–42, until 40 fired on the scan. Positive poles were drawn uniformly at random, seeds 1–40. No seed was skipped, and no unit was drawn twice. The draws and verdicts are in [`transcoder-baseline-qwen.jsonl`](../../docs/analyses/transcoder-baseline-qwen.jsonl).
- **Scan.** Every scan read the same 199,896 tokens of the corpus, in 1,024-token windows with a stride of 512.
- **Trial round.** Claude Haiku 5.5 wrote the trial test prompts. If an explanation failed, the first agent could revise it once, and a second trial followed. An explanation that failed twice still went to the review.
- **Review.** Claude Opus 5.5 wrote the explanations and Claude Sonnet 5.5 the test prompts. An automatic screen flagged test prompts whose label might contradict the explanation. The model that wrote them could then rewrite them, before any was measured. We count the verdict of the first set of test prompts, and not the second set that protocol 0.12 asks for.

### How each arm failed

The details of the GPT-2 arms come from [the baseline write-up](../../docs/analyses/transcoder-baseline.md).

**Latents.** 37 of the 40 latents got narrow lexical or syntactic explanations that passed every gate. Many are detectors of a single token, and others are one word in one sense or one syntactic slot. Three latents failed, and none of them on specificity. L0/F3001 failed sensitivity, because it fires on 2 of 200,000 tokens. L0/F15387, a detector of GPU, failed counterfactual reproduction, because 3 of its 8 pairs missed their expected change. L9/F6460 failed the gate for a claim that the unit anticipates the next token, since its explanation said that it fires on the token before a likely money noun.

**Positive poles.** 20 of the 40 poles failed, in three ways. 13 failed specificity: 3 to 6 of the 10–11 hard negatives of each fired. These are broad or polysemantic poles, such as poles for words of orientation, runs of capital letters, negators or text in Germanic languages. Six failed because the explanation stated a floor that every prompt clears, so every probe was predicted to fire and the review had no hard negatives. All six are in layers 1–2: L1/N2522+, L1/N3040+, L1/N874+, L2/N1712+, L2/N993+ and L2/N2331+. These early-layer poles sit above the activation line at the first token of any text. One pole, L3/N47+, detects keywords that declare code, and it did not beat the baseline of token identity. It tied that baseline, and passes under protocol 0.11. Every pole that failed in the full run passed all of its counterfactuals, and all but three passed every holdout. So each explanation described something real about its pole. The explanations failed because they were too broad, not because they were wrong.

**Latents of Qwen2.5-0.5B.** Three of the 40 failed. L17/F2494 and L12/F10886 failed on sensitivity, with 0.25 and 0.20 of their positive test prompts firing. L23/F4954 failed on both sensitivity (0.50) and specificity (0.79). None of the three beat the baseline of token identity and length.

**Positive poles of Qwen2.5-0.5B.** Ten of the 40 failed. L0/N3846+, L6/N95+, L17/N623+, L20/N3449+ and L22/N3136+ failed on specificity, between 0.70 and 0.75. L20/N3449+ also failed the test of its claim about the next token. L9/N684+, L12/N125+, L17/N2747+ and L23/N1660+ failed on sensitivity, between 0.20 and 0.40, and did not beat the baseline. L23/N1238+ passed both, but did not beat the baseline.

## Addenda

### 2026-12-25: inference-time sparse codes on the frozen decoders (#15542)

The main paper reads each transcoder latent through its one-step encoder (`Dictionary.feature`). Issue #15542 asked whether the latents' lead over neuron poles comes from the one-step encoder rather than the dictionary, following the amortisation-gap literature ([`sae-amortisation-gap.md`](../../docs/literature/sae-amortisation-gap.md), [`compositional-generalisation-sae.md`](../../docs/literature/compositional-generalisation-sae.md)). We replaced each transcoder's one-step encoder with cold-start non-negative LASSO sparse coding (FISTA) on its frozen decoder (`scripts/native_vs_learned_sparse_codes.py`, `scripts/sparse_coding.py`, results in `addendum-sparse-codes.jsonl`). For GPT-2 small's standard transcoders, FISTA fits $y - b_{\mathrm{dec}}$ with 80 backtracking steps. For Qwen2.5-0.5B's skip transcoders, we chose to fit the MLP output less the frozen linear skip path, $y - x W_{\mathrm{skip}} - b_{\mathrm{dec}}$, with 50 fixed-step iterations. On each audited layer (11 on GPT-2 small, 23 on Qwen2.5-0.5B), binary search calibrated the $\ell_1$ penalty on 2,048 non-first scan tokens to match the one-step encoder's mean $L_0$.

At matched $L_0$, FISTA matches or slightly improves reconstruction on both models. On GPT-2 small, median $L_0$ is 60.12 against 60.33 for the encoder, and median explained variance is 0.656 against 0.656. On Qwen2.5-0.5B, median $L_0$ is 31.61 against 31.73, and median explained variance is 0.664 against 0.661. We re-scanned each model's 200,000-token corpus under the calibrated sparse codes to get each audited latent's new maximum activation. Every audited latent remained active on the scan (median density 0.0017 on GPT-2 small and 0.0012 on Qwen2.5-0.5B, median maximum ratio 1.02 and 1.05). We then measured each record's stored test prompts and counterfactuals again under protocol 0.13, with no model calls, no new test prompts, and the same 0.25 of maximum threshold. To separate encoder changes from protocol changes since protocols 0.7 and 0.12, we also measured the one-step encoder and the positive poles under protocol 0.13.

**Table A1.** Passing units out of 40 live draws under protocol 0.13, comparing the one-step encoder with frozen-decoder FISTA sparse codes. Stored counts are from Table 1 (protocol 0.7 on GPT-2 small, protocol 0.12 on Qwen2.5-0.5B). Fisher $p$-values compare sparse-coded latents against positive neuron poles under protocol 0.13 (and in parentheses against stored poles).

| Model | Poles (stored / 0.13) | Latents, encoder (stored / 0.13) | Latents, FISTA (0.13) | Pass flips vs encoder (0.13) | Fisher $p$, live | Fisher $p$, dead counted |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 small | 20 / 19 | 37 / 27 | 19 | 8 (all pass to fail) | 1.00 (1.00) | 0.14 (0.064) |
| Qwen2.5-0.5B | 30 / 25 | 37 / 31 | 3 | 28 (all pass to fail) | $2.9 \times 10^{-7}$ ($5.4 \times 10^{-10}$) | $9.1 \times 10^{-8}$ ($1.5 \times 10^{-10}$) |

**On GPT-2 small, most test-prompt accuracy holds, but eight passes flip.** Protocol 0.13 alone drops 10 of the 37 stored latent passes under the one-step encoder (nine on next-token-claim consistency and one on the confound baseline). Replacing the encoder with FISTA drops eight more, from 27 of 40 to 19 of 40, equal to the positive poles (19 of 40, Fisher $p = 1.00$). With 21 dead draws counted, it is 19 of 61 against 19 of 40 ($p = 0.14$). Median balanced accuracy stays 1.00 under both codes. Five of the eight flips fail only counterfactual reproduction after the maximum shifts, two fail sensitivity and the confound baseline, one fails next-token-claim consistency, and none fail specificity.

**On Qwen2.5-0.5B's skip transcoders, stored explanations break under FISTA.** Protocol 0.13 drops six of the 37 stored latent passes under the one-step encoder (all on next-token-claim consistency). Replacing the encoder with FISTA drops 28 of the remaining 31 passes, leaving 3 of 40 (L0/F15387, L6/F8508, and L12/F502). That sits far below the positive poles (25 of 40 under protocol 0.13, Fisher $p = 2.9 \times 10^{-7}$, and 30 of 40 stored, $p = 5.4 \times 10^{-10}$). Median balanced accuracy falls from 0.90 to 0.50 (chance). Twenty-eight of 40 latents fail sensitivity and counterfactual reproduction, 31 fail the confound baseline, and none fail specificity. Because every latent still fires on the scan corpus and FISTA slightly improves reconstruction at matched $L_0$, the failure shows that FISTA selects a different sparse support on the skip residual than the one-step JumpReLU encoder does.

**Limit of this test.** The explanation writer and test writer saw only the one-step encoder's activations, not FISTA's codes. This addendum therefore shows that the one-step encoder's explanations do not transfer to frozen-decoder sparse codes on Qwen2.5-0.5B's skip transcoders, and lose part of their margin on GPT-2 small. Whether fresh explanations written directly for FISTA's codes would pass at the one-step encoder's rate remains untested.

The addendum's run is `uv run python scripts/native_vs_learned_sparse_codes.py --arm both --corpus corpus.jsonl --out papers/native-vs-learned/addendum-sparse-codes.jsonl --device mps --dtype float32`.
