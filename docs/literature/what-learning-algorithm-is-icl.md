# What Learning Algorithm Is In-Context Learning?

**Citation.** Ekin Akyürek, Dale Schuurmans, Jacob Andreas, Tengyu Ma and Denny Zhou. "What learning algorithm is in-context learning? Investigations with linear models". arXiv 2211.15661 [cs.LG]: v1 28 November 2022, v3 17 May 2023. We read v3. The arXiv comment says "ICLR2023 Camera Ready", and we did not look at the proceedings. [Paper](https://arxiv.org/abs/2211.15661). [Code](https://github.com/ekinakyurek/google-research/blob/master/incontext). The tasks are synthetic, so there is no dataset to link. The footnotes name Google Research, MIT CSAIL and Stanford University. The extracted text does not say which author is at which place. The acknowledgements name an MIT-Amazon ScienceHub fellowship and MIT-IBM Watson AI Lab support. We saw no statement about tools or help from an LLM.

**Status.** Planned. Issue #15643 would run the paper's probing design on a head that the registry already measures. The page also completes the comparison with the companion review of von Oswald et al. It says what a probe can and cannot show about a unit.

**Read.** We read the arXiv abstract page and the arXiv HTML of v3 on 2026-12-25, through a `web-fetch` subagent. We have the source's own text for the abstract, the introduction, §2 to §6, the acknowledgements, the references and the first part of Appendix A. The rest of Appendix A and Appendices B to H came back only as a summary. This page uses nothing from them. We did not see the figures as images, so each figure's result comes from its text and caption. A model (Claude Sonnet 5.5) wrote the page. Another model read the source for it.

## Summary

**Claim.** Trained transformers do in-context linear regression with the behaviour of known learning algorithms. The paper gives three lines of evidence. The first is a construction: a transformer can run one step of gradient descent, or one ridge-regression update, in a forward pass. The second is behaviour: the trained model's predictions follow ordinary least squares (OLS) or ridge regression, depending on depth and noise. The third is a probe: the intermediate quantities of such algorithms can be read from the hidden states. The authors call the third line "preliminary".

**Method.**

- **Model.** A decoder-only transformer with GeLU and LayerNorm, trained from scratch on the in-context regression loss with squared error. The main model has L = 16 layers, hidden size 512 and 4 heads. The sweep covers depth 1 to 16, width 16 to 1024 and 1 to 8 heads. Training ran 500,000 iterations on 40 (x, y) pairs per context, as in Garg et al. (2022).
- **Task.** Linear regression with a weight vector `w ~ N(0, I)` and inputs `x ~ N(0, I)`. The input size d is 8 in the main figures, 16 in one width figure and 4 in the probing figure. The data are synthetic only, with no language and no pretrained model.
- **Theory.** Theorem 1: a transformer can compute one gradient step with a constant number of layers and O(d) hidden size. Theorem 2: it can compute one Sherman–Morrison ridge update with a constant number of layers and O(d²) hidden size. Both build on four one-layer primitives: move, multiply, divide and affine map.
- **Behaviour metrics.** Squared prediction difference (SPD) compares the outputs of the model and of a reference. The implicit linear weight difference (ILWD) compares the weights that a linear fit to the model's outputs would have.
- **Baselines.** k-nearest neighbours, one-pass SGD, one-step batch gradient descent, ridge regression and OLS. The noisy experiment also uses the Bayes-optimal ridge, with λ = σ²/τ².
- **Probe.** A position-attention pooling followed by a linear head or a two-layer MLP. The probe predicts `XᵀY` or the minimum-norm OLS weights `w` from the hidden states after n examples. Squared error trains it, with one probe for each prefix length. The control is a task with the fixed weight `w = 1`.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Noiseless, d = 8, main model (Fig. 1) | For almost any number of examples, the normalised SPD and ILWD between the model and OLS are small, "with squared error less than 0.01". kNN and the other baselines agree less well |
| Fewer examples than dimensions (n < d) | The predictions are "reliably consistent" with the minimum-norm OLS predictor. The text gives no number |
| Noisy data (Fig. 2) | The model "most closely follows" the minimum-Bayes-risk ridge output for all σ²/τ² values. The metric is the mean SPD over the underdetermined region |
| Depth (Fig. 3a, d = 8) | One layer is best approximated by one gradient step, "though not well-approximated in an absolute sense". Two to four layers match ridge best. Eight layers and more match OLS |
| Width (Fig. 3b, d = 16) | Ridge-like behaviour starts at hidden size 16 for 8 dimensions and 32 for 16 dimensions |
| Probing (Fig. 4, d = 4) | `XᵀY` can be decoded from about layer 7 and `w` from about layer 12 of 16. The two-layer MLP probe beats the linear probe for both targets. On the fixed-`w` control task the probes do "significantly worse" at recovering the moment matrix |

## Where the claims go beyond the evidence

- **The title and abstract are wider than the experiments.** All results come from small transformers trained from scratch on noiseless or Gaussian-noise linear regression. The conclusion says that the experiments "focused on the linear case". No test uses a pretrained language model.
- **A good behavioural match is not the same computation.** Section 4.3 itself says that the match is at the "computational level". Two algorithms can give the same predictions with different internals. Only the probe and the construction speak to the internals.
- **The probe shows that a quantity is present, not that the model uses it.** The paper decodes `XᵀY` and `w` from the hidden states. It never changes those values and checks the output. A probe can read out a quantity that the model does not use.
- **The probe's null is thin.** The one control is a task with a fixed `w`. We saw no probe on an untrained model, none on shuffled targets, and no selectivity score of the kind in `docs/literature/control-tasks.md`. The text gives no R², no seeds, no intervals and no test for "significantly worse".
- **The constructions show what a transformer can implement, not what it learns.** The authors write "though not necessarily learn". No experiment compares the trained weights with a construction, which is what the companion review of von Oswald et al. does.
- **"Converging to Bayesian estimators" goes further than Fig. 2.** The Bayes-like match holds for ridge regression with Gaussian noise. The depth sweep matches OLS, not a Bayes estimator.
- **The depth and width claims have one setting each.** The trends come from d = 8 and d = 16, with no seeds or intervals in the text.
- **A reference problem.** Two entries of the reference list name the same Xie et al. arXiv paper. The Zhou et al. (2022) entry is a vision-language prompt-learning paper, which does not fit the in-context learning claim that cites it.

The authors state some limits themselves. They call the probing "preliminary", they restrict the claim to linear regression, and they say that ICL "does not necessarily involve minimum-risk prediction".

## Use in this repo

- **The two reviews give two kinds of evidence for one claim.** Von Oswald et al. read weights: after one scalar adjustment, the products `W_Kᵀ W_Q` and `P W_V` of a trained linear layer show the construction. Akyürek et al. read activations: a probe decodes the algorithm's intermediate values from the residual stream. The weight reading needs linear attention and a known construction. The probe needs only a named quantity and the hidden states, so it applies to the softmax models in the registry. Its cost is that it shows presence and not use.
- **The repo already has the probe's tools, and the random baseline that this paper lacks.** `open-interpretability probe-compare --random-init` runs probes on a random-init copy of the model, and on Qwen2.5-0.5B its floor is near chance (`docs/analyses/probe-comparison.md`). The review of Kutluozen et al. (`linear-probe-evidence.md`) and the review of Hewitt and Liang (`control-tasks.md`) give the matching null and selectivity tests. A probe for an algorithm's intermediate value in this repo should carry both. The paper would not pass that bar on its own.
- **A probe for an algorithm's intermediate value could test a unit's explanation, but only as a necessary test.** Suppose an explanation says that a head copies the previous token. A probe on the head's output for the earlier token's identity tests that claim. If the probe fails against the random-init floor, the explanation is wrong. If the probe succeeds, the explanation is not yet right, because the value may be present and unused. The registry's use test is an intervention: patching, ablation and steering (`neuron-steering-tests` skill, `docs/PROTOCOL.md`). So the probe can reject an explanation but cannot prove one.
- **This agrees with the repo's own result on weight-only readings.** `docs/analyses/weight-kurtosis.md` reads a pole from weights alone and gets an AUC for VERIFIED of 0.51 on the output side. The paper adds that a probe also needs a named target, which a unit's explanation rarely gives in closed form.
- **The head types that the registry measures are the paper's primitives.** The paper's "move" primitive is a head that copies a neighbouring token's value. In a causal model that is a previous-token head, which `pattern_scores` in `openinterpretability/harness/heads.py` measures from forward passes on repeated random tokens. `induction-heads-in-context-learning.md` covers the induction score. So the registry could probe the output of one measured head, which is a small version of the paper's Fig. 4.
- **Proposed follow-up (#15643).** In pythia-70m, probe the residual stream after the previous-token and induction heads for the earlier token's identity, with a control task and a random-init floor. Report the probe, the selectivity and the match with the head's measured pattern score. State in the result that a decodable value is not a used value.
- **Question for the maintainer.** Could a failed probe against the random-init floor count against an explanation's verdict, as a new falsification test? That would change the decision rule and need a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). We record it as a question only.
