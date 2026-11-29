# Rigorously Assessing Natural Language Explanations of Neurons

**Citation.** Jing Huang, Atticus Geiger, Karel D'Oosterlinck, Zhengxuan Wu and Christopher Potts. Their affiliations are Stanford University, the Pr(Ai)R Group (as the HTML renders it), Ghent University – imec, and Stanford University. "Rigorously Assessing Natural Language Explanations of Neurons". arXiv 2309.10312v1, 19 September 2023, cs.CL. [Paper](https://arxiv.org/abs/2309.10312). Preprint, no venue given. The paper links no code or data of its own. Its explanations are those that Bills et al. (2023) published. It is supported in part by Open Philanthropy, Meta, Amazon and Stanford HAI. The page lists the affiliations but doesn't map each one to an author.

**Status.** Used. `explanation-simulation-scoring` takes its split of an explanation's test into an observational mode and an interventional mode. `interpretability-illusions-review` cites its precision and recall. The interventional half bears on the planned causal-abstraction check (#3229).

**Read.** The abstract page and the v1 HTML, on 2026-11-29. A model read the text and reported it to us, with short quotes. Every section came back as the paper's own text, from the abstract through Appendix C. We did not see the figures, the plots of Tables 4 and 6, or Table 1's layout, which came back garbled.

## Summary

**Claim.** A natural-language explanation of a neuron is a claim about the neuron's activations and about its causal role. Tested in both ways, GPT-4's explanations of GPT-2 XL's neurons are far from faithful, even for the neurons that GPT-4's own score rates highest.

**Method.**

- **Model and explanations.** GPT-2 XL's MLP neurons, with the GPT-4 explanations of Bills et al. (2023). Their score is the correlation of GPT-4's simulated activations with the real ones on 10 examples: 5 top-activating and 5 random.
- **Sample.** "We randomly sampled 300 (18%) of the 1.7k neurons whose explanations have a score of at least 0.8."
- **Observational mode.** An explanation E claims that the neuron is active on an input exactly when the input is in E's set ⟦E⟧. Precision is the share of strings in ⟦E⟧ on which the neuron is active. Recall is the share of the neuron's active strings that are in ⟦E⟧. A string's activation is its maximum over tokens.
- **Test sets.** For precision, GPT-3.5 lists 20 words or phrases in ⟦E⟧ and puts each one in a sentence. For recall, the authors find text that the neuron is active on in a large corpus, and GPT-3.5 judges whether each piece is in ⟦E⟧. The authors checked the sets by hand, and found "over 95% of the sentences to be valid". Explanations about form are checked with regular expressions.
- **Observational baseline.** "Random pairings of neurons with GPT-4 explanations". A learned linear probe also lets one explanation predict a set of N neurons.
- **Interventional mode.** The claim is causal mediation, tested with interchange interventions. Interchange intervention accuracy (IIA) is the share of (base, source) pairs on which the intervened model gives the expected output. IIA@K intervenes on the top K% of neurons, ranked by the explanation. There are six tasks: numbers, verbs, locations, names of people, time expressions and plural inflection. Each task has at least 30 strings and 256 pairs.
- **Interventional baselines.** K% of neurons at random, which the paper calls "a lower bound on the causal effects", and the top K% by token-activation correlation.

**Findings, as the text reports them.**

| Finding | Setting |
| --- | --- |
| Precision 0.64, recall 0.50 | The 300 sampled explanations, no probe, "even among the top 0.6% of neurons" |
| Correlation of F1 with GPT-4's score: −0.1 | The same 300 |
| "With more neurons, F1 scores increase while the margin over the random baseline decreases" | The linear probe over N neurons |
| Precision 0.78 for explanations about form, 0.62 for the rest | Appendix B |
| At least 6 of 100 recall failures involve antonyms | 100 failures inspected by hand |
| Token-activation correlation ≫ GPT-4 explanation ≈ random | IIA@K on the six tasks. Numbers is the only task where the explanations beat random. |
| "We have not found a task where intervening on a single neuron can change model behavior in a causal manner" | Section 5 |
| More than 30% of explanations contain "related to" | The Bills et al. (2023) set |

A worked example shows why the 10-example score misses false positives. An explanation "year 2000 and 2001" for a neuron that fires only on "2000" has a precision of 0.50. But a "2001" appears among the 5 random examples with a chance of only about 5n%, where n% is the share of such tokens.

## Where the claims go beyond the evidence

**No intervals or seeds.** Every number is a single value. The paper gives no seeds, intervals or tests, so the gap between 0.64 and any other precision has no stated uncertainty.

**One model.** All of it is GPT-2 XL. The authors say so themselves: "Our results should not be construed as extending directly to these architectures."

**The test sets come from another LLM.** GPT-3.5 writes the precision sentences and judges membership for recall. The hand check found over 95% valid, but the paper does not report each set's size, so a set's own noise is unknown.

**"Not the best unit" rests on a negative search.** No single-neuron intervention changed behaviour on the six tasks. That is evidence against single-neuron mediation of these concepts, but the tasks are few, and K% of neurons is not one neuron. The step from there to "individual neurons are not the best unit of analysis" is wider than the experiments.

**The headline figures are not sourced in the text.** The "top 0.6%" matches 1.7k of GPT-2 XL's 307,200 neurons (48 layers × 6,400), but the paper doesn't show the sum. The intervention results are plots, so only their order can be read.

The authors credit the random baselines in both modes, and they name the one-model limit and a dual-use risk.

## Use in this repo

**The verdict rule already tests both of the paper's error types.** `docs/PROTOCOL.md` §4 gates specificity on hard negatives (≥ 0.80) and sensitivity on positive holdouts (≥ 0.60). These are the paper's two directions of error, read on probes that the reviewer writes, not on top examples. A VERIFIED record has passed both. The paper's explanations reach 0.64 and 0.50, on other tests and another model.

**Hard negatives catch the 10-example score's blind spot.** The paper's "year 2000 and 2001" example is a near miss, the kind of probe that the reviewer writes for specificity. The registry's simulation scores on top and random examples (`explanation-simulation-scoring`) are reported, never gated.

**The interventional half is not in the verdict rule.** `counterfactual_reproduction` edits the input and checks the predicted change in activation. That is still observational. The paper's test intervenes on the neuron and reads the model's output. The registry measures that kind of effect in steering, patching and answer experiments, which are reported or have their own rule. The planned causal-abstraction check (#3229) is where an IIA test of a VERIFIED pole would go.

**The unit question applies, and the registry tests it rather than assumes it.** The paper concludes that single neurons are not the best unit for causal effects. The registry audits native neurons, and it keeps a learned-basis baseline (dictionary features) under the same rule (§1). No single-neuron intervention in the paper changed behaviour. That is a prediction for the registry: a VERIFIED pole's ablation alone should rarely change the next token. The answer experiments' necessity results can check it.

**The skills' citations, against the paper.** `explanation-simulation-scoring` says the explanations were "GPT-4's most confident GPT-2 XL explanations" with "no causal effect found". That fits, except that number explanations beat random. `interpretability-illusions-review` says they "showed no causal mediation". That is right for single neurons, but the explanations about numbers did beat the random baseline. Both skills now say so.

**A question for the maintainer.** Should a VERIFIED pole also need an interventional test, as the paper argues an explanation should? That would change the decision rule and need a `PROTOCOL_VERSION` bump (§6). The page records it as a question, not an issue.
