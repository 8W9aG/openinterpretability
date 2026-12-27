# Protocol worked example

This page was §7 of [`PROTOCOL.md`](PROTOCOL.md). It moved to keep that file under the line limit (#8977).

Qwen2.5-0.5B, layer 11, neuron 4255, positive pole, selected at random (`wiki/experiments/Qwen--Qwen2.5-0.5B/L11/N4255-positive/`).

- **Hypothesis:** fires on the connective that introduces examples of a category just named ("industries, *including* …", "such *as*").
- **v0.1 verdict: VERIFIED (0.91).** Ten easy negatives outweighed three failed holdouts, and Δ predictions of 0.40 and 0.30 "passed" with observed values of 0.11 and 0.08.
- **v0.2 verdict: NEEDS_REVISION.** Specificity was 1.0 but sensitivity only 0.4: "for example", "like" and "among them" did not fire. Counterfactual reproduction was 1/4. Proposer and reviewer were the same model.
- **v0.3 re-evaluation: NEEDS_REVISION.** It also fails `beats_confound_baseline`, because the scan predates confound profiling. A rescan found:
  - token identity explains 24% of activation variance and position about 0%.
  - the mean strength on " including" is 0.37, below the 0.43 "active" threshold, so the token alone does not make the neuron fire and context matters.
  - no layer-11 neuron correlates above |r| = 0.10, yet co-activation tells a different story. Ten neuron poles co-fire on 40–52 of its ~180 active tokens, a lift of at least 10–13 at the 95% lower bound. Global correlation hid them because the coupling exists only when the neuron fires.
  - Ablating the top three partners moves the output about 14× more than ablating N4255 alone. With the partners removed, N4255 adds almost nothing (redundancy ratio 0.02). The ratio alone can't say whether the two effects interact or only add (#9978).
  - Its logit-lens tokens ("oor", " Fälle", ".ordinal") were noise. The Jacobian lens shares none of them and is just as flat (kurtosis 3.0). This supports the retrospective claim rather than revealing a hidden prediction role.
- **Next submission should:** narrow the claim to the token *including* (and *e.g.*) after a category noun, and get an independent reviewer.
