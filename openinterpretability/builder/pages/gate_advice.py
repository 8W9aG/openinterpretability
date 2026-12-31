"""What to change before the next submission, for each gate that failed.

The experiment page shows this advice under *Next steps* (builder/archive/wiki.py).
"""

# Advice for each failed gate: what to change before the next submission.
GATE_ADVICE = {
    "enough_hard_negatives": "Re-run the review with more hard negatives (protocol minimum: "
    "{min_hard_negatives}).",
    "enough_holdouts": "Re-run the review with more positive holdouts (protocol minimum: "
    "{min_holdouts}).",
    "specificity": "The hypothesis is too broad: the hard negatives listed below fired. Narrow "
    "the claim to exclude them (skill: `interpretability-illusions-review`).",
    "sensitivity": "The hypothesis does not generalise: the holdouts listed below did not fire. "
    "Narrow the claim to what actually fires, or rescan with longer context and broader data "
    "(skill: `native-neuron-audit`).",
    "counterfactual_reproduction": "Predicted Δ did not reproduce. Re-measure the pairs and "
    "recalibrate the predictions, or replace pairs that test the wrong feature.",
    "lookahead_consistent": "The measured mechanism contradicts the claim. Revisit "
    "retrospective vs lookahead (skill: `vocab-projection-lookahead`).",
    "independent_review": "The proposer and reviewer used the same model, and this policy "
    "requires them to differ. Re-review with a different reviewer model.",
    "beats_confound_baseline": "A trivial baseline (token identity, position or 'never "
    "active') explains the probes at least as well as the hypothesis, or the scan predates "
    "confound profiling. Rescan with `open-interpretability audit` and sharpen the claim "
    "beyond the trigger tokens (skill: `interpretability-illusions-review`).",
    "not_default_on": "The unit is active on at least half of its scan's tokens, so no hard "
    "negative of a few words can stay inactive. It can't be audited as a detector; record "
    "it as default-on (docs/PROTOCOL.md §1).",
}
