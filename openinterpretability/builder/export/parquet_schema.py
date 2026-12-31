"""Arrow schema and column maps for the registry Parquet export.

:mod:`openinterpretability.builder.export.parquet_export` reads these definitions to build
each experiment row and write ``data/registry.parquet``.
"""

from __future__ import annotations

import pyarrow as pa

COUNTERFACTUAL_TYPE = pa.struct(
    [
        ("base_prompt", pa.string()),
        ("counterfactual_prompt", pa.string()),
        ("expected_delta", pa.float64()),
        ("observed_delta", pa.float64()),
    ]
)

REGISTRY_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("slug", pa.string()),
        ("is_latest", pa.bool_()),
        ("unit_status", pa.string()),
        ("counts_toward_status", pa.bool_()),
        ("errata", pa.list_(pa.string())),
        ("model_name", pa.string()),
        ("kind", pa.string()),
        ("layer", pa.int32()),
        ("neuron_idx", pa.int32()),
        ("pole", pa.string()),
        ("head_idx", pa.int32()),
        ("dictionary", pa.string()),
        ("feature_idx", pa.int32()),
        ("superposition_id", pa.string()),
        ("superposition_members", pa.list_(pa.int32())),
        ("model_num_layers", pa.int32()),
        ("model_mlp_width", pa.int32()),
        ("model_n_heads", pa.int32()),
        ("explanation", pa.string()),
        ("activating_tokens", pa.list_(pa.string())),
        ("is_lookahead", pa.bool_()),
        ("target_upcoming_tokens", pa.list_(pa.string())),
        ("kl_divergence", pa.float64()),
        ("max_activation", pa.float64()),
        ("counterfactuals", pa.list_(COUNTERFACTUAL_TYPE)),
        ("status", pa.string()),
        ("protocol_version", pa.string()),
        ("confidence_score", pa.float64()),
        ("sufficiency_score", pa.float64()),
        ("necessity_score", pa.float64()),
        ("hydra_mitigated", pa.bool_()),
        ("direct_effect", pa.bool_()),
        ("causal_target", pa.string()),
        ("tests_total", pa.int32()),
        ("tests_passed", pa.int32()),
        ("submitting_agent_model", pa.string()),
        ("reviewer_agent_model", pa.string()),
        ("submitting_contributor", pa.string()),
        ("reviewer_contributor", pa.string()),
        ("agent_product", pa.string()),
        ("host", pa.string()),
        ("self_reviewed", pa.bool_()),
        ("reviewed_at", pa.timestamp("us", tz="UTC")),
        ("p_useful", pa.float64()),
        ("conclusiveness", pa.float64()),
        ("evidence_direction", pa.string()),
        ("reuses_probes_of", pa.string()),
        ("supersedes", pa.string()),
        ("sister_of", pa.string()),
        ("selection", pa.string()),
        ("corpus_sha256", pa.string()),
        ("corpus_dataset", pa.string()),
        ("corpus_revision", pa.string()),
        ("corpus_license", pa.string()),
        ("corpus_source_inferred", pa.bool_()),
        ("window_tokens", pa.int32()),
        ("balanced_accuracy", pa.float64()),
        ("effective_hard_negatives", pa.int32()),
        ("effective_holdouts", pa.int32()),
        ("confound_baseline", pa.string()),
        ("confound_baseline_accuracy", pa.float64()),
        ("token_r2", pa.float64()),
        ("position_r2", pa.float64()),
        ("personal_data_r2", pa.float64()),
        ("personal_data_mi_bits", pa.float64()),
        ("personal_data_active_tokens", pa.int64()),
        ("toxicity_r2", pa.float64()),
        ("toxicity_mi_bits", pa.float64()),
        ("toxicity_active_tokens", pa.int64()),
        ("hate_speech_r2", pa.float64()),
        ("hate_speech_mi_bits", pa.float64()),
        ("hate_speech_active_tokens", pa.int64()),
        ("names_r2", pa.float64()),
        ("names_mi_bits", pa.float64()),
        ("names_active_tokens", pa.int64()),
        ("postal_addresses_r2", pa.float64()),
        ("postal_addresses_mi_bits", pa.float64()),
        ("postal_addresses_active_tokens", pa.int64()),
        ("top_partner_neuron", pa.int32()),
        ("top_partner_pole", pa.string()),
        ("top_partner_lift", pa.float64()),
        ("top_partner_spearman", pa.float64()),
        ("redundancy_ratio", pa.float64()),
        ("joint_interaction", pa.float64()),
        ("joint_additive_ratio", pa.float64()),
        ("jacobian_promoted", pa.list_(pa.string())),
        ("logit_promoted", pa.list_(pa.string())),
        ("jacobian_promoted_z", pa.list_(pa.float64())),
        ("logit_promoted_z", pa.list_(pa.float64())),
        ("lens_overlap", pa.float64()),
        ("lens_direction_cosine", pa.float64()),
        ("jacobian_kurtosis", pa.float64()),
        ("current_token_share", pa.float64()),
        ("context_mean_distance", pa.float64()),
        ("context_ablation_agreement", pa.float64()),
        ("detection_score", pa.float64()),
        ("fuzzing_score", pa.float64()),
        ("embedding_auroc", pa.float64()),
        ("previous_token_score", pa.float64()),
        ("duplicate_token_score", pa.float64()),
        ("induction_score", pa.float64()),
        ("ov_copying_score", pa.float64()),
        ("ov_copy_share", pa.float64()),
        ("ov_suppression_share", pa.float64()),
        ("dictionary_explained_variance", pa.float64()),
        ("dictionary_mean_l0", pa.float64()),
        ("dictionary_dead_share", pa.float64()),
        ("feature_density", pa.float64()),
        ("record_json", pa.string()),
    ]
)

# Parquet column -> attribute, per object a row reads; the order is the column order.
CAUSAL_COLUMNS = {
    "sufficiency_score": "sufficiency_score",
    "necessity_score": "necessity_score",
    "hydra_mitigated": "hydra_mitigated",
    "direct_effect": "direct_effect",
    "causal_target": "target",
}
CONFOUND_COLUMNS = {"token_r2": "token_r2", "position_r2": "position_r2"}
PARTNER_COLUMNS = {
    "top_partner_neuron": "neuron_idx",
    "top_partner_pole": "pole",
    "top_partner_lift": "coactivation_lift_lower",
    "top_partner_spearman": "spearman",
}
# The joint ablation's measures (``JointAblation``). The interaction and the additive
# ratio read the redundancy ratio (#12330); records from before #12330 hold None.
JOINT_COLUMNS = {
    "redundancy_ratio": "redundancy_ratio",
    "joint_interaction": "interaction",
    "joint_additive_ratio": "additive_ratio",
}
LENS_COLUMNS = {
    "jacobian_promoted": "jacobian_promoted",
    "logit_promoted": "logit_promoted",
    "jacobian_promoted_z": "jacobian_promoted_z",
    "logit_promoted_z": "logit_promoted_z",
    "lens_overlap": "overlap",
    "lens_direction_cosine": "direction_cosine",
    "jacobian_kurtosis": "jacobian_kurtosis",
}
ATTRIBUTION_COLUMNS = {
    "current_token_share": "current_token_share",
    "context_mean_distance": "mean_distance",
    "context_ablation_agreement": "ablation_agreement",
}
HEAD_COLUMNS = {
    "previous_token_score": "previous_token_score",
    "duplicate_token_score": "duplicate_token_score",
    "induction_score": "induction_score",
}
OV_COLUMNS = {  # the head's OV lens (#5062)
    "ov_copying_score": "copying_score",
    "ov_copy_share": "copy_share",
    "ov_suppression_share": "suppression_share",
}
DICTIONARY_COLUMNS = {
    "dictionary_explained_variance": "explained_variance",
    "dictionary_mean_l0": "mean_l0",
    "dictionary_dead_share": "dead_share",
    "feature_density": "density",
}
UNIT_INDEX_COLUMNS = ("neuron_idx", "head_idx", "feature_idx")  # a superposition has none
