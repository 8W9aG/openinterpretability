"""Exact outputs of openinterpretability/builder/export/parquet_export.py (#6491)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace as NS

import pyarrow.parquet as pq

from openinterpretability.builder.export import parquet_export as pe
from openinterpretability.builder.registry.tree import build_tree
from openinterpretability.core.analysis.confounds import NO_MATCH
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.core.profiles import SuperpositionMember, SuperpositionProfile
from openinterpretability.core.runtime.run_environment import RunEnvironment
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    AuditRecord,
    ReviewPolicy,
)


def test_unit_columns_populate_only_the_active_kinds_fields():
    all_fields = NS(
        slug="s",
        model_name="m",
        layer=3,
        neuron_idx=7,
        pole="positive",
        head_idx=2,
        dictionary="d",
        feature_idx=9,
        superposition_id="sup-1",
    )
    pole = pe._unit_columns(NS(**vars(all_fields), kind="mlp_neuron_pole"), None)
    assert pole == {
        "slug": "s",
        "model_name": "m",
        "kind": "mlp_neuron_pole",
        "layer": 3,
        "neuron_idx": 7,
        "pole": "positive",
        "head_idx": None,
        "dictionary": None,
        "feature_idx": None,
        "superposition_id": None,
        "superposition_members": None,
    }
    head = pe._unit_columns(NS(**vars(all_fields), kind="attn_head"), None)
    assert (head["neuron_idx"], head["head_idx"], head["dictionary"], head["feature_idx"]) == (
        None,
        2,
        None,
        None,
    )
    feat = pe._unit_columns(NS(**vars(all_fields), kind="dictionary_feature"), None)
    assert (feat["neuron_idx"], feat["head_idx"], feat["dictionary"], feat["feature_idx"]) == (
        None,
        None,
        "d",
        9,
    )
    sup = pe._unit_columns(
        NS(**vars(all_fields), kind="superposition"), NS(neurons=[1, 4], reads_input=False)
    )
    assert (sup["superposition_id"], sup["superposition_members"], sup["neuron_idx"]) == (
        "sup-1",
        [1, 4],
        None,
    )


def test_product_prefers_verdict_env_then_provenance_then_none():
    v_env = NS(agent_product="claude", host="h1")
    p_env = NS(agent_product="codex", host="h2")
    rec_both = NS(verdict=NS(environment=v_env), submission=NS(provenance=NS(environment=p_env)))
    assert pe._product(rec_both) == {"agent_product": "claude", "host": "h1"}

    rec_prov = NS(verdict=NS(environment=None), submission=NS(provenance=NS(environment=p_env)))
    assert pe._product(rec_prov) == {"agent_product": "codex", "host": "h2"}

    rec_no_v = NS(verdict=None, submission=NS(provenance=NS(environment=p_env)))
    assert pe._product(rec_no_v) == {"agent_product": "codex", "host": "h2"}

    rec_none = NS(verdict=None, submission=NS(provenance=None))
    assert pe._product(rec_none) == {"agent_product": None, "host": None}


def test_columns_verdict_columns_and_record_to_row_cover_with_and_without_verdict(record):
    assert pe._columns(None, {"a": "x"}) == {"a": None}
    assert pe._columns(NS(x=5), {"a": "x"}) == {"a": 5}

    bare = AuditRecord(submission=record.submission, verdict=None)
    v_none = pe._verdict_columns(bare)
    assert v_none == {
        "status": None,
        "protocol_version": None,
        "confidence_score": None,
        "sufficiency_score": None,
        "necessity_score": None,
        "hydra_mitigated": None,
        "direct_effect": None,
        "causal_target": None,
        "tests_total": 0,
        "tests_passed": 0,
        "submitting_agent_model": "openai/gpt-test",
        "reviewer_agent_model": None,
        "submitting_contributor": None,
        "reviewer_contributor": None,
        "agent_product": None,
        "host": None,
        "self_reviewed": None,
        "reviewed_at": None,
    }

    tests = [
        AdversarialTestResult(
            kind="hard_negative", prompt="p1", passed=True, expected_active=False, activation=0.0
        ),
        AdversarialTestResult(
            kind="hard_negative", prompt="p2", passed=False, expected_active=False, activation=2.0
        ),
        AdversarialTestResult(
            kind="hard_negative",
            prompt="p3",
            passed=True,
            measured=False,
            expected_active=False,
            activation=0.0,
        ),
    ]
    verdict = record.verdict.model_copy(
        update={
            "policy": ReviewPolicy(protocol_version="1.2"),
            "adversarial_test_results": tests,
            "contributor": "rev-user",
            "environment": RunEnvironment(
                device="cpu",
                dtype="float32",
                torch_version="2.0",
                transformers_version="4.0",
                openinterp_version="0.6.3",
                agent_product="claude",
                host="box",
            ),
        }
    )
    sub = record.submission.model_copy(
        update={"contributor": "sub-user", "model_mlp_width": 64, "model_n_heads": 8}
    )
    full = AuditRecord(submission=sub, verdict=verdict)
    row_json = pe.record_to_row(full)
    row_no_json = pe.record_to_row(full, with_json=False)
    assert row_json["record_json"] == full.model_dump_json()
    assert "record_json" not in row_no_json
    assert row_no_json["status"] == "VERIFIED"
    assert row_no_json["confidence_score"] == 0.86
    assert row_no_json["sufficiency_score"] == 0.6
    assert row_no_json["necessity_score"] == 0.4
    assert row_no_json["hydra_mitigated"] is True
    assert row_no_json["direct_effect"] is False
    assert row_no_json["reviewer_agent_model"] == "anthropic/claude-test"
    assert row_no_json["tests_total"] == 2
    assert row_no_json["tests_passed"] == 1
    assert row_no_json["protocol_version"] == "1.2"
    assert row_no_json["submitting_contributor"] == "sub-user"
    assert row_no_json["reviewer_contributor"] == "rev-user"
    assert row_no_json["self_reviewed"] is False
    assert row_no_json["reviewed_at"] == verdict.timestamp
    assert row_no_json["model_num_layers"] == 24
    assert row_no_json["model_mlp_width"] == 64
    assert row_no_json["model_n_heads"] == 8
    assert row_no_json["explanation"] == sub.natural_language_explanation
    assert row_no_json["activating_tokens"] == sub.activating_tokens
    assert row_no_json["is_lookahead"] is False
    assert row_no_json["target_upcoming_tokens"] == []
    assert row_no_json["kl_divergence"] == 0.002
    assert row_no_json["max_activation"] == 2.5
    assert row_no_json["counterfactuals"] == [cf.model_dump() for cf in sub.counterfactuals]

    no_policy = AuditRecord(submission=sub, verdict=verdict.model_copy(update={"policy": None}))
    assert pe._verdict_columns(no_policy)["protocol_version"] is None


def test_match_columns_corpus_columns_and_balanced_exact_outputs():
    empty_match = pe._match_columns(None)
    assert empty_match["personal_data_r2"] is None
    assert empty_match["personal_data_mi_bits"] is None
    assert empty_match["personal_data_active_tokens"] is None
    assert empty_match["postal_addresses_active_tokens"] is None

    no_labels = pe._match_columns(NS(labels=None))
    assert no_labels == empty_match

    confounds = NS(
        labels={
            "personal data": NS(
                r2=0.33,
                mutual_information_bits=0.44,
                levels=[
                    NS(label=NO_MATCH, active=10),
                    NS(label="email", active=3),
                    NS(label="phone", active=4),
                ],
            )
        }
    )
    matched = pe._match_columns(confounds)
    assert matched["personal_data_r2"] == 0.33
    assert matched["personal_data_mi_bits"] == 0.44
    assert matched["personal_data_active_tokens"] == 7
    assert matched["toxicity_r2"] is None

    assert pe._corpus_columns(None, {}) == {
        "selection": None,
        "corpus_sha256": None,
        "corpus_dataset": None,
        "corpus_revision": None,
        "corpus_license": None,
        "corpus_source_inferred": None,
        "window_tokens": None,
    }
    direct_src = NS(dataset="ds-a", revision="r1", license="mit")
    sidecar_src = NS(dataset="ds-b", revision="r2", license="cc-by")
    prov_direct = NS(
        selection="random",
        corpus_sha256="abc",
        corpus_source=direct_src,
        snippet_tokens=32,
    )
    assert pe._corpus_columns(prov_direct, {"abc": sidecar_src}) == {
        "selection": "random",
        "corpus_sha256": "abc",
        "corpus_dataset": "ds-a",
        "corpus_revision": "r1",
        "corpus_license": "mit",
        "corpus_source_inferred": False,
        "window_tokens": 32,
    }
    prov_inferred = NS(
        selection="random", corpus_sha256="abc", corpus_source=None, snippet_tokens=16
    )
    assert pe._corpus_columns(prov_inferred, {"abc": sidecar_src}) == {
        "selection": "random",
        "corpus_sha256": "abc",
        "corpus_dataset": "ds-b",
        "corpus_revision": "r2",
        "corpus_license": "cc-by",
        "corpus_source_inferred": True,
        "window_tokens": 16,
    }
    assert pe._corpus_columns(prov_inferred, {}) == {
        "selection": "random",
        "corpus_sha256": "abc",
        "corpus_dataset": None,
        "corpus_revision": None,
        "corpus_license": None,
        "corpus_source_inferred": None,
        "window_tokens": 16,
    }
    assert pe._balanced(None) is None
    assert pe._balanced(NS(balanced_accuracy=0.75)) == 0.75


def test_experiment_row_and_standing_columns_populate_every_optional_section(record):
    sub = NS(
        identifier=record.submission.identifier,
        superposition_profile=None,
        model_num_layers=24,
        model_mlp_width=64,
        model_n_heads=8,
        natural_language_explanation="ex",
        activating_tokens=["a"],
        lookahead=record.submission.lookahead,
        max_activation=2.5,
        counterfactuals=[],
        submitting_agent_model="m-sub",
        contributor="sub-c",
        provenance=NS(
            selection="random",
            corpus_sha256="abc",
            corpus_source=None,
            snippet_tokens=16,
            environment=None,
        ),
        supersedes="old-id",
        sister_of="sis-ref",
        confounds=NS(
            token_r2=0.11,
            position_r2=0.22,
            labels={
                "personal data": NS(
                    r2=0.33,
                    mutual_information_bits=0.44,
                    levels=[NS(label="email", active=2)],
                )
            },
        ),
        correlated_neurons=[
            NS(neuron_idx=42, pole="negative", coactivation_lift_lower=2.5, spearman=0.8)
        ],
        vocabulary_lens=NS(
            jacobian_promoted=["a"],
            logit_promoted=["b"],
            jacobian_promoted_z=[1.5],
            logit_promoted_z=[2.5],
            overlap=0.5,
            direction_cosine=0.6,
            jacobian_kurtosis=3.5,
        ),
        input_attribution=NS(
            examples=[{"prompt": "hi"}],
            current_token_share=0.4,
            mean_distance=2.0,
            ablation_agreement=0.9,
        ),
        head_profile=NS(
            previous_token_score=0.1,
            duplicate_token_score=0.2,
            induction_score=0.3,
            ov_lens=NS(copying_score=0.4, copy_share=0.5, suppression_share=0.6),
        ),
        dictionary_profile=NS(explained_variance=0.85, mean_l0=12.0, dead_share=0.05, density=0.02),
    )
    verdict = NS(
        status="VERIFIED",
        policy=NS(protocol_version="1.2"),
        confidence_score=0.9,
        causal_metrics=None,
        adversarial_test_results=[],
        reviewer_agent_model="m-rev",
        contributor="rev-c",
        environment=None,
        timestamp=datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
        metrics=NS(
            balanced_accuracy=0.91,
            confound_baseline="token",
            confound_baseline_accuracy=0.55,
        ),
        joint_ablation=NS(redundancy_ratio=0.35, interaction=0.07, additive_ratio=1.6),
        explanation_scores=NS(
            detection=NS(balanced_accuracy=0.88),
            fuzzing=NS(balanced_accuracy=0.77),
            embedding_auroc=0.66,
        ),
    )
    fake_rec = NS(
        submission=sub,
        verdict=verdict,
        self_reviewed=False,
        model_dump_json=lambda: '{"ok":true}',
    )
    exp = NS(
        id="exp-1",
        is_latest=True,
        standing=NS(status="VERIFIED"),
        counts=True,
        errata=[NS(id="E1"), NS(id="E2")],
        sig=NS(
            p_useful=0.01,
            conclusiveness=0.99,
            direction="verified",
            negatives=NS(clusters=5),
            holdouts=NS(clusters=7),
        ),
        reuses="prior-1",
        record=fake_rec,
        tests=None,  # the record holds its probe results
    )
    sources = {"abc": NS(dataset="ds-inferred", revision="r1", license="mit")}
    row = pe.experiment_row(exp, sources)
    assert row["record_json"] == '{"ok":true}'
    assert row["corpus_dataset"] == "ds-inferred"
    assert row["corpus_source_inferred"] is True
    assert row["personal_data_r2"] == 0.33
    assert "record_json" not in pe.experiment_row(exp, with_json=False)
    assert pe.experiment_row(exp, None)["corpus_dataset"] is None
    assert row["experiment_id"] == "exp-1"
    assert row["is_latest"] is True
    assert row["unit_status"] == "VERIFIED"
    assert row["counts_toward_status"] is True
    assert row["errata"] == ["E1", "E2"]
    assert row["p_useful"] == 0.01
    assert row["conclusiveness"] == 0.99
    assert row["evidence_direction"] == "verified"
    assert row["reuses_probes_of"] == "prior-1"
    counted = pe.experiment_row(NS(**{**vars(exp), "tests": (9, 4)}), sources)  # slim (#4805)
    assert (counted["tests_total"], counted["tests_passed"]) == (9, 4)
    assert (row["tests_total"], row["tests_passed"]) != (9, 4)
    assert row["supersedes"] == "old-id"
    assert row["sister_of"] == "sis-ref"
    assert row["balanced_accuracy"] == 0.91
    assert row["effective_hard_negatives"] == 5
    assert row["effective_holdouts"] == 7
    assert row["confound_baseline"] == "token"
    assert row["confound_baseline_accuracy"] == 0.55
    assert row["token_r2"] == 0.11 and row["position_r2"] == 0.22
    assert (
        row["top_partner_neuron"],
        row["top_partner_pole"],
        row["top_partner_lift"],
        row["top_partner_spearman"],
    ) == (42, "negative", 2.5, 0.8)
    assert row["redundancy_ratio"] == 0.35
    assert (row["joint_interaction"], row["joint_additive_ratio"]) == (0.07, 1.6)
    assert (
        row["jacobian_promoted"],
        row["logit_promoted"],
        row["jacobian_promoted_z"],
        row["logit_promoted_z"],
        row["lens_overlap"],
        row["lens_direction_cosine"],
        row["jacobian_kurtosis"],
    ) == (["a"], ["b"], [1.5], [2.5], 0.5, 0.6, 3.5)
    assert (
        row["current_token_share"],
        row["context_mean_distance"],
        row["context_ablation_agreement"],
    ) == (0.4, 2.0, 0.9)
    assert (row["detection_score"], row["fuzzing_score"], row["embedding_auroc"]) == (
        0.88,
        0.77,
        0.66,
    )
    assert (
        row["previous_token_score"],
        row["duplicate_token_score"],
        row["induction_score"],
        row["ov_copying_score"],
        row["ov_copy_share"],
        row["ov_suppression_share"],
    ) == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    assert (
        row["dictionary_explained_variance"],
        row["dictionary_mean_l0"],
        row["dictionary_dead_share"],
        row["feature_density"],
    ) == (0.85, 12.0, 0.05, 0.02)

    no_standing = NS(**{**vars(exp), "standing": None})
    assert pe._standing_columns(no_standing)["unit_status"] is None


def test_row_order_exact_tuple_for_each_unit_kind():
    base = {
        "model_name": "m",
        "layer": 2,
        "dictionary": None,
        "superposition_id": None,
        "neuron_idx": None,
        "head_idx": None,
        "feature_idx": None,
        "pole": None,
        "experiment_id": "e1",
    }
    assert pe._row_order(
        {**base, "kind": "mlp_neuron_pole", "neuron_idx": 0, "pole": "positive"}
    ) == (
        "m",
        2,
        0,
        "",
        0,
        "positive",
        "e1",
    )
    assert pe._row_order(
        {**base, "kind": "dictionary_feature", "dictionary": "d1", "feature_idx": 5}
    ) == (
        "m",
        2,
        2,
        "d1",
        5,
        "",
        "e1",
    )
    assert pe._row_order({**base, "kind": "superposition", "superposition_id": "s1"}) == (
        "m",
        2,
        3,
        "s1",
        0,
        "",
        "e1",
    )


def test_schema_order_batches_width_and_export_registry(record, tmp_path, monkeypatch):
    full_schema = pe.registry_schema()
    slim_schema = pe.registry_schema(False)
    assert full_schema == pe.REGISTRY_SCHEMA
    assert "record_json" not in slim_schema.names
    assert len(slim_schema) == len(full_schema) - 1

    assert pe._with_width({"model_name": "m", "model_mlp_width": 64}, {"m": 128}) == {
        "model_name": "m",
        "model_mlp_width": 64,
    }
    assert pe._with_width({"model_name": "m", "model_mlp_width": None}, {"m": 128}) == {
        "model_name": "m",
        "model_mlp_width": 128,
    }
    assert pe._with_width({"model_name": "other", "model_mlp_width": None}, {"m": 128}) == {
        "model_name": "other",
        "model_mlp_width": None,
    }

    # Build records across all 4 unit kinds, with index 0 and missing width on one record.
    t1 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    t2 = datetime(2026, 10, 2, 12, 0, tzinfo=UTC)
    from openinterpretability.core.schemas import ExperimentProvenance

    r_pole = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": NeuronIdentifier(
                        model_name="m", layer=1, neuron_idx=0, pole="positive"
                    ),
                    "model_mlp_width": None,
                    "provenance": ExperimentProvenance(
                        selection="random",
                        corpus_sha256="abc",
                        snippet_tokens=16,
                        dtype="float32",
                        corpus="c",
                        n_snippets=1,
                        tokens_scanned=16,
                        harness_version="0.6.3",
                    ),
                }
            ),
            "verdict": record.verdict.model_copy(update={"timestamp": t1}),
        }
    )
    r_head = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": HeadIdentifier(model_name="m", layer=1, head_idx=0),
                    "model_mlp_width": 32,
                    "model_n_heads": 4,
                }
            ),
            "verdict": record.verdict.model_copy(update={"timestamp": t2}),
        }
    )
    r_feat = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": FeatureIdentifier(
                        model_name="m", layer=1, dictionary="dict-a", feature_idx=5
                    ),
                    "model_mlp_width": 32,
                }
            ),
        }
    )
    r_sup = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": SuperpositionIdentifier(
                        model_name="m", layer=1, superposition_id="0123456789ab"
                    ),
                    "superposition_profile": SuperpositionProfile(
                        members=[
                            SuperpositionMember(neuron_idx=1, weight=0.6),
                            SuperpositionMember(neuron_idx=2, weight=0.8),
                        ],
                        method="pca",
                        source="scan",
                    ),
                    "model_mlp_width": 32,
                }
            ),
        }
    )
    assert pe.record_to_row(r_sup)["superposition_members"] == [1, 2]

    models = build_tree([r_sup, r_feat, r_head, r_pole], [])
    exps = [e for m in models for la in m.layers for u in la.units for e in u.experiments]
    sources = {"abc": NS(dataset="ds-x", revision="r1", license="mit")}

    monkeypatch.setattr(pe, "BATCH_ROWS", 2)
    batches = list(pe.record_batches(exps, sources))
    assert [b.num_rows for b in batches] == [2, 2]
    assert "record_json" in batches[0].schema.names
    assert batches[0].column("record_json").to_pylist()[0] == r_pole.model_dump_json()
    assert batches[0].column("corpus_dataset").to_pylist()[0] == "ds-x"

    seen_with_json = []
    real_experiment_row = pe.experiment_row

    def spy_experiment_row(*args, **kwargs):
        seen_with_json.append(kwargs.get("with_json"))
        return real_experiment_row(*args, **kwargs)

    monkeypatch.setattr(pe, "experiment_row", spy_experiment_row)
    slim_batches = list(pe.record_batches(exps, sources, with_json=False))
    monkeypatch.setattr(pe, "experiment_row", real_experiment_row)
    assert seen_with_json == [False] * 4
    assert "record_json" not in slim_batches[0].schema.names
    assert slim_batches[0].column("corpus_dataset").to_pylist()[0] == "ds-x"

    full_table = pe.records_to_table(exps, sources)
    assert "record_json" in full_table.column_names
    assert full_table.column("corpus_dataset").to_pylist()[0] == "ds-x"

    empty_full = pe.records_to_table([])
    assert empty_full.schema == pe.REGISTRY_SCHEMA and empty_full.num_rows == 0
    empty_slim = pe.records_to_table([], with_json=False)
    assert empty_slim.schema == slim_schema and empty_slim.num_rows == 0

    table = pe.records_to_table(exps, with_json=False)
    assert "record_json" not in table.column_names
    assert table.column("kind").to_pylist() == [
        "mlp_neuron_pole",
        "attn_head",
        "dictionary_feature",
        "superposition",
    ]
    assert table.column("model_mlp_width").to_pylist() == [32, 32, 32, 32]
    assert table.column("neuron_idx").to_pylist()[0] == 0

    out_dir = tmp_path / "site"
    latest = pe.export_registry(exps, out_dir, sources)
    # Exporting a second time into the same folder exercises exist_ok=True.
    latest = pe.export_registry(exps, out_dir, sources)
    assert latest == out_dir / "data" / "registry.parquet"
    assert sorted(p.name for p in (out_dir / "data").iterdir()) == [
        "manifest.json",
        "registry.parquet",
        "snapshots",
    ]
    pf = pq.ParquetFile(latest)
    assert "record_json" in pf.schema_arrow.names
    assert pf.read().column("corpus_dataset").to_pylist()[0] == "ds-x"
    assert pf.num_row_groups == 2
    assert pf.metadata.row_group(0).column(0).compression == "ZSTD"
    digest = hashlib.sha256(latest.read_bytes()).hexdigest()[:16]
    snapshot = out_dir / "data" / "snapshots" / f"registry-{digest}.parquet"
    assert snapshot.read_bytes() == latest.read_bytes()
    manifest_text = (out_dir / "data" / "manifest.json").read_text()
    assert manifest_text.endswith("\n")
    expected_manifest = {
        "latest": "data/registry.parquet",
        "snapshot": f"data/snapshots/registry-{digest}.parquet",
        "sha256_prefix": digest,
        "experiments": 4,
        "updated_at": t2.isoformat(),
    }
    assert manifest_text == json.dumps(expected_manifest, indent=2) + "\n"

    slim_dir = tmp_path / "slim"
    slim_latest = pe.export_registry(exps, slim_dir, sources, with_json=False)
    slim_pf = pq.ParquetFile(slim_latest)
    assert "record_json" not in slim_pf.schema_arrow.names
    assert slim_pf.read().column("corpus_dataset").to_pylist()[0] == "ds-x"

    empty_dir = tmp_path / "empty"
    empty_latest = pe.export_registry([], empty_dir, with_json=False)
    assert "record_json" not in pq.ParquetFile(empty_latest).schema_arrow.names
    empty_manifest = json.loads((empty_dir / "data" / "manifest.json").read_text())
    assert empty_manifest["experiments"] == 0 and empty_manifest["updated_at"] is None
