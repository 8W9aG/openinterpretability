"""Compatibility for the split of the package's top level (#15581)."""

import sys
from importlib import import_module

import pytest

import openinterpretability

GROUPS = {
    "cli": """
        cli_helpers cli_options cli_memory cli_check cli_build cli_query cli_provider
        cli_worker cli_claude_session cli_ask cli_costs cli_trajectories cli_pause
        cli_corpus cli_concepts cli_model_check
    """,
    "cli.auditing": """
        cli_evidence cli_evidence_helpers cli_evidence_inputs cli_evidence_store
        cli_submission cli_review cli_review_checks cli_review_context cli_review_helpers
        cli_measure cli_scan cli_score cli_score_helpers cli_baseline cli_baseline_helpers
        cli_steering_effect cli_head_program cli_probing cli_sweep
    """,
    "cli.archive": """
        cli_registry cli_registry_helpers cli_reproduce cli_reproduce_helpers cli_errata
        cli_coverage cli_crossref cli_sisters cli_superpositions cli_circuits cli_map
        cli_neuronpedia cli_benchmark cli_pole_effects cli_wiring
    """,
    "cli.runs": """
        cli_loop cli_loop_helpers cli_loop_tokens cli_priorities cli_explain
        cli_explain_family cli_explain_helpers cli_answers cli_fix cli_fix_evaluate
        cli_fix_promote cli_fix_reproduce cli_patch cli_patch_history cli_interference
        cli_capability
    """,
    "explain": """
        explain_batched explain_corpus explain_coverage explain_coverage_helpers
        explain_default_on explain_dtype explain_family explain_figure_data explain_groups
        explain_helpers explain_joint explain_narrate explain_output explain_plan
        explain_print explain_records explain_stopped
    """,
    "explain.running": """
        explain_run explain_answers explain_backend explain_confirm explain_land
        explain_reuse explain_share explain_slots
    """,
    "planning": """
        planner planner_circuits planner_claims planner_effects planner_explanations
        planner_heads planner_helpers planner_models planner_shares planner_sisters
        planner_states planner_steered planner_superpositions priorities verify_odds
        until_verified explanation_targets explanation_targets_helpers
    """,
    "loops": """
        experiment_loop experiment_loop_helpers experiment_run loop_batch loop_budget
        loop_bugs loop_commands loop_local loop_pending loop_restart loop_sessions
        loop_tokens loop_types draw_review draw_steps draw_steps_helpers git_fetch
        push_retry rate_limits repeat_check revision
    """,
    "sessions": """
        agy_sessions claude_sessions codex_sessions ask_chat ask_direct ask_mock_review
        ask_run_state default_agents lean_proposer mock_review providers trajectories
        trajectory_joins
    """,
    "corpora": """
        corpus corpus_cache corpus_helpers corpus_layouts corpus_presets corpus_rebuild
        weekly_corpus blends codeid langid names toxicity concepts concept_presets syntax
        syntax_depths syntax_helpers wordnet wordnet_lexicon
    """,
    "scans": """
        evidence evidence_branch evidence_checks evidence_helpers evidence_lenses scan_reuse
        baseline near_misses sweep n2g pole_effects steering_effect score_controls
        audit_options partner_context prior_art measure_disagreements measure_drafts
        measure_pairs measure_simulate measure_simulate_windows
    """,
    "answers": """
        answer_lens answer_prompts answer_readings answer_review answer_review_helpers
        answer_separating inverse_claims agreement
    """,
    "crossmodel": """
        head_sisters head_sister_null sister_rows sisters sisters_helpers circuit_sisters
        superposition_sisters superposition_finders crossref crossref_helpers alignment_rows
        concept_map concept_regions embedding_space hubs
    """,
    "checking": """
        checks checks_helpers capability_checks circuit_checks errata_checks fix_checks
        page_checks patch_unit_checks takedown_checks quoted_numbers explanation_registry
        signing gradient_rewrite wiring_backfill
    """,
    "reproduction": """
        reproduce reproduce_circuit reproduce_explanation reproduce_fix reproduce_helpers
        reproduce_policy explanation_report half_precision model_revisions
        verdict_regression
    """,
    "benchmarks": """
        benchmark benchmark_helpers benchmark_scores neuronpedia_baseline neuronpedia_review
    """,
}
MOVES = [(name, group) for group, names in GROUPS.items() for name in names.split()]


@pytest.mark.parametrize("name,group", MOVES)
def test_legacy_top_level_import(name, group, monkeypatch):
    old = f"openinterpretability.{name}"
    new = f"openinterpretability.{group}.{name}"
    monkeypatch.delitem(sys.modules, old, raising=False)
    monkeypatch.delattr(openinterpretability, name, raising=False)
    with pytest.warns(DeprecationWarning) as caught:
        alias = import_module(old)
    assert f"{old} is deprecated. Import {new} instead." in {str(w.message) for w in caught}
    assert alias is import_module(new)
    assert getattr(openinterpretability, name) is alias
    del sys.modules[old]
    delattr(openinterpretability, name)


def test_the_table_holds_each_moved_module_once():
    assert {name: f"{group}.{name}" for name, group in MOVES} == openinterpretability._MOVED
    assert len(MOVES) == len(openinterpretability._MOVED)


def test_unknown_top_level_module():
    with pytest.raises(ModuleNotFoundError, match="openinterpretability.unknown"):
        import_module("openinterpretability.unknown")
