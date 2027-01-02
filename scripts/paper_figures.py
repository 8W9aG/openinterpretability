"""Write each paper's media and the interactive page's data. It needs no model.

The source of each file is the results.jsonl of a paper in papers/.

Run it after a change to the results. ``--check`` writes nothing, and fails if a file differs.
"""

import argparse
import json
import sys
from pathlib import Path

import figures_agent_family
import figures_arc_annealing
import figures_arc_retention
import figures_below_line
import figures_compressed_sensing
import figures_concept_space
import figures_condition_null
import figures_conformal
import figures_copy_bonus_benefit
import figures_copy_bonus_confirm
import figures_copy_bonus_gate
import figures_copy_bonus_nonlinear
import figures_copy_bonus_pointer
import figures_copy_bonus_selective
import figures_copy_first_unit
import figures_copy_heads
import figures_count_tiles
import figures_coverage_planner
import figures_days_development
import figures_default_on
import figures_default_on_decoding
import figures_depth
import figures_development
import figures_development_late
import figures_development_llc
import figures_development_olmo
import figures_development_savings
import figures_development_seeds
import figures_development_sva
import figures_dormant
import figures_explanation_cost
import figures_explanation_fixes
import figures_fisher_keep
import figures_fix_robustness
import figures_fixed_answer
import figures_gate_fix
import figures_gradient_routing
import figures_granger
import figures_instruct_difference
import figures_key_genericity
import figures_knowledge_split
import figures_lora_keep
import figures_lora_units
import figures_native_clean
import figures_native_learned
import figures_nf4_keep
import figures_plasticity
import figures_protected_tuning
import figures_pruning_keep
import figures_random_change_keep
import figures_reasoning_core
import figures_revise_baseline
import figures_rome_keep
import figures_rome_sequence
import figures_route_behaviour
import figures_route_keep
import figures_route_proxies
import figures_sequential_seeds
import figures_sequential_tuning
import figures_size_specificity
import figures_spd_input
import figures_spectral_cut_keep
import figures_spectral_cut_narrow
import figures_syntax
import figures_template_tuning
import figures_token_set
import figures_toy_superposition
import figures_traffic_map
import figures_traffic_size
import figures_transfer
import figures_unseen_types
import figures_verdict
import figures_verdict_reliability
import figures_verify
import figures_weight_average_keep
import figures_why_rest
import figures_why_rest_equal
import figures_why_rest_position
import figures_why_rest_push
import figures_wrapper_prune
import rome_all_stats

PAPERS = Path(__file__).parents[1] / "papers"


def _rows(paper: str, name: str = "results.jsonl") -> list[dict]:
    """Return the rows of one paper's results, or of another results file of the paper.

    Args:
        paper: Folder name of the paper under ``papers/``.
        name: Filename of the JSONL results file to read.

    Raises:
        ValueError: A line is not valid JSON. The message gives the file, the line number,
            the length of the line and its last characters, because a short read once gave
            a line that is not in the file (#11334).
    """
    path = PAPERS / paper / name
    rows = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{number}: not valid JSON ({error.msg} at character {error.pos}); "
                    f"the line has {len(line)} characters and ends {line[-40:]!r}"
                ) from error
    return rows


def _other_models(paper: str) -> dict[str, list[dict]]:
    """Return the rows of each results-<model>.jsonl of a paper, by the model's short name.

    Args:
        paper: Folder name of the paper under ``papers/``.
    """
    found = {}
    for path in sorted((PAPERS / paper).glob("results-*.jsonl")):
        rows = _rows(paper, path.name)
        model = next(r["model"] for r in rows if r["kind"] == "sample")
        found[model.split("/")[-1]] = rows
    return found


def build_all() -> dict[str, str]:  # long-function: one entry for each paper
    """Return each figure's SVG text by its path under papers/."""
    poles = _rows("default-on-poles")
    resting = _rows("why-neurons-rest")
    dip = next(row["dip"] for row in poles if row.get("part") == "band_population")
    papers = {
        "agent-family-comparison": figures_agent_family.build(_rows("agent-family-comparison")),
        "default-on-poles": {
            "rest.svg": figures_default_on.rest(poles, dip),
            "clamps.svg": figures_default_on.clamps(),
            "cost.svg": figures_default_on.cost(poles),
            "kl-ratio.svg": figures_default_on.kl_ratio(poles),
            "tails.svg": figures_default_on_decoding.tails(poles),
            "decoding.svg": figures_default_on_decoding.decoding(poles),
            "ridges.svg": figures_depth.ridges(poles, dip),
        },
        "shared-concept-space": figures_concept_space.build(
            _rows("shared-concept-space"), _rows("shared-concept-space", "one-corpus.jsonl")
        ),
        "arc-retention": figures_arc_retention.build(_rows("arc-retention")),
        "arc-annealing": figures_arc_annealing.build(_rows("arc-annealing"))
        | {"full.svg": figures_arc_annealing.full(_rows("arc-annealing", "full-results.jsonl"))},
        "copy-bonus-confirmation": figures_copy_bonus_confirm.build(
            _rows("copy-bonus-confirmation")
        ),
        "context-gated-copy-bonus": figures_copy_bonus_gate.build(
            _rows("context-gated-copy-bonus")
        ),
        "copy-first-unit": figures_copy_first_unit.build(
            [r for r in _rows("copy-first-unit") if "prompt" in r],
            _rows("copy-first-unit", "sizes.jsonl"),
        ),
        "copy-head-attention": figures_copy_heads.build(
            [r for r in _rows("copy-head-attention") if "prompt" in r]
        ),
        "count-tiles": figures_count_tiles.build(_rows("count-tiles")),
        "days-development": figures_days_development.build(_rows("days-development")),
        "coverage-planner": figures_coverage_planner.build(_rows("coverage-planner")),
        "compressed-sensing-units": figures_compressed_sensing.build(
            _rows("compressed-sensing-units")
        ),
        "conformal-line": figures_conformal.build(
            _rows("conformal-line"),
            _rows("conformal-line", "uncovered.jsonl"),
            _rows("conformal-line", "results-by-document.jsonl"),
        ),
        "instruct-difference": figures_instruct_difference.build(_rows("instruct-difference")),
        "neuron-development": {
            **figures_development.build(_rows("neuron-development")),
            "paired.svg": figures_development_savings.paired(
                _rows("neuron-development", "results.events.jsonl")
            ),
            "dormant.svg": figures_dormant.figure(
                _rows("neuron-development", "results.dormant.jsonl")
            ),
            "plasticity.svg": figures_plasticity.figure(
                _rows("neuron-development", "results.plasticity.jsonl")
            ),
            "late.svg": figures_development_late.figure(
                _rows("neuron-development", "results.late.jsonl")
            ),
            "seeds.svg": figures_development_seeds.figure(
                _rows("neuron-development"), _rows("neuron-development", "results.seed1.jsonl")
            ),
            "olmo2.svg": figures_development_olmo.figure(
                _rows("neuron-development"), _rows("neuron-development", "results.olmo2.jsonl")
            ),
            "sva.svg": figures_development_sva.figure(
                _rows("neuron-development", "results.sva.jsonl")
            ),
            "llc.svg": figures_development_llc.figure(
                _rows("neuron-development", "results.llc.jsonl"),
                _rows("neuron-development", "results.late.jsonl"),
            ),
        },
        "explanation-guided-fixes": figures_explanation_fixes.build(
            _rows("explanation-guided-fixes")
        )
        | figures_fixed_answer.build(_rows("explanation-guided-fixes"))
        | figures_gate_fix.build(_rows("explanation-guided-fixes"))
        | figures_key_genericity.build(_rows("explanation-guided-fixes"))
        | figures_explanation_cost.build(_rows("explanation-guided-fixes"))
        | figures_fix_robustness.build(_rows("explanation-guided-fixes"))
        | figures_route_behaviour.build(_rows("explanation-guided-fixes"))
        | figures_route_proxies.build(_rows("explanation-guided-fixes"))
        | figures_knowledge_split.build(_rows("explanation-guided-fixes")),
        "below-the-line": figures_below_line.build(_rows("below-the-line")),
        "benefit-targeted-copy-gate": figures_copy_bonus_benefit.build(
            _rows("benefit-targeted-copy-gate")
        ),
        "nonlinear-joint-copy-gate": figures_copy_bonus_nonlinear.build(
            _rows("nonlinear-joint-copy-gate")
        ),
        "token-selective-copy-bonus": figures_copy_bonus_selective.build(
            _rows("token-selective-copy-bonus")
        ),
        "pointer-head-copy-bonus": figures_copy_bonus_pointer.build(
            _rows("pointer-head-copy-bonus")
        ),
        "fisher-keep": figures_fisher_keep.build(
            _rows("fisher-keep"),
            _rows("fisher-keep", "pole-effects.jsonl"),
            _rows("fisher-keep", "results.replication.jsonl"),
        ),
        "gradient-routing-control": figures_gradient_routing.build(
            _rows("gradient-routing-control")
        ),
        "granger-development": figures_granger.build(
            _rows("granger-development"), _rows("granger-development", "results.series.jsonl")
        ),
        "explanations-across-models": figures_transfer.build(_rows("explanations-across-models")),
        "lora-keep": figures_lora_keep.build(_rows("lora-keep")),
        "protected-tuning": figures_protected_tuning.build(_rows("protected-tuning")),
        "lora-units": figures_lora_units.build(
            _rows("lora-units"),
            _rows("lora-units", "results.units.jsonl"),
            _rows("lora-units", "results.seeds.jsonl"),
            _rows("lora-units", "results.repeat.jsonl"),
        ),
        "native-neurons-clean": figures_native_clean.build(_rows("native-neurons-clean")),
        "native-vs-learned": figures_native_learned.build(_rows("native-vs-learned")),
        "nf4-keep": figures_nf4_keep.build(
            _rows("nf4-keep"), _rows("nf4-keep", "results-qlora.jsonl")
        ),
        "patching-condition-null": figures_condition_null.build(_rows("patching-condition-null")),
        "pruning-keep": figures_pruning_keep.build(_rows("pruning-keep")),
        "random-change-keep": figures_random_change_keep.build(
            _rows("random-change-keep"),
            _rows("random-change-keep", "results-low-rank.jsonl")
            + _rows("random-change-keep", "results-spectrum.jsonl"),
        ),
        "reasoning-core": figures_reasoning_core.build(_rows("reasoning-core")),
        "rome-keep": figures_rome_keep.build(
            _rows("rome-keep"),
            [
                ("L1", _rows("rome-keep", "results-layer1.jsonl")),
                ("L2", _rows("rome-keep", "results-layer2.jsonl")),
                ("L3", _rows("rome-keep", "results-layer3.jsonl")),
                ("L4", _rows("rome-keep", "results-layer4.jsonl")),
                ("L2, stacked", _rows("rome-keep", "results-sequential.jsonl")),
            ],
            _rows("rome-keep", "results-writes.jsonl"),
        ),
        "rome-sequence": figures_rome_sequence.build(
            _rows("rome-sequence"),
            [
                _rows("rome-sequence", f.name)
                for f in sorted((PAPERS / "rome-sequence").glob("results*.jsonl"))
            ],
            _rows("rome-sequence", "growth.jsonl"),
            [
                _rows("rome-sequence", f.name)
                for f in sorted((PAPERS / "rome-sequence").glob("*-cap-*.jsonl"))
            ],
            [
                _rows("rome-sequence", f"results-held/{f.name}")
                for f in sorted((PAPERS / "rome-sequence" / "results-held").glob("*.jsonl"))
            ],
            {
                rome_all_stats.arm_label(f): _rows("rome-sequence", f"results-all/{f.name}")
                for f in sorted((PAPERS / "rome-sequence" / "results-all").glob("*.jsonl"))
            },
        ),
        "revise-baseline": figures_revise_baseline.build(_rows("revise-baseline")),
        "route-keep": figures_route_keep.build(_rows("route-keep")),
        "size-specificity": figures_size_specificity.build(_rows("size-specificity")),
        "spd-input-projections": figures_spd_input.build(_rows("spd-input-projections")),
        "spectral-cut-keep": figures_spectral_cut_keep.build(_rows("spectral-cut-keep")),
        "spectral-cut-narrow": figures_spectral_cut_narrow.build(
            _rows("spectral-cut-narrow"), _rows("spectral-cut-narrow", "spectrum.jsonl")
        ),
        "syntax-positive-controls": figures_syntax.build(
            _rows("syntax-positive-controls"),
            _other_models("syntax-positive-controls"),
            _rows("syntax-positive-controls", "results.followups.jsonl"),
        ),
        "template-or-tuning": figures_template_tuning.build(
            _rows("template-or-tuning"),
            [
                (size, _rows("template-or-tuning", f"extension-{size.lower()}.jsonl"))
                for size in ("0.5B", "1.5B")
            ],  # fmt: skip
        ),
        "token-set-ceiling": figures_token_set.build(_rows("token-set-ceiling")),
        "toy-superposition-finders": figures_toy_superposition.build(
            _rows("toy-superposition-finders")
        ),
        "traffic-map": {
            **figures_traffic_map.build(_rows("traffic-map")),
            "sizes.svg": figures_traffic_size.sizes(
                _rows("traffic-map"),
                _rows("traffic-map", "results.routes.jsonl"),
                {
                    size: _rows("traffic-map", f"results.{size}.jsonl")
                    for size in ("absolute", "relative")
                },
            ),
        },
        "weight-average-keep": figures_weight_average_keep.build(_rows("weight-average-keep")),
        "unseen-neuron-types": figures_unseen_types.build(_rows("unseen-neuron-types")),
        "wrapper-prune": figures_wrapper_prune.build(
            _rows("wrapper-prune"), _rows("wrapper-prune", "results-l1-n671.jsonl")
        ),
        "what-predicts-verification": figures_verify.build(_rows("what-predicts-verification")),
        "verdict-prediction": figures_verdict.build(_rows("verdict-prediction")),
        "verdict-reliability": figures_verdict_reliability.build(_rows("verdict-reliability")),
        "sequential-tuning": {
            **figures_sequential_tuning.build(_rows("sequential-tuning")),
            **figures_sequential_seeds.build(_rows("sequential-tuning", "seeds.jsonl")),
        },
        "why-neurons-rest": {
            "surface.svg": figures_depth.surface(resting, dip),
            **figures_why_rest.build(resting, dip),
            "push.svg": figures_why_rest_push.push(resting),
            "equal-rest.svg": figures_why_rest_equal.equal_rest(resting),
            "norm-pairs.svg": figures_why_rest_push.norm_pairs(resting),
            "position.svg": figures_why_rest_position.position(resting),
        },
    }
    return {
        f"{paper}/media/{name}": figure.render()
        for paper, figures in papers.items()
        for name, figure in figures.items()
    }


def generated() -> dict[str, str]:
    """Return every generated file's text by its path under papers/."""
    return build_all()


def main() -> int:
    """Write the figures, or compare them with the files. Return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a file differs.")
    args = parser.parse_args()
    stale = []
    for name, text in generated().items():
        path = PAPERS / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for name in stale:
        print(f"Stale figure: {name}. Run scripts/paper_figures.py.", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
