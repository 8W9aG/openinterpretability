"""Copies that have to exist agree with their source.

Each concept is defined once in code. Sometimes a second copy can't import it: docs
quote numbers, or a template or workflow types a list again. Then a test here pins the
copy to the source. See .claude/skills/single-source-of-truth/.
"""

import importlib.util
import re
from pathlib import Path
from typing import get_args

import pytest

from openinterpretability.agents.jev import (
    CHANGE_THRESHOLD,
    CLAIM_THRESHOLD,
    SIMULATION_THRESHOLD,
)
from openinterpretability.agents.reviewer import ProbeSet
from openinterpretability.agents.token_check import SKIPPED
from openinterpretability.builder.figures.statuses import (
    MAP_STATUSES,
    STATUS_BADGE,
    STATUS_FILL,
    STOPPED,
)
from openinterpretability.core.analysis.rivals import MAX_RIVALS
from openinterpretability.core.records.answer_records import ANSWER_PROTOCOL_VERSION, AnswerPolicy
from openinterpretability.core.runtime.self_check import MAX_DRAFTS, MAX_SELF_CHECKS, MIN_DRAFTS
from openinterpretability.core.schemas import (
    ACTIVATION_THRESHOLD,
    PROTOCOL_VERSION,
    UNCONFIRMED,
    ReviewPolicy,
    VerdictStatus,
)
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_TOKENS
from openinterpretability.harness.layer_cache import DEFAULT_GB
from openinterpretability.planning.planner import BASE_WEIGHTS, DEFAULT_EPSILON, configured_windows
from openinterpretability.reproduction.reproduce import Tolerance
from openinterpretability.sessions.mock_review import MAX_MOCK_REVIEW_ROUNDS, MOCK_REVIEWER_MODEL

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = (ROOT / "docs/PROTOCOL.md").read_text()
POLICY = ReviewPolicy()

_SPEC = importlib.util.spec_from_file_location(
    "check_line_limit", ROOT / "scripts" / "check_line_limit.py"
)
check_line_limit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_line_limit)


def test_site_statuses_are_the_verdicts_plus_contested_and_stopped():
    assert set(MAP_STATUSES) == set(get_args(VerdictStatus)) | {
        "CONTESTED", UNCONFIRMED, STOPPED
    }  # fmt: skip
    assert MAP_STATUSES[-1] == STOPPED  # any verdict in a cell wins over a stopped scan
    assert tuple(STATUS_FILL) == tuple(STATUS_BADGE) == MAP_STATUSES


def test_protocol_title_names_the_current_version():
    assert PROTOCOL.splitlines()[0] == f"# Audit protocol (v{PROTOCOL_VERSION})"


def _gate_default(gate: str) -> str:
    row = re.search(rf"^\| `{gate}` \| ([^|]+) \|", PROTOCOL, re.M)
    assert row, f"no row for {gate} in the PROTOCOL.md §4 gate table"
    return row.group(1).strip()


@pytest.mark.parametrize(
    ("gate", "quoted"),
    [
        ("enough_hard_negatives", f"≥ {POLICY.min_hard_negatives} clusters"),
        ("enough_holdouts", f"≥ {POLICY.min_holdouts} clusters"),
        ("specificity", f"≥ {POLICY.min_specificity:.2f}"),
        ("sensitivity", f"≥ {POLICY.min_sensitivity:.2f}"),
        ("counterfactual_reproduction", f"≥ {POLICY.min_counterfactual_reproduction:.2f} of pairs"),
        ("not_default_on", f"active share < {POLICY.max_active_share:.2f}"),
    ],
)
def test_protocol_gate_table_quotes_the_policy_defaults(gate, quoted):
    assert _gate_default(gate) == quoted


def test_protocol_prose_quotes_the_policy_defaults():
    quotes = [
        f"`activation_threshold × scale` (default {POLICY.activation_threshold:g})",
        f"max({POLICY.delta_abs_tolerance:.2f}, {POLICY.delta_rel_tolerance:.2f} × |predicted|)",
        f"balanced accuracy is below **{POLICY.reject_below_balanced_accuracy:.2f}**",
        f"up to {POLICY.joint_ablation_partners} partners (lift lower bound "
        f"≥ {POLICY.min_partner_lift:g} on ≥ {POLICY.min_partner_coactive} co-active tokens, "
        f"or |ρ| ≥ {POLICY.min_partner_correlation:g})",
        f"(defaults {Tolerance.atol:g} and {Tolerance.rtol:g})",
    ]
    for quote in quotes:
        assert quote in PROTOCOL, f"PROTOCOL.md no longer quotes: {quote}"


def test_registry_paths_come_from_core_paths():
    """The wiki directory's default and layout are written in core/paths.py only."""
    retyped = re.compile(r'Path\("wiki"\)|default="wiki"|/ "experiments"|/ "draws"')
    hits = [
        f"{path.relative_to(ROOT)}:{n}"
        for path in sorted((ROOT / "openinterpretability").rglob("*.py"))
        if path.name != "paths.py"
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if retyped.search(line)
    ]
    assert not hits, f"use openinterpretability.core.paths instead: {hits}"


def _probe_bounds() -> tuple[int, int]:
    limits = {type(m).__name__: m for m in ProbeSet.model_fields["probes"].metadata}
    return limits["MinLen"].min_length, limits["MaxLen"].max_length


def _quotes() -> list[tuple[str, str]]:
    """(file, text) pairs: numbers the docs, skills and agents quote from code."""
    lo, hi = _probe_bounds()
    answer_policy = AnswerPolicy()
    gpt2 = configured_windows(ROOT / "pyproject.toml")["openai-community/gpt2"]
    skills = ".claude/skills"
    return [
        (
            "docs/PROTOCOL.md",
            f"less than {answer_policy.min_all_cut:g} nat (`min_all_cut`, rule 1.2",
        ),
        (
            "docs/PROTOCOL.md",
            f"`route_cut` ≥ {answer_policy.min_route_cut:g} nats (`min_route_cut`)",
        ),
        (
            f"{skills}/explain/SKILL.md",
            f"(`all_cut` < {answer_policy.min_all_cut:g} nat), rule 1.2 "
            "uses the `route_cut` fallback baseline",
        ),
        ("docs/PROTOCOL.md", f"\n| {ANSWER_PROTOCOL_VERSION} | A new gate, `separation`"),
        ("docs/PROTOCOL.md", f"| `separation` | > {answer_policy.min_separation:g} nats |"),
        ("docs/experiments.md", f"capped at {DEFAULT_GB:g} GB"),
        ("docs/experiments.md", f"up to {DEFAULT_SAMPLE_TOKENS:,} tokens"),
        ("docs/development.md", f"the {check_line_limit.MAX_LINES}-line limit"),
        ("docs/development.md", f"a {check_line_limit.MAX_LINES}-line limit"),
        ("docs/experiments.md", f"fit only the first {gpt2} positions"),
        (
            "docs/experiments.md",
            f"{gpt2}-token windows (`[tool.openinterpretability.window_tokens]`)",
        ),
        ("docs/PROTOCOL.md", f"writes {lo}–{hi} probes"),
        (".claude/agents/neuron-reviewer.md", f"writes {lo}–{hi} probes"),
        (".claude/agents/neuron-reviewer.md", f"the prompt asks for ({lo}–{hi})"),
        (
            ".claude/agents/neuron-proposer.md",
            f"up to {MAX_SELF_CHECKS} `{{text, predicted_active}}` items",
        ),
        (
            ".claude/agents/neuron-proposer.md",
            f"Draft {MIN_DRAFTS}–{MAX_DRAFTS} distinct candidate hypotheses",
        ),
        (
            ".claude/agents/neuron-proposer.md",
            f"up to {MAX_RIVALS} other drafts' `explanation` strings",
        ),
        (
            ".claude/agents/neuron-proposer.md",
            f"from a mock reviewer (`model: {MOCK_REVIEWER_MODEL}`, "
            f"at most {MAX_MOCK_REVIEW_ROUNDS} rounds",
        ),
        (
            f"{skills}/choose-next-experiment/SKILL.md",
            f"Start `neuron-reviewer` with `model: {MOCK_REVIEWER_MODEL}`",
        ),
        (
            f"{skills}/choose-next-experiment/SKILL.md",
            f"Run at most {MAX_MOCK_REVIEW_ROUNDS} mock-review rounds",
        ),
        (f"{skills}/choose-next-experiment/SKILL.md", f"ε (default {DEFAULT_EPSILON:g})"),
        (f"{skills}/choose-next-experiment/SKILL.md", f"`{SKIPPED}`"),
        (
            f"{skills}/explanation-simulation-scoring/SKILL.md",
            f"`{ACTIVATION_THRESHOLD:g} × max_activation`",
        ),
        (f"{skills}/native-neuron-audit/SKILL.md", f"scanned in {gpt2}-token windows"),
        (
            "docs/analyses/draft-simulator.md",
            f"`SIMULATION_THRESHOLD = {SIMULATION_THRESHOLD:g}`",
        ),
        (
            "docs/analyses/disagreement-ranking.md",
            f"`CLAIM_THRESHOLD = {CLAIM_THRESHOLD:g}`",
        ),
        (
            "docs/analyses/disagreement-ranking.md",
            f"`CHANGE_THRESHOLD = {CHANGE_THRESHOLD:g}`",
        ),
    ]


@pytest.mark.parametrize(("path", "quote"), _quotes())
def test_docs_quote_the_code(path, quote):
    assert quote in (ROOT / path).read_text(), f"{path} no longer quotes: {quote}"


def test_next_experiment_skill_quotes_the_base_weights():
    """choose-next-experiment lists BASE_WEIGHTS as `kind` w > `kind` = `kind` w > …."""
    skill = (ROOT / ".claude/skills/choose-next-experiment/SKILL.md").read_text()
    line = next(x for x in skill.splitlines() if x.startswith("- **Base weights**"))
    quoted = {}
    for group in line.split(":", 1)[1].split(" > "):
        weight = float(re.findall(r"\d+\.\d+", group)[-1])
        quoted |= dict.fromkeys(re.findall(r"`(\w+)`", group), weight)
    assert quoted == BASE_WEIGHTS
