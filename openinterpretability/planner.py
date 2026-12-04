"""Choose the next experiment: randomised, exploration-balanced, herd-resistant.

Every neuron in the registry generates candidate follow-up experiments:

- Re-evaluate under the current protocol, or re-review independently.
- Revise, replicate or challenge.
- Audit the opposite pole, or try a new hypothesis after a rejection.
- Rescan a record that was scanned on the built-in sample.

A VERIFIED pole also offers its unstudied matches in other configured models
(``open-interpretability sisters``), audited with its explanation. Any match can be drawn, and any
pole of another model at random. But the pole's sister is drawn far more often than the
rest.

Each candidate gets a weight from its expected information value. The weight decays
with how often the neuron has been studied, with recent activity, and with open PRs
that already claim it. Weights are never zero: repeating an experiment is allowed, and
a null result is data.

With probability ``epsilon``, the planner explores instead. It picks a uniformly random
new neuron, the only selection that supports unbiased registry statistics. The model
comes from the configured list (``[tool.openinterpretability] models`` in ``pyproject.toml``).
The smallest model below its coverage target gets most of these draws, and the others
share the rest (``openinterpretability.planner_models``). Otherwise, the planner
samples a candidate in proportion to ``weight ** (1 / temperature)``. Sampling,
rather than taking the best candidate, keeps independent agents from piling onto
the same neuron. The seed is reported so any choice can be reproduced.

A unit on the priority list (``priorities/``, :mod:`openinterpretability.priorities`) comes
before all of this: while one is free, every draw takes it.
"""

from __future__ import annotations

import json
import math
import random
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from openinterpretability.core.licenses import ModelLicense
from openinterpretability.core.paths import (  # noqa: F401 - the pyproject paths are re-exported
    CLONE_PYPROJECT,
    DEFAULT_PYPROJECT,
    DEFAULT_WIKI_DIR,
    PACKAGED_PYPROJECT,
)
from openinterpretability.core.schemas import (
    PROTOCOL_VERSION,
    AuditRecord,
    ReviewPolicy,
    scan_active_share,
)
from openinterpretability.planner_claims import ForkClaim, claimed, open_pr_claims  # noqa: F401 - re-exported
from openinterpretability.planner_models import (
    DEFAULT_COVERAGE_TARGET,
    DEFAULT_OTHERS_SHARE,
    ModelCoverage,
    explore_weights,
    focus_model,
    model_coverage,
)
from openinterpretability.planner_states import NeuronState, dead, load_states, stopped  # noqa: F401 - re-exported

# Expected information value per experiment kind, before decay.
# Probability of an explore draw (a random new unit) instead of a follow-up.
DEFAULT_EPSILON = 0.7
BASE_WEIGHTS = {
    "reevaluate": 3.0,  # verdict predates the current protocol; cheap, no LLM calls
    "independent_review": 2.5,  # proposer reviewed its own hypothesis
    "revise": 2.0,  # NEEDS_REVISION: failed gates say exactly what to fix
    "rescan": 2.0,  # scanned on the built-in sample: its max activation means little
    "resolve": 2.2,  # CONTESTED: one more independent review breaks the even split (#3212)
    "replicate": 1.2,  # VERIFIED by one reviewer model, or never by an independent one
    "opposite_pole": 1.0,  # the other half of a studied neuron
    "new_hypothesis": 0.8,  # REJECTED: the null result stands; try another idea
    "challenge": 0.6,  # VERIFIED and replicated: hunt for counterexamples
    "sister": 10.0,  # a ready hypothesis on its likeliest carrier (others: LINK_WEIGHT)
}
SKILLS = {
    "explore": ["native-neuron-audit", "neuron-family-triage", "vocab-projection-lookahead"],
    "reevaluate": [],
    "independent_review": ["interpretability-illusions-review"],
    "revise": ["native-neuron-audit", "explanation-simulation-scoring"],
    "rescan": ["native-neuron-audit", "neuron-family-triage"],
    "replicate": ["interpretability-illusions-review"],
    "resolve": ["interpretability-illusions-review"],
    "opposite_pole": ["native-neuron-audit", "vocab-projection-lookahead"],
    "new_hypothesis": ["native-neuron-audit", "neuron-steering-tests"],
    "challenge": ["interpretability-illusions-review", "neuron-steering-tests"],
    "sister": ["native-neuron-audit", "interpretability-illusions-review"],
    "superposition": ["native-neuron-audit", "interpretability-illusions-review"],
    "explanation": [],  # explain, narrate and record one answer (planner_explanations.py)
    "circuit": ["activation-patching-practice", "interpretability-illusions-review"],
}
DEFAULT_MODELS = ("Qwen/Qwen2.5-0.5B",)


@dataclass(frozen=True)
class Candidate:
    """One experiment the planner can draw, with its weight and the commands to run it."""

    kind: str
    model: str
    weight: float
    rationale: str
    commands: list[str]
    slug: str | None = None
    skills: list[str] = field(default_factory=list)
    layer: int | None = None
    record: str | None = None  # the record a follow-up builds on
    audit: str | None = None  # `open-interpretability audit` options, for kinds that scan
    locked: bool = False  # the draw holds its unit's lock (planner_claims.take_lock, #8703)


def claim_key(slug: str) -> str:
    """Branch-safe form of a neuron slug; PR branches and titles should contain it."""
    return slug.replace("/", "-")


def _table(path: Path) -> dict | None:
    """``[tool.openinterpretability]`` of ``path``, or None if the file or the table is missing."""
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh).get("tool", {}).get("openinterpretability")
    except (OSError, tomllib.TOMLDecodeError):
        return None


def _config(pyproject: Path) -> dict:
    """The project's settings, ``[tool.openinterpretability]``.

    A path other than the default is read as it is. For the default, the working directory's
    ``pyproject.toml`` counts only when it has the table. Otherwise the copy that an install
    holds is read, else the clone's beside the package (#3693).
    """
    if pyproject != DEFAULT_PYPROJECT:
        return _table(pyproject) or {}
    for path in (DEFAULT_PYPROJECT, PACKAGED_PYPROJECT, CLONE_PYPROJECT):
        if (found := _table(path)) is not None:
            return found
    return {}


def configured_models(pyproject: Path = Path("pyproject.toml")) -> tuple[str, ...]:
    """Models the planner explores: ``[tool.openinterpretability] models`` (empty if unset)."""
    return tuple(_config(pyproject).get("models", ()))


def signed_models(pyproject: Path = Path("pyproject.toml")) -> tuple[str, ...]:
    """Models whose records must be signed: ``[tool.openinterpretability] signed_models``.

    CI never runs them (too large for its runners), so a record of one counts only with a
    signature that verifies. The planner doesn't explore them.
    """
    return tuple(_config(pyproject).get("signed_models", ()))


def configured_windows(pyproject: Path = Path("pyproject.toml")) -> dict[str, int]:
    """Return ``[tool.openinterpretability.window_tokens]``, the scan window of some models.

    These are the models whose context is shorter than the corpus's documents. GPT-2
    reads 1,024 positions.
    """
    return dict(_config(pyproject).get("window_tokens", {}))


def configured_reproduce_floors(pyproject: Path = Path("pyproject.toml")) -> dict[str, float]:
    """Return ``[tool.openinterpretability.reproduce_floor]``: each model's absolute floor.

    ``reproduce`` adds the floor, in activation units, to the tolerance of a neuron pole
    of that model. It is the model's float32 move between machines, and it is set from
    measurements (``docs/analyses/neuron-float32-floor.md``).
    """
    return {model: float(v) for model, v in _config(pyproject).get("reproduce_floor", {}).items()}


def configured_licenses(pyproject: Path = Path("pyproject.toml")) -> dict[str, ModelLicense]:
    """Return ``[tool.openinterpretability.licenses]``, the terms of each model (empty if unset).

    A malformed entry raises a validation error, so a typo cannot hide a term.
    """
    licenses = _config(pyproject).get("licenses", {})
    return {model: ModelLicense(**terms) for model, terms in licenses.items()}


def coverage_target(pyproject: Path = Path("pyproject.toml")) -> float:
    """Return ``[tool.openinterpretability] coverage_target``, or the default.

    A model's verified share must pass it before most explore draws move to the next model.
    """
    return float(_config(pyproject).get("coverage_target", DEFAULT_COVERAGE_TARGET))


def others_share(pyproject: Path = Path("pyproject.toml")) -> float:
    """Return ``[tool.openinterpretability] others_share``, or the default.

    It is the share of explore draws for the models that are not the focus.
    """
    return float(_config(pyproject).get("others_share", DEFAULT_OTHERS_SHARE))


def _decay(state: NeuronState, claims: Sequence[str], now: datetime) -> tuple[float, list[str]]:
    factor, notes = 1.0 / math.sqrt(state.experiments), []
    if state.experiments > 1:
        notes.append(f"{state.experiments} experiments so far")
    age = now - state.last
    if age < timedelta(hours=6):
        factor *= 0.2
        notes.append("studied in the last 6h")
    elif age < timedelta(hours=24):
        factor *= 0.5
        notes.append("studied in the last 24h")
    key = claim_key(state.slug)
    if claimed(key, claims) or claimed(state.slug, claims):
        factor *= 0.05
        notes.append("an open PR already claims it")
    return factor, notes


def candidates_for(state: NeuronState, slugs: set[str], claims: Sequence[str], now: datetime):
    """The follow-up candidates for one studied unit, weighted."""
    record = state.record
    ident = record.submission.identifier
    commands = _commands(state)
    if record.scanned_on_builtin_sample:
        # Every review kind would inherit a 552-token scan, and so would its default-on
        # gate: rescan on the real corpus instead.
        kinds = _rescan(commands)
    else:
        kinds = _review_kinds(state, commands)
        if _default_on(record):
            # A single default-on pole can't be audited as a detector: a new audit stops at the
            # scan, and a review fails the gate. Re-evaluating can still correct an old verdict.
            kinds = [k for k in kinds if k[0] == "reevaluate"]
    kinds += _opposite_pole(state, slugs, commands)

    factor, notes = _decay(state, claims, now)
    # The unit's own follow-ups say why it has no revise, for `next --top` (#8947).
    own = [state.exhausted] if state.exhausted else []
    for kind, why, commands, slug in kinds:
        yield Candidate(
            kind=kind,
            model=ident.model_name,
            weight=BASE_WEIGHTS[kind] * factor,
            rationale="; ".join([why, *notes, *([] if slug else own)]),
            commands=commands,
            slug=slug or ident.slug,
            skills=SKILLS[kind],
            layer=ident.layer,
            record=state.record_path.as_posix(),
            audit=_audit_options(commands),
        )


def _default_on(record: AuditRecord) -> bool:
    """Return whether the record shows a default-on unit, by its gate or by its histogram.

    Records from before protocol 0.8 have no ``not_default_on`` gate, so the histogram is
    read as ``check_default_on`` reads it, with the current policy.
    """
    metrics = record.verdict.metrics
    if metrics and metrics.gates.get("not_default_on") is False:
        return True
    policy = ReviewPolicy()
    share = scan_active_share(record.submission, policy)
    return share is not None and share >= policy.max_active_share


def _audit_options(commands: list[str]) -> str | None:
    """The options of the audit command among ``commands``, without --supersedes.

    The audit command is the one that starts with ``open-interpretability audit``.
    """
    for command in commands:
        if command.startswith("open-interpretability audit "):
            return command.removeprefix("open-interpretability audit ").split(" --supersedes ")[0]
    return None


@dataclass(frozen=True)
class _Commands:
    """The commands a follow-up on one record runs."""

    path: str
    target: str  # --model, --layer and the unit, as the record was scanned
    review: str
    revise: list[str]  # the new scan, then the submit that supersedes the record


def _commands(state: NeuronState) -> _Commands:
    record, path = state.record, state.record_path.as_posix()
    ident = record.submission.identifier
    setup: list[str] = []  # what the rescan needs written before its audit
    where = f"--model {ident.model_name} --layer {ident.layer}"
    if ident.kind == "attn_head":
        target = f"{where} --head {ident.head_idx}"
    elif ident.kind == "dictionary_feature":
        target = f"{where} --dictionary {ident.dictionary} --feature {ident.feature_idx}"
    elif ident.kind == "superposition":
        from openinterpretability.planner_superpositions import SHOW_COMMAND, definition_file

        definition = definition_file(ident.slug)
        setup = [
            f"{SHOW_COMMAND} {ident.superposition_id} --model {ident.model_name} --out {definition}"
        ]
        target = f"--superposition {definition}"  # implies the model and the layer
    else:
        target = f"{where} --neuron {ident.neuron_idx}"
    provenance = record.submission.provenance
    if provenance and provenance.snippet_tokens:  # rescan as the record was scanned
        target += f" --window-tokens {provenance.snippet_tokens}"
    review = (
        f"open-interpretability verify --audit-file {path} --corpus <scan corpus> "
        f"--agent-model <model other than {record.submission.submitting_agent_model}>"
    )
    pole = f" --pole {ident.pole}" if ident.pole else ""
    revise = [*setup, f"open-interpretability audit {target}{pole} --supersedes {path}"]
    return _Commands(path, target, review, revise)


Kind = tuple[str, str, list[str], str | None]  # kind, why, commands, slug (if another unit's)


def _review_kinds(state: NeuronState, c: _Commands) -> list[Kind]:
    """Follow-ups on the record's own verdict: re-evaluate, review, revise or replicate.

    An exhausted unit (``NeuronState.exhausted``) gets no follow-up that writes a new
    hypothesis, ``revise`` or ``new_hypothesis`` (#8947). Its other follow-ups stay.
    """
    record, verdict = state.record, state.record.verdict
    kinds: list[Kind] = []
    if verdict.policy is None or verdict.policy.protocol_version != PROTOCOL_VERSION:
        reevaluate = [f"open-interpretability reevaluate --record {c.path}"]
        kinds.append(("reevaluate", "verdict predates the current protocol", reevaluate, None))
    # Not the gate: it passes self-reviews unless the policy requires independence.
    if record.self_reviewed:
        kinds.append(
            ("independent_review", "the proposer reviewed its own hypothesis", [c.review], None)
        )
    gates = verdict.metrics.gates if verdict.metrics else {}
    failed = [g for g, ok in gates.items() if not ok]
    resubmit = [
        *c.revise,
        "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>",
    ]
    new: Kind | None = None  # a follow-up that writes a new hypothesis
    if state.contested_hypothesis:  # a newer hypothesis failed after a VERIFIED one (#4654)
        new = ("revise", "contested; submit one that addresses both", resubmit, None)
    elif state.contested:
        why = "its reviews split evenly between VERIFIED and not; one more settles it"
        kinds.append(("resolve", why, [c.review], None))
    elif verdict.status == "NEEDS_REVISION":
        new = ("revise", f"failed gates: {', '.join(failed) or 'unknown'}", resubmit, None)
    elif verdict.status == "REJECTED":
        why = "rejected; the null result stands, so try another idea"
        new = ("new_hypothesis", why, resubmit, None)
    elif len(state.reviewers) < 2:
        kinds.append(("replicate", "verified by only one reviewer model", [c.review], None))
    elif not state.independent_reviews:
        kinds.append(("replicate", "every review so far was a self-review", [c.review], None))
    else:
        why = "verified and replicated; look for counterexamples"
        kinds.append(("challenge", why, [c.review], None))
    if new is not None and not state.exhausted:
        kinds.append(new)
    return kinds


def _rescan(c: _Commands) -> list[Kind]:
    """Return a new audit on the scan corpus, to supersede a built-in-sample record.

    Re-evaluating or re-reviewing the record would reuse its scan.
    """
    why = "scanned on the 552-token built-in sample; rescan on the corpus"
    verify = "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>"
    return [("rescan", why, [*c.revise, verify], None)]


def _opposite_pole(state: NeuronState, slugs: set[str], c: _Commands) -> list[Kind]:
    ident = state.record.submission.identifier
    other = "negative" if ident.pole == "positive" else "positive"
    other_slug = ident.slug.rsplit("-", 1)[0] + f"-{other}"
    if not ident.pole or other_slug in slugs:  # heads and features have no poles
        return []
    audit = f"open-interpretability audit {c.target} --pole {other}"
    return [("opposite_pole", f"the {other} pole is unstudied", [audit], other_slug)]


@dataclass
class Plan:
    """The planner's choice, the candidates it drew from, and the seed that replays it."""

    seed: int
    choice: Candidate
    explored: bool
    candidates: list[Candidate]
    explore_models: dict[str, float] = field(default_factory=dict)
    coverage: dict[str, ModelCoverage] = field(default_factory=dict)
    focus: str | None = None  # the model that explore draws favour

    def to_json(self) -> str:
        """The plan as indented JSON."""
        return json.dumps(asdict(self), indent=2)


def plan_next(
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    *,
    seed: int | None = None,
    epsilon: float = DEFAULT_EPSILON,
    temperature: float = 1.0,
    models: Sequence[str] = (),
    claims: Sequence[str] = (),
    now: datetime | None = None,
    lock=None,
) -> Plan:
    """Draw the next experiment.

    Explore draws use ``models`` if given, else the models configured in the
    ``pyproject.toml`` next to ``wiki_dir``, else the registry's, else ``DEFAULT_MODELS``.
    A draw from the priority list takes its unit's ``lock`` when one is given (#8703).
    """
    seed = random.SystemRandom().getrandbits(32) if seed is None else seed
    rng = random.Random(seed)
    now = now or datetime.now(UTC)
    from openinterpretability.planner_states import studied

    states = load_states(wiki_dir)
    slugs = studied(states, wiki_dir)  # a stopped unit is studied too (#7454)
    root = Path(wiki_dir).parent
    pyproject = root / DEFAULT_PYPROJECT
    pool = _model_pool(models, pyproject, states)
    # Imported here: these modules build their candidates from this module's weights.
    from openinterpretability.planner_circuits import circuit_candidates
    from openinterpretability.planner_explanations import explanation_candidates
    from openinterpretability.planner_sisters import sister_candidates
    from openinterpretability.planner_superpositions import superposition_candidates
    from openinterpretability.priorities import first_unit

    sisters = sister_candidates(states, claims, now, pool, root, seed)
    extra = [*sisters, *superposition_candidates(states, claims, root)]
    extra += explanation_candidates(states, claims, root, pool, seed)  # issue #3744
    extra += circuit_candidates(claims, root)  # issue #4286
    candidates = sorted(
        [*(c for s in states.values() for c in candidates_for(s, slugs, claims, now)), *extra],
        key=lambda c: -c.weight,
    )
    records = (s.record for s in states.values())
    coverage = model_coverage(pool, records, claims, dead(wiki_dir), stopped(wiki_dir))
    target = coverage_target(pyproject)
    explore = explore_weights(coverage, target, others_share(pyproject))
    focus = focus_model(coverage.values(), target)
    if first := first_unit(wiki_dir, states, slugs, claims, now, models, lock):  # #8491
        return Plan(seed, first, False, candidates, explore, coverage, focus)
    if not candidates or rng.random() < epsilon:  # pragma: no mutate, equivalent: P(tie) = 0
        choice = _explore(rng, pool, explore, pyproject, focus, slugs | set(claims))
        return Plan(seed, choice, True, candidates, explore, coverage, focus)

    weights = [c.weight ** (1.0 / temperature) for c in candidates]
    choice = rng.choices(candidates, weights=weights)[0]  # one draw: k is 1 by default
    return Plan(seed, choice, False, candidates, explore, coverage, focus)


def _model_pool(models: Sequence[str], pyproject: Path, states) -> list[str]:
    """``models``, else the configured models, else the registry's, else the defaults."""
    return sorted(
        set(models)
        or set(configured_models(pyproject))
        or {s.record.submission.identifier.model_name for s in states.values()}
        or set(DEFAULT_MODELS)
    )


def _explore(
    rng: random.Random, pool: list[str], explore: dict, pyproject: Path, focus: str | None,
    taken: set[str] = frozenset(),
) -> Candidate:  # fmt: skip
    """A new unit of a model drawn by size and coverage: random, or weighted by effect."""
    from openinterpretability.planner_effects import effect_draw
    from openinterpretability.planner_heads import head_draw, neuron_draw

    model = rng.choices(pool, weights=[explore[m] for m in pool])[0]  # k is 1 by default
    audit_seed = rng.getrandbits(32)
    window = configured_windows(pyproject).get(model)
    if head := head_draw(model, audit_seed, pyproject, window):  # the unit kind, its own draw
        return head
    if weighted := effect_draw(rng, model, pyproject, taken, window):
        return weighted
    why = "the smallest model below its verified target" if model == focus else "coverage"
    return neuron_draw(model, audit_seed, window, explore[model] if len(pool) > 1 else None, why)
