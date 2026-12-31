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
share the rest (``openinterpretability.planning.planner_models``). Otherwise, the planner
samples a candidate in proportion to ``weight ** (1 / temperature)``. Sampling,
rather than taking the best candidate, keeps independent agents from piling onto
the same neuron. The seed is reported so any choice can be reproduced.

A unit on the priority list (``priorities/``, :mod:`openinterpretability.planning.priorities`) comes
before all of this: while one is free, every draw takes it.
"""

from __future__ import annotations

import json
import random
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.core.licenses import ModelLicense
from openinterpretability.core.paths import (  # noqa: F401 - the pyproject paths are re-exported
    CLONE_PYPROJECT,
    DEFAULT_PYPROJECT,
    DEFAULT_WIKI_DIR,
    PACKAGED_PYPROJECT,
)
from openinterpretability.core.schemas import UNCONFIRMED
from openinterpretability.planning.planner_claims import ForkClaim, claimed, open_pr_claims  # noqa: F401 - re-exported
from openinterpretability.planning.planner_helpers import (
    _audit_options as _audit_options,
)
from openinterpretability.planning.planner_helpers import (
    _Commands as _Commands,  # noqa: F401 - re-exported
)
from openinterpretability.planning.planner_helpers import (
    _commands as _commands,
)
from openinterpretability.planning.planner_helpers import (
    _decay as _decay,
)
from openinterpretability.planning.planner_helpers import (
    _default_on as _default_on,
)
from openinterpretability.planning.planner_helpers import (
    _explore as _explore,
)
from openinterpretability.planning.planner_helpers import _follow_up
from openinterpretability.planning.planner_helpers import (
    _model_pool as _model_pool,
)
from openinterpretability.planning.planner_helpers import (
    _opposite_pole as _opposite_pole,
)
from openinterpretability.planning.planner_helpers import (
    _rescan as _rescan,
)
from openinterpretability.planning.planner_helpers import (
    _review_kinds as _review_kinds,
)
from openinterpretability.planning.planner_models import (
    DEFAULT_COVERAGE_TARGET,
    DEFAULT_OTHERS_SHARE,
    ModelCoverage,
    explore_weights,
    focus_model,
    model_coverage,
)
from openinterpretability.planning.planner_states import NeuronState, dead, load_states, stopped  # noqa: F401 - re-exported

# Expected information value per experiment kind, before decay.
# Probability of an explore draw (a random new unit) instead of a follow-up.
DEFAULT_EPSILON = 0.7
BASE_WEIGHTS = {
    "confirm": 3.5,  # UNCONFIRMED: one more passing probe set makes it VERIFIED (#10730)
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
    "confirm": ["interpretability-illusions-review"],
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
    locked: bool = False  # the draw holds its unit's lock (planner_claims.lock_unclaimed, #8703)
    prompt: str | None = None  # the clean prompt of a circuit draw's task (#4488)


def claim_key(slug: str) -> str:
    """Branch-safe form of a neuron slug.

    PR branches and titles should contain it.

    Args:
        slug: The unit slug to convert.

    Returns:
        ``slug`` with each ``/`` replaced by ``-``.

    Examples:
        >>> claim_key("gpt2/L3/N12-positive")
        'gpt2-L3-N12-positive'
    """
    return slug.replace("/", "-")


def _table(path: Path) -> dict | None:
    """``[tool.openinterpretability]`` of ``path``, or None if the file or the table is missing.

    Args:
        path: The ``pyproject.toml`` file to read.
    """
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

    Args:
        pyproject: Path to ``pyproject.toml``.
    """
    if pyproject != DEFAULT_PYPROJECT:
        return _table(pyproject) or {}
    for path in (DEFAULT_PYPROJECT, PACKAGED_PYPROJECT, CLONE_PYPROJECT):
        if (found := _table(path)) is not None:
            return found
    return {}


def configured_models(pyproject: Path = Path("pyproject.toml")) -> tuple[str, ...]:
    r"""Models the planner explores: ``[tool.openinterpretability] models`` (empty if unset).

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Configured model names in order, or an empty tuple when unset.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text('[tool.openinterpretability]\nmodels = ["toy/a", "toy/b"]\n')
        >>> configured_models(p)
        ('toy/a', 'toy/b')
    """
    return tuple(_config(pyproject).get("models", ()))


def signed_models(pyproject: Path = Path("pyproject.toml")) -> tuple[str, ...]:
    r"""Models whose records must be signed: ``[tool.openinterpretability] signed_models``.

    CI never runs them (too large for its runners), so a record of one counts only with a
    signature that verifies. The planner doesn't explore them.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Model names that require verified signatures, or an empty tuple when unset.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text('[tool.openinterpretability]\nsigned_models = ["big/lm"]\n')
        >>> signed_models(p)
        ('big/lm',)
    """
    return tuple(_config(pyproject).get("signed_models", ()))


def configured_windows(pyproject: Path = Path("pyproject.toml")) -> dict[str, int]:
    r"""Return ``[tool.openinterpretability.window_tokens]``, the scan window of some models.

    These are the models whose context is shorter than the corpus's documents. GPT-2
    reads 1,024 positions.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Scan window sizes in tokens, keyed by model name.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text('[tool.openinterpretability.window_tokens]\ngpt2 = 1024\n')
        >>> configured_windows(p)
        {'gpt2': 1024}
    """
    return dict(_config(pyproject).get("window_tokens", {}))


def configured_licenses(pyproject: Path = Path("pyproject.toml")) -> dict[str, ModelLicense]:
    r"""Return ``[tool.openinterpretability.licenses]``, the terms of each model (empty if unset).

    A malformed entry raises a validation error, so a typo cannot hide a term.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Validated :class:`ModelLicense` entries, keyed by model name.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text(
        ...     '[tool.openinterpretability.licenses."toy/m"]\n'
        ...     'license = "mit"\nurl = "https://example.org/L"\n'
        ...     'gated = false\npublishing_allowed = true\n'
        ... )
        >>> configured_licenses(p)["toy/m"].license
        'mit'
    """
    licenses = _config(pyproject).get("licenses", {})
    return {model: ModelLicense(**terms) for model, terms in licenses.items()}


def coverage_target(pyproject: Path = Path("pyproject.toml")) -> float:
    r"""Return ``[tool.openinterpretability] coverage_target``, or the default.

    A model's verified share must pass it before most explore draws move to the next model.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Verified-neuron share threshold from 0 to 1.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text("[tool.openinterpretability]\ncoverage_target = 0.5\n")
        >>> coverage_target(p)
        0.5
    """
    return float(_config(pyproject).get("coverage_target", DEFAULT_COVERAGE_TARGET))


def others_share(pyproject: Path = Path("pyproject.toml")) -> float:
    r"""Return ``[tool.openinterpretability] others_share``, or the default.

    It is the share of explore draws for the models that are not the focus.

    Args:
        pyproject: Path to ``pyproject.toml``.

    Returns:
        Share of explore draws allocated to non-focus models.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text("[tool.openinterpretability]\nothers_share = 0.25\n")
        >>> others_share(p)
        0.25
    """
    return float(_config(pyproject).get("others_share", DEFAULT_OTHERS_SHARE))


def candidates_for(state: NeuronState, slugs: set[str], claims: Sequence[str], now: datetime):
    """The follow-up candidates for one studied unit, weighted.

    Args:
        state: The studied unit's state.
        slugs: Slugs of all studied units, used to skip studied opposite poles.
        claims: Slugs or claim keys from open pull requests.
        now: Reference timestamp for recency decay.

    Yields:
        Weighted follow-up :class:`Candidate` objects for ``state``.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> t = datetime(2026, 1, 1, tzinfo=UTC)
        >>> ident = NeuronIdentifier(model_name="toy/m", layer=0, neuron_idx=1, pole="positive")
        >>> sub = SimpleNamespace(identifier=ident, provenance=None, submitting_agent_model="p")
        >>> rec = SimpleNamespace(submission=sub, scanned_on_builtin_sample=True)
        >>> st = NeuronState(ident.slug, rec, Path("wiki/a.json"), experiments=1, last=t)
        >>> [c.kind for c in candidates_for(st, {ident.slug}, (), t)]
        ['rescan', 'opposite_pole']
    """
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


Kind = tuple[str, str, list[str], str | None]  # kind, why, commands, slug (if another unit's)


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
        """The plan as indented JSON.

        Returns:
            Two-space indented JSON string representing this plan.

        Examples:
            >>> cand = Candidate("explore", "toy/m", 0.0, "random", ["cmd"])
            >>> plan = Plan(seed=7, choice=cand, explored=True, candidates=[])
            >>> json.loads(plan.to_json())["seed"]
            7
        """
        return json.dumps(asdict(self), indent=2)


def _coverage(pool, states: dict[str, NeuronState], claims, wiki_dir: Path) -> dict:
    """Each model's coverage (:func:`model_coverage`) from the units' states.

    A pole whose standing is UNCONFIRMED counts as covered, not verified (#10730).

    Args:
        pool: The configured models.
        states: Each studied unit's state, by slug.
        claims: Texts and claim keys of open PRs and branches that count as covered.
        wiki_dir: The registry, which holds the dead and stopped poles.
    """
    records = (s.record for s in states.values())
    unconfirmed = {slug for slug, s in states.items() if s.status == UNCONFIRMED}
    return model_coverage(
        pool, records, claims, dead(wiki_dir), stopped(wiki_dir), unconfirmed=unconfirmed
    )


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
    runnable=None,
) -> Plan:
    """Draw the next experiment.

    Explore draws use ``models`` if given, else the models configured in the
    ``pyproject.toml`` next to ``wiki_dir``, else the registry's, else ``DEFAULT_MODELS``.
    A draw from the priority list takes its unit's ``lock`` when one is given (#8703).

    Args:
        wiki_dir: Path to the registry archive folder.
        seed: Random seed for reproducible draws, or None for a random seed.
        epsilon: Probability of drawing a new unit instead of a follow-up.
        temperature: Sampling temperature applied to candidate weights.
        models: Explicit model pool for explore draws.
        claims: Slugs or claim keys from open pull requests.
        now: Reference timestamp for recency decay, or None for UTC now.
        lock: Callable taking a claim key to lock a priority unit, or None.
        runnable: Callable telling if the caller can run a candidate, or None when it can
            run each one. A follow-up that it refuses is passed over, before any lock (#16315).

    Returns:
        The drawn :class:`Plan`, with its chosen candidate and model coverage.

    Examples:
        >>> plan = plan_next(getfixture("tmp_path") / "wiki", seed=0, models=("toy/model",))
        >>> (plan.seed, plan.explored, plan.choice.kind, plan.choice.model)
        (0, True, 'explore', 'toy/model')
    """
    seed = random.SystemRandom().getrandbits(32) if seed is None else seed
    rng = random.Random(seed)
    now = now or datetime.now(UTC)
    from openinterpretability.planning.planner_states import studied

    states = load_states(wiki_dir)
    slugs = studied(states, wiki_dir)  # a stopped unit is studied too (#7454)
    root = Path(wiki_dir).parent
    pyproject = root / DEFAULT_PYPROJECT
    pool = _model_pool(models, pyproject, states)
    # Imported here: these modules build their candidates from this module's weights.
    from openinterpretability.planning.planner_circuits import circuit_candidates
    from openinterpretability.planning.planner_explanations import explanation_candidates
    from openinterpretability.planning.planner_sisters import sister_candidates
    from openinterpretability.planning.planner_superpositions import superposition_candidates
    from openinterpretability.planning.priorities import first_unit

    sisters = sister_candidates(states, claims, now, pool, root, seed)
    extra = [*sisters, *superposition_candidates(states, claims, root)]
    extra += explanation_candidates(states, claims, root, pool, seed)  # issue #3744
    extra += circuit_candidates(claims, root)  # issue #4286
    candidates = sorted(
        [*(c for s in states.values() for c in candidates_for(s, slugs, claims, now)), *extra],
        key=lambda c: -c.weight,
    )
    coverage = _coverage(pool, states, claims, wiki_dir)
    target = coverage_target(pyproject)
    explore = explore_weights(coverage, target, others_share(pyproject))
    focus = focus_model(coverage.values(), target)
    if first := first_unit(wiki_dir, states, slugs, claims, now, models, lock, runnable):
        return Plan(seed, first, False, candidates, explore, coverage, focus)
    choice = None
    if candidates and rng.random() >= epsilon:  # pragma: no mutate, equivalent: P(tie) = 0
        choice = _follow_up(rng, candidates, temperature, runnable)
    if explored := choice is None:
        choice = _explore(rng, pool, explore, pyproject, focus, slugs | set(claims))
    return Plan(seed, choice, explored, candidates, explore, coverage, focus)
