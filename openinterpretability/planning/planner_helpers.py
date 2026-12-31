"""Private helpers for follow-up candidate generation and explore draws."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.core.schemas import (
    PROTOCOL_VERSION,
    UNCONFIRMED,
    AuditRecord,
    ReviewPolicy,
    scan_active_share,
)
from openinterpretability.planning.planner_claims import claimed
from openinterpretability.planning.planner_states import NeuronState

if TYPE_CHECKING:
    from openinterpretability.planning.planner import Candidate, Kind


def _decay(state: NeuronState, claims: Sequence[str], now: datetime) -> tuple[float, list[str]]:
    """Compute the weight decay factor and rationale notes for ``state``.

    Args:
        state: The unit's state from the registry.
        claims: Slugs or claim keys from open pull requests.
        now: Reference timestamp for recency decay.
    """
    from openinterpretability.planning import planner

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
    key = planner.claim_key(state.slug)
    if claimed(key, claims) or claimed(state.slug, claims):
        factor *= 0.05
        notes.append("an open PR already claims it")
    return factor, notes


def _default_on(record: AuditRecord) -> bool:
    """Return whether the record shows a default-on unit, by its gate or by its histogram.

    Records from before protocol 0.8 have no ``not_default_on`` gate, so the histogram is
    read as ``check_default_on`` reads it, with the current policy.

    Args:
        record: The audit record to inspect.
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

    Args:
        commands: Shell command strings for a candidate experiment.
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
    """Build the target flags and follow-up commands for ``state``.

    Args:
        state: The studied unit's state.
    """
    record, path = state.record, state.record_path.as_posix()
    ident = record.submission.identifier
    setup: list[str] = []  # what the rescan needs written before its audit
    where = f"--model {ident.model_name} --layer {ident.layer}"
    if ident.kind == "attn_head":
        target = f"{where} --head {ident.head_idx}"
    elif ident.kind == "dictionary_feature":
        target = f"{where} --dictionary {ident.dictionary} --feature {ident.feature_idx}"
    elif ident.kind == "superposition":
        from openinterpretability.planning.planner_superpositions import (
            SHOW_COMMAND,
            definition_file,
        )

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
    scan = f"open-interpretability audit {target}{pole}"
    submit = (
        "open-interpretability audit --evidence <evidence> --hypothesis <hypothesis> "
        f"--agent-model <proposer model> --supersedes {path}"
    )
    revise = [*setup, scan, submit]
    return _Commands(path, target, review, revise)


# Why an UNCONFIRMED unit draws a ``confirm`` follow-up (issue #10730).
CONFIRM_WHY = "one probe set passed; a confirmation review decides VERIFIED (#10730)"


def _review_kinds(state: NeuronState, c: _Commands) -> list[Kind]:
    """Follow-ups on the record's own verdict: re-evaluate, review, revise, confirm or replicate.

    An exhausted unit (``NeuronState.exhausted``) gets no follow-up that writes a new
    hypothesis, ``revise`` or ``new_hypothesis`` (#8947). Its other follow-ups stay. A
    record whose corpus cannot be rebuilt gets no review (#9285).

    Args:
        state: The studied unit's state.
        c: Prebuilt follow-up command templates for the record.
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
    elif state.status == UNCONFIRMED:
        kinds.append(("confirm", CONFIRM_WHY, [c.review], None))
    elif len(state.reviewers) < 2:
        kinds.append(("replicate", "verified by only one reviewer model", [c.review], None))
    elif not state.independent_reviews:
        kinds.append(("replicate", "every review so far was a self-review", [c.review], None))
    else:
        why = "verified and replicated; look for counterexamples"
        kinds.append(("challenge", why, [c.review], None))
    if new is not None and not state.exhausted:
        kinds.append(new)
    return _without_dead_reviews(state, kinds, c)


def _without_dead_reviews(state: NeuronState, kinds: list[Kind], c: _Commands) -> list[Kind]:
    """Drop the reviews from ``kinds`` if the record's corpus cannot be rebuilt (#9285).

    A review reads the record's own corpus, so it fails at once when a dataset commit is gone.

    Args:
        state: The studied unit's state.
        kinds: Follow-ups planned for the record.
        c: Prebuilt follow-up command templates for the record.

    Returns:
        ``kinds``, less each follow-up that runs ``c.review`` when the corpus is not rebuildable.
    """
    provenance = state.record.submission.provenance
    source = provenance.corpus_source if provenance else None
    if source is None or source.rebuildable():
        return kinds
    return [kind for kind in kinds if c.review not in kind[2]]


def _rescan(c: _Commands) -> list[Kind]:
    """Return a new audit on the scan corpus, to supersede a built-in-sample record.

    Re-evaluating or re-reviewing the record would reuse its scan.

    Args:
        c: Prebuilt follow-up command templates for the record.
    """
    why = "scanned on the 552-token built-in sample; rescan on the corpus"
    verify = "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>"
    return [("rescan", why, [*c.revise, verify], None)]


def _opposite_pole(state: NeuronState, slugs: set[str], c: _Commands) -> list[Kind]:
    """Return an audit candidate for the unstudied opposite pole, if any.

    Args:
        state: The studied unit's state.
        slugs: Slugs of all studied units.
        c: Prebuilt follow-up command templates for the unit.
    """
    ident = state.record.submission.identifier
    other = "negative" if ident.pole == "positive" else "positive"
    other_slug = ident.slug.rsplit("-", 1)[0] + f"-{other}"
    if not ident.pole or other_slug in slugs:  # heads and features have no poles
        return []
    audit = f"open-interpretability audit {c.target} --pole {other}"
    return [("opposite_pole", f"the {other} pole is unstudied", [audit], other_slug)]


def _model_pool(models: Sequence[str], pyproject: Path, states) -> list[str]:
    """``models``, else the configured models, else the registry's, else the defaults.

    Args:
        models: Explicit model names from the caller.
        pyproject: Path to ``pyproject.toml``.
        states: Loaded unit states from the registry.
    """
    from openinterpretability.planning import planner

    return sorted(
        set(models)
        or set(planner.configured_models(pyproject))
        or {s.record.submission.identifier.model_name for s in states.values()}
        or set(planner.DEFAULT_MODELS)
    )


def _explore(
    rng: random.Random, pool: list[str], explore: dict, pyproject: Path, focus: str | None,
    taken: set[str] = frozenset(),
) -> Candidate:  # fmt: skip
    """A new unit of a model drawn by size and coverage: random, weighted or steered.

    Args:
        rng: Random generator for the draw.
        pool: Candidate model names.
        explore: Sampling weight for each model in ``pool``.
        pyproject: Path to ``pyproject.toml``.
        focus: Model below its coverage target that explore draws favor, or None.
        taken: Unit slugs already studied or claimed.
    """
    from openinterpretability.planning import planner
    from openinterpretability.planning.planner_effects import effect_draw
    from openinterpretability.planning.planner_heads import head_draw, neuron_draw
    from openinterpretability.planning.planner_shares import share_draw
    from openinterpretability.planning.planner_steered import steered_draw

    model = rng.choices(pool, weights=[explore[m] for m in pool])[0]  # k is 1 by default
    audit_seed = rng.getrandbits(32)
    window = planner.configured_windows(pyproject).get(model)
    if head := head_draw(model, audit_seed, pyproject, window):  # the unit kind, its own draw
        return head
    if weighted := effect_draw(rng, model, pyproject, taken, window):
        return weighted
    if weighted := share_draw(rng, model, pyproject, taken, window):  # #8948
        return weighted
    if steered := steered_draw(rng, model, pyproject, taken, window):  # #3669
        return steered
    why = "the smallest model below its verified target" if model == focus else "coverage"
    return neuron_draw(model, audit_seed, window, explore[model] if len(pool) > 1 else None, why)


def _follow_up(rng: random.Random, candidates: Sequence[Candidate], temperature: float, runnable):
    """Draw a follow-up by weight, and draw again without each one that can't run (#16315).

    A candidate is checked only when it is drawn, because the check can read its record.

    Args:
        rng: The draw's random generator.
        candidates: The follow-ups to draw from.
        temperature: Sampling temperature applied to the weights.
        runnable: Callable telling if the caller can run a candidate, or None for no check.

    Returns:
        The drawn candidate, or None when none of them can run.
    """
    left = list(candidates)
    while left:
        weights = [c.weight ** (1.0 / temperature) for c in left]
        choice = rng.choices(left, weights=weights)[0]  # one draw: k is 1 by default
        if runnable is None or runnable(choice):
            return choice
        left = [c for c in left if c is not choice]
    return None
