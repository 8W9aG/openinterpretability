"""The Contributors page: per agent model and role, its experiments, VERIFIED rate and costs.

The page lives at ``agents/index.html``, and its *People* table credits the people who
ran the agents (#4620).

A model takes part in an experiment in one of three roles. It is the proposer
(``submitting_agent_model``), the reviewer (``reviewer_agent_model``), or the judge that
scored the explanation. Self-reviewed experiments are counted apart from the rate. In
them, the proposer's model also wrote the probes. A model that passes its own probes
inflates the rate.

Records spell one model in several ways. So pages are per canonical name
(:func:`openinterpretability.core.agent_names.canonical_agent`). Each old per-spelling page
redirects to its model's page (:func:`legacy_redirects`).

The same page credits the people who ran the agents (:func:`contributors_view`). A
person's handle is the ``contributor`` that a submission or verdict records. When the
submission records none, it is the author of the PR that merged it
(:mod:`openinterpretability.builder.registry.users`). Each person also gets a page under ``users/``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from openinterpretability.builder.hrefs import user_href
from openinterpretability.builder.registry.significance import STRONG_EVIDENCE
from openinterpretability.builder.registry.tree import LABEL_PREFIX, Experiment
from openinterpretability.core.agent_names import NOTES, canonical_agent
from openinterpretability.core.costs import ROLE_ORDER, by_agent
from openinterpretability.core.exceptions import RegistryError

RECENT_PER_AGENT = 20  # rows in an agent page's "Most recent experiments"
RECENT_PER_USER = 10  # rows in each list of a user's page


def _slug(name: str) -> str:
    """Turn a model name into a URL-safe page slug.

    Args:
        name: The raw or canonical model name to normalize.
    """
    return re.sub(r"[^a-z0-9._]+", "-", name.lower()).strip("-") or "unknown"


def agent_slug(model: str) -> str:
    """The agent page's name: ``external/deepseek-flash[1m]`` → ``deepseek-flash``.

    Args:
        model: The recorded or canonical agent model name.

    Returns:
        URL-safe slug for ``model``'s canonical agent page.

    Examples:
        >>> agent_slug("external/deepseek-flash[1m]")
        'deepseek-flash'
    """
    return _slug(canonical_agent(model))


def agent_href(model: str) -> str:
    """The agent page of ``model``, by its canonical name.

    Args:
        model: The recorded or canonical agent model name.

    Returns:
        Relative HTML path to the canonical agent page.

    Examples:
        >>> agent_href("external/deepseek-flash[1m]")
        'agents/deepseek-flash.html'
    """
    return f"agents/{agent_slug(model)}.html"


def legacy_href(model: str) -> str:
    """Return the page that a recorded spelling had before spellings were merged.

    For example, ``external/deepseek-flash[1m]`` → ``agents/external-deepseek-flash-1m.html``.

    Args:
        model: The unmerged recorded spelling of the agent model name.

    Returns:
        Relative HTML path for the unmerged spelling.

    Examples:
        >>> legacy_href("external/deepseek-flash[1m]")
        'agents/external-deepseek-flash-1m.html'
    """
    return f"agents/{_slug(model)}.html"


@dataclass
class RoleStats:
    """One agent's experiments in one role, and how many were VERIFIED."""

    role: str
    experiments: int = 0
    verified: int = 0
    self_reviewed: int = 0  # proposer and reviewer only
    self_verified: int = 0
    costs: dict | None = None  # a :func:`openinterpretability.core.costs.by_agent` row

    @property
    def independent(self) -> int:
        """Experiments that another model reviewed.

        Examples:
            >>> RoleStats("proposer", experiments=5, self_reviewed=2).independent
            3
        """
        return self.experiments - self.self_reviewed

    @property
    def independent_verified(self) -> int:
        """VERIFIED experiments that another model reviewed.

        Examples:
            >>> RoleStats("proposer", verified=4, self_verified=1).independent_verified
            3
        """
        return self.verified - self.self_verified

    @property
    def rate(self) -> float | None:
        """VERIFIED / experiments, over independent reviews only.

        A judge scores explanations after the verdict, so its experiments' verdicts aren't
        its rate.

        Examples:
            >>> RoleStats("proposer", experiments=4, verified=2).rate
            0.5
            >>> RoleStats("judge", experiments=4, verified=2).rate is None
            True
        """
        if self.role == "judge" or not self.independent:
            return None
        return self.independent_verified / self.independent


@dataclass
class AgentView:
    """One agent model's page: its roles, spellings and recent experiments."""

    model: str  # canonical name
    href: str
    roles: dict[str, RoleStats] = field(default_factory=dict)
    spellings: set[str] = field(default_factory=set)  # as the records name it
    experiments: int = 0  # experiments it took any part in, in any role
    recent: list[dict] = field(default_factory=list)  # newest first, any role

    @property
    def role_rows(self) -> list[RoleStats]:
        """The agent's roles in ``ROLE_ORDER``.

        Examples:
            >>> view = AgentView("m", "agents/m.html", {"reviewer": RoleStats("reviewer"),
            ...                                         "proposer": RoleStats("proposer")})
            >>> [r.role for r in view.role_rows]
            ['proposer', 'reviewer']
        """
        return [self.roles[r] for r in ROLE_ORDER if r in self.roles]

    @property
    def note(self) -> str | None:
        """The page's note on this model (for example, a remapped name), if any.

        Examples:
            >>> AgentView("unknown-model", "agents/unknown-model.html").note is None
            True
        """
        return NOTES.get(self.model)

    @property
    def other_spellings(self) -> list[str]:
        """Recorded names other than the canonical one, for the page to list.

        Examples:
            >>> AgentView("m", "agents/m.html", spellings={"external/m", "m-old"}).other_spellings
            ['m-old']
        """
        return sorted(s for s in self.spellings if s.removeprefix("external/") != self.model)


def _roles_of(e: Experiment) -> dict[str, str]:
    """``role → model`` for the agents behind one (reviewed) experiment, as recorded.

    Args:
        e: The reviewed experiment whose proposer, reviewer and judge models to read.
    """
    sub, verdict = e.record.submission, e.record.verdict
    roles = {"proposer": sub.submitting_agent_model, "reviewer": verdict.reviewer_agent_model}
    if verdict.explanation_scores and verdict.explanation_scores.judge_model:
        roles["judge"] = verdict.explanation_scores.judge_model
    return roles


def _ensure_agent(agents: dict[str, AgentView], model: str) -> AgentView:
    """Return ``model``'s canonical :class:`AgentView` and record its spelling.

    Args:
        agents: Existing agent views keyed by canonical model name, updated in place.
        model: The recorded agent model name from a submission, verdict or cost row.
    """
    name = canonical_agent(model)
    view = agents.setdefault(name, AgentView(name, agent_href(name)))
    view.spellings.add(model)
    return view


def agents_view(experiments: Sequence[Experiment]) -> list[AgentView]:
    """One view per agent model, most experiments first.

    Args:
        experiments: Every reviewed experiment in the registry.

    Returns:
        Canonical :class:`AgentView` entries ordered by experiment count descending.

    Examples:
        >>> from types import SimpleNamespace
        >>> ident = SimpleNamespace(model_name="gpt2", layer=0, kind="mlp_neuron_pole",
        ...                         index=1, pole="positive")
        >>> sub = SimpleNamespace(submitting_agent_model="m1", provenance=None, identifier=ident)
        >>> verdict = SimpleNamespace(reviewer_agent_model="m2", explanation_scores=None,
        ...                           timestamp="2026-11-01", status="VERIFIED")
        >>> exp = SimpleNamespace(id="e1", href="e1.html",
        ...                       record=SimpleNamespace(is_verified=True, self_reviewed=False,
        ...                                              submission=sub, verdict=verdict))
        >>> [(a.model, a.experiments) for a in agents_view([exp])]
        [('m1', 1), ('m2', 1)]
    """
    agents: dict[str, AgentView] = {}
    involved: dict[str, list[tuple[Experiment, list[str]]]] = {}

    for e in experiments:
        verified = e.record.is_verified
        own = e.record.self_reviewed
        by_model: dict[str, list[str]] = {}
        for role, recorded in _roles_of(e).items():
            model = _ensure_agent(agents, recorded).model
            stats = agents[model].roles.setdefault(role, RoleStats(role))
            stats.experiments += 1
            stats.verified += verified
            # Judge scores run after verdicts, so self-review counts skip judges.
            if role != "judge" and own:
                stats.self_reviewed += 1
                stats.self_verified += verified
            by_model.setdefault(model, []).append(role)
        for model, roles in by_model.items():
            involved.setdefault(model, []).append((e, roles))

    for row in _costs(experiments):
        if row["agent"] in ROLE_ORDER:
            view = _ensure_agent(agents, row["model"])
            view.roles.setdefault(row["agent"], RoleStats(row["agent"])).costs = row

    for model, view in agents.items():
        rows = involved.get(model, [])
        view.experiments = len(rows)
        newest = sorted(rows, key=lambda r: (r[0].record.verdict.timestamp, r[0].id), reverse=True)
        view.recent = [_recent_row(e, roles) for e, roles in newest[:RECENT_PER_AGENT]]

    _check_slugs_unique(agents)
    return sorted(agents.values(), key=lambda a: (-a.experiments, a.model))


def _costs(experiments: Sequence[Experiment]) -> list[dict]:
    """:func:`openinterpretability.core.costs.by_agent` rows, one per role and canonical name.

    Args:
        experiments: Reviewed experiments whose provenance cost rows to aggregate.
    """
    return by_agent(
        [
            (e.record.verdict.status, e.record.submission.provenance.costs)
            for e in experiments
            if e.record.submission.provenance
        ],
        canonical_agent,
    )


def _recent_row(e: Experiment, roles: list[str]) -> dict:
    """Build one table row for an agent or contributor recent-experiments list.

    Args:
        e: The reviewed experiment to summarize.
        roles: The roles that the agent held in ``e``, or an empty list for a person.
    """
    ident = e.record.submission.identifier
    return {
        "e": e,
        "roles": roles,
        "href": e.href,
        "model_name": ident.model_name,
        "unit": f"L{ident.layer}/{LABEL_PREFIX[ident.kind]}{_unit_index(ident)}",
        "pole": ident.pole,
    }


def _unit_index(ident) -> int | str:
    """What follows the kind's prefix in a unit's label: a superposition's id, else its index.

    Args:
        ident: The submission's unit identifier.
    """
    return getattr(ident, "superposition_id", ident.index)


@dataclass
class ContributorStats:
    """One person's part in the registry, as maker of experiments and as reviewer."""

    handle: str
    experiments: int = 0  # made: proposed, or merged when no contributor is recorded
    verified: int = 0
    conclusive_nulls: int = 0  # well-probed rejections: strong evidence against
    reviews: int = 0
    made: list[dict] = field(default_factory=list)  # their newest experiments, at most 10
    reviewed: list[dict] = field(default_factory=list)  # the newest they reviewed, at most 10

    @property
    def href(self) -> str:
        """Their page on the site.

        Examples:
            >>> ContributorStats("alice").href
            'users/alice.html'
        """
        return user_href(self.handle)


def contributors_view(experiments: Sequence[Experiment]) -> list[ContributorStats]:
    """Return one row per person, most experiments and reviews first.

    An experiment's maker is ``Experiment.user``. That is the proposer's recorded
    contributor, else the author of the PR that merged it
    (:mod:`openinterpretability.builder.registry.users`). Its reviewer is the verdict's recorded
    contributor. Each list of rows is newest first, and keeps at most :data:`RECENT_PER_USER`
    rows. The counts include every experiment.

    Args:
        experiments: Every reviewed experiment in the registry.

    Returns:
        List of :class:`ContributorStats` ordered by total experiments and reviews descending.

    Examples:
        >>> from types import SimpleNamespace
        >>> ident = SimpleNamespace(model_name="gpt2", layer=0, kind="mlp_neuron_pole",
        ...                         index=1, pole="positive")
        >>> sub = SimpleNamespace(identifier=ident)
        >>> verdict = SimpleNamespace(timestamp="2026-11-01", contributor="bob")
        >>> sig = SimpleNamespace(direction="supports", conclusiveness=1.0)
        >>> exp = SimpleNamespace(id="e1", href="e1.html", user="alice", sig=sig,
        ...                       record=SimpleNamespace(is_verified=True, submission=sub,
        ...                                              verdict=verdict))
        >>> [(c.handle, c.experiments, c.reviews) for c in contributors_view([exp])]
        [('alice', 1, 0), ('bob', 0, 1)]
    """
    people: dict[str, ContributorStats] = {}
    newest = sorted(experiments, key=lambda e: (e.record.verdict.timestamp, e.id), reverse=True)
    for e in newest:
        verdict = e.record.verdict
        if e.user:
            row = people.setdefault(e.user, ContributorStats(e.user))
            row.experiments += 1
            if len(row.made) < RECENT_PER_USER:
                row.made.append(_recent_row(e, []))
            row.verified += e.record.is_verified
            row.conclusive_nulls += (
                e.sig.direction == "refutes" and e.sig.conclusiveness >= STRONG_EVIDENCE
            )
        if verdict.contributor:
            row = people.setdefault(verdict.contributor, ContributorStats(verdict.contributor))
            row.reviews += 1
            if len(row.reviewed) < RECENT_PER_USER:
                row.reviewed.append(_recent_row(e, []))
    return sorted(people.values(), key=lambda c: (-c.experiments - c.reviews, c.handle.lower()))


def legacy_redirects(agents: Sequence[AgentView]) -> dict[str, str]:
    """``old page → its model's page``, for every recorded spelling whose page moved.

    Args:
        agents: Canonical agent views with all recorded spellings attached.

    Returns:
        Mapping from each deprecated agent page path to its canonical agent page path.

    Examples:
        >>> view = AgentView("deepseek-flash", "agents/deepseek-flash.html",
        ...                  spellings={"external/deepseek-flash[1m]"})
        >>> legacy_redirects([view])
        {'agents/external-deepseek-flash-1m.html': 'agents/deepseek-flash.html'}
    """
    pages = {a.href for a in agents}
    return {
        old: a.href
        for a in agents
        for old in map(legacy_href, a.spellings)
        if old != a.href and old not in pages
    }


def _check_slugs_unique(agents: dict[str, AgentView]) -> None:
    """Raise :class:`RegistryError` when two canonical models map to one agent page.

    Args:
        agents: Canonical agent views keyed by canonical model name.
    """
    seen: dict[str, str] = {}
    for model, view in agents.items():
        other = seen.setdefault(view.href, model)
        if other != model:
            raise RegistryError(f"agent models {other!r} and {model!r} share the page {view.href}")
