"""The views that the explanation pages read: an explanation, an answer experiment, a prompt.

:mod:`openinterpretability.builder.pages.explanation_pages` loads them, writes their pages and
exports every name here.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

from openinterpretability.core.records.explanation_records import EXPLANATIONS_WIKI


@dataclass
class ExplanationView:
    """One explanation, with its links and what has changed since it was written."""

    record: object  # ExplanationRecord
    source: str  # its path in the repository, for the source link
    changed: list[dict] = field(default_factory=list)  # {unit, then, now}
    previous: ExplanationView | None = None  # the explanation it builds on (#4503)
    broad: set[str] = field(default_factory=set)  # cited unit slugs that are broad now (#4545)

    @property
    def prompt_href(self) -> str:
        """The prompt's page: ``models/<model slug>/explanations/<prompt id>.html`` (#4503).

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> ExplanationView(record, "e1.json").prompt_href
            'models/Org--m/explanations/p1.html'
        """
        from openinterpretability.builder.hrefs import prompt_href
        from openinterpretability.core.identifiers import model_slug

        return prompt_href(model_slug(self.record.model_name), self.record.prompt_id)

    @property
    def href(self) -> str:
        """Its own page: ``models/<model slug>/explanations/<prompt id>/<id>.html`` (#4503).

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> ExplanationView(record, "e1.json").href
            'models/Org--m/explanations/p1/e1.html'
        """
        from openinterpretability.builder.hrefs import explanation_href
        from openinterpretability.core.identifiers import model_slug

        r = self.record
        return explanation_href(model_slug(r.model_name), r.prompt_id, r.id)

    @property
    def stale(self) -> bool:
        """True when a cited unit's status has changed since it was written.

        Examples:
            >>> ExplanationView(None, "e1.json", changed=[{"unit": "L3/N7+"}]).stale
            True
        """
        return bool(self.changed)

    @property
    def landed(self) -> int:
        """The experiments that its run landed.

        Examples:
            >>> from types import SimpleNamespace
            >>> run = SimpleNamespace(landed=["e1", "e2"])
            >>> ExplanationView(SimpleNamespace(run=run), "e1.json").landed
            2
        """
        run = getattr(self.record, "run", None)
        return len(run.landed) if run is not None else 0

    @property
    def local(self) -> int:
        """The experiments of its run that were only local when it measured (#5827).

        Examples:
            >>> from types import SimpleNamespace
            >>> run = SimpleNamespace(local=["e1", "e2"])
            >>> ExplanationView(SimpleNamespace(run=run), "e1.json").local
            2
        """
        run = getattr(self.record, "run", None)
        return len(run.local) if run is not None else 0

    @property
    def pending(self) -> int:
        """The experiments of its run whose PRs were open when it measured (#5826).

        Examples:
            >>> from types import SimpleNamespace
            >>> run = SimpleNamespace(pending=["e1", "e2"])
            >>> ExplanationView(SimpleNamespace(run=run), "e1.json").pending
            2
        """
        run = getattr(self.record, "run", None)
        return len(run.pending) if run is not None else 0


@dataclass
class AnswerView:
    """One answer experiment, with its page and its record's file (#4909)."""

    record: object  # AnswerRecord
    source: str  # its path in the repository, for the source link
    pages: AbstractSet[str] | None = None  # the unit pages the build writes; None links all

    @property
    def href(self) -> str:
        """Its page: ``models/<model>/explanations/<prompt id>/answers/<stamp>.html``.

        Examples:
            >>> from types import SimpleNamespace
            >>> claim = SimpleNamespace(model_name="Org/m", prompt_id="p1")
            >>> AnswerView(SimpleNamespace(claim=claim, id="a1"), "a1.json").href
            'models/Org--m/explanations/p1/answers/a1.html'
        """
        from openinterpretability.builder.hrefs import answer_href
        from openinterpretability.core.identifiers import model_slug

        c = self.record.claim
        return answer_href(model_slug(c.model_name), c.prompt_id, self.record.id)

    @property
    def status(self) -> str:
        """Its verdict.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(verdict=SimpleNamespace(status="VERIFIED"))
            >>> AnswerView(record, "a1.json").status
            'VERIFIED'
        """
        return self.record.verdict.status

    @property
    def margins(self) -> dict:
        """Each gate's value, line and margin, for the page (#4892)."""
        from openinterpretability.core.records.answer_records import margins

        v = self.record.verdict
        return margins(v.measures, v.policy)

    @property
    def null_levels(self) -> dict[str, float | None]:
        """Each reviewer corrupted prompt's null level, as the record's rule reads it.

        Examples:
            >>> from types import SimpleNamespace
            >>> measures = SimpleNamespace(reviewer_patching={}, reviewer_null_patching={})
            >>> verdict = SimpleNamespace(measures=measures, policy=None)
            >>> AnswerView(SimpleNamespace(verdict=verdict), "a1.json").null_levels
            {}
        """
        from openinterpretability.core.records.answer_records import null_level

        v = self.record.verdict
        found = v.measures.reviewer_null_patching
        return {c: null_level(found.get(c, []), v.policy) for c in v.measures.reviewer_patching}

    @property
    def gated_prompts(self) -> list[str]:
        """The reviewer's corrupted prompts that the patching gates read (#15476).

        Examples:
            >>> from types import SimpleNamespace as N
            >>> measures, policy = N(reviewer_patching={"a": 0.7}), N(protocol_version="1.2")
            >>> verdict = N(measures=measures, policy=policy)
            >>> AnswerView(N(verdict=verdict), "a1.json").gated_prompts
            ['a']
        """
        from openinterpretability.core.records.answer_records import gated_prompts

        v = self.record.verdict
        return gated_prompts(v.measures, v.policy)

    @property
    def route(self) -> list[dict]:
        """The route in order: each unit's label, role and unit page.

        A unit's ``href`` is None when the build writes no page for it, such as a neuron
        with no experiment (#5727). The page then shows the unit as plain text.

        Examples:
            >>> from types import SimpleNamespace
            >>> roles = {"L3/N7+": "source"}
            >>> claim = SimpleNamespace(model_name="Org/m", route=["L3/N7+"], roles=roles)
            >>> AnswerView(SimpleNamespace(claim=claim), "a1.json").route
            [{'unit': 'L3/N7+', 'role': 'source', 'href': 'models/Org--m/L3/N7.html'}]
        """
        from openinterpretability.core.identifiers import model_slug
        from openinterpretability.core.records.answer_records import parse_unit

        c, out = self.record.claim, []
        for label in c.route:
            layer, index, pole = parse_unit(label)
            unit = f"H{index}" if pole == "head" else f"N{index}"
            href = f"models/{model_slug(c.model_name)}/L{layer}/{unit}.html"
            if self.pages is not None and href not in self.pages:
                href = None
            out.append({"unit": label, "role": c.roles.get(label, ""), "href": href})
        return out


@dataclass
class PromptView:
    """One prompt of one model: its page lists every explanation of it, newest first (#4503).

    ``record``, ``changed`` and ``stale`` are the newest explanation's, so the planner and
    the lists read a prompt as its newest explanation.
    """

    explanations: list[ExplanationView]  # newest first
    answers: list[AnswerView] = field(default_factory=list)  # oldest first (#4778, #4909)

    @property
    def answer(self) -> AnswerView | None:
        """The newest answer experiment, or None (#4778).

        Examples:
            >>> from types import SimpleNamespace
            >>> def answer(id, status):
            ...     verdict = SimpleNamespace(status=status)
            ...     return AnswerView(SimpleNamespace(id=id, verdict=verdict), "")
            >>> prompt = PromptView([], [answer("a1", "VERIFIED"), answer("a2", "REJECTED")])
            >>> prompt.answer.record.id
            'a2'
        """
        return self.answers[-1] if self.answers else None

    @property
    def standing_answer(self) -> AnswerView | None:
        """The answer experiment the verdict rests on: a VERIFIED one, else the newest.

        Examples:
            >>> from types import SimpleNamespace
            >>> def answer(id, status):
            ...     verdict = SimpleNamespace(status=status)
            ...     return AnswerView(SimpleNamespace(id=id, verdict=verdict), "")
            >>> prompt = PromptView([], [answer("a1", "VERIFIED"), answer("a2", "REJECTED")])
            >>> prompt.standing_answer.record.id
            'a1'
        """
        verified = [a for a in self.answers if a.status == "VERIFIED"]
        return verified[-1] if verified else self.answer

    @property
    def understood(self) -> bool:
        """True when a claim about how the model produces the answer is VERIFIED (#4778).

        Examples:
            >>> from types import SimpleNamespace
            >>> def answer(id, status):
            ...     verdict = SimpleNamespace(status=status)
            ...     return AnswerView(SimpleNamespace(id=id, verdict=verdict), "")
            >>> prompt = PromptView([], [answer("a1", "VERIFIED"), answer("a2", "REJECTED")])
            >>> prompt.understood
            True
        """
        return any(a.status == "VERIFIED" for a in self.answers)

    @property
    def newest(self) -> ExplanationView:
        """The newest explanation of the prompt.

        Examples:
            >>> PromptView(["newest", "older"]).newest
            'newest'
        """
        return self.explanations[0]

    @property
    def record(self):
        """The newest explanation's record.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.record.id
            'e1'
        """
        return self.newest.record

    @property
    def changed(self) -> list[dict]:
        """The newest explanation's changed units.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.changed
            []
        """
        return self.newest.changed

    @property
    def stale(self) -> bool:
        """True when the newest explanation is stale.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.stale
            False
        """
        return self.newest.stale

    @property
    def href(self) -> str:
        """The prompt's page.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.href
            'models/Org--m/explanations/p1.html'
        """
        return self.newest.prompt_href

    @property
    def best_coverage(self) -> float | None:
        """The highest prompt coverage that an explanation of it measured.

        Examples:
            >>> from types import SimpleNamespace
            >>> records = [SimpleNamespace(prompt_coverage=c, written=1) for c in (0.4, 0.7)]
            >>> PromptView([ExplanationView(record, "") for record in records]).best_coverage
            0.7
        """
        from openinterpretability.core.records.explanation_records import best

        found = best([v.record for v in self.explanations])
        return found.prompt_coverage if found is not None else None

    @property
    def model_href(self) -> str:
        """The model's page.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.model_href
            'models/Org--m/index.html'
        """
        from openinterpretability.builder.hrefs import model_href
        from openinterpretability.core.identifiers import model_slug

        return model_href(model_slug(self.record.model_name))

    @property
    def legacy_href(self) -> str:
        """Where the prompt's page was before #4503: ``explanations/<model slug>/<id>.html``.

        Examples:
            >>> from types import SimpleNamespace
            >>> record = SimpleNamespace(model_name="Org/m", prompt_id="p1", id="e1")
            >>> prompt = PromptView([ExplanationView(record, "e1.json")])
            >>> prompt.legacy_href
            'explanations/Org--m/p1.html'
        """
        from openinterpretability.core.identifiers import model_slug

        slug = model_slug(self.record.model_name)
        return f"{EXPLANATIONS_WIKI}/{slug}/{self.record.prompt_id}.html"
