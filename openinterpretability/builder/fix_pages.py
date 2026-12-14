"""Fix pages: the Fixes section of the site, with one page for each fix (#13182).

A fix is a record kind of its own (:mod:`openinterpretability.core.fix_records`). Each
version of a fix is a file, ``wiki/fixes/<model slug>/<fix id>/<UTC stamp>.json``. The
newest file is the fix's current state. ``open-interpretability build`` loads the newest
version of each fix. It writes ``fixes/index.html``, which lists the fixes by model, and
``fixes/<model slug>/<fix id>.html`` for each fix. A fix's page shows these parts:

- the problem: the model, the failure family and one failure;
- the plan's frontier as a figure, with a table of every setting;
- the summary of the chosen patch's interference report;
- the prompts that the fix trained on, each with its best explanation;
- the patch, with how to export it or load it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.core.fix_records import FIXES_WIKI, FixRecord, PatchedOutput
from openinterpretability.core.identifiers import model_slug

FIXES_INDEX = f"{FIXES_WIKI}/index.html"


@dataclass
class FixView:
    """The newest version of one fix, with its source and the number of its versions."""

    record: FixRecord
    source: str  # its path in the repository, for the source link
    versions: int = 1

    @property
    def href(self) -> str:
        """Its page: ``fixes/<model slug>/<fix id>.html``.

        Examples:
            >>> from openinterpretability.core.fix_records import FixProblem
            >>> p = FixProblem.model_construct(model_name="org/m", family_sha256="0" * 64)
            >>> v = FixView(FixRecord.model_construct(problem=p), "s")
            >>> v.href == f"fixes/org--m/{v.record.id}.html"
            True
        """
        return f"{FIXES_WIKI}/{model_slug(self.record.problem.model_name)}/{self.record.id}.html"

    @property
    def patch_source(self) -> str | None:
        """The chosen patch's record in the repository, or None when the fix has no patch.

        Examples:
            >>> from openinterpretability.core.fix_records import ChosenFix, FixProblem
            >>> p = FixProblem.model_construct(model_name="org/m")
            >>> c = ChosenFix(setting="B", patch_id="a" * 64)
            >>> FixView(FixRecord.model_construct(problem=p, chosen=c), "s").patch_source
            'wiki/patches/org--m/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.json'
            >>> FixView(FixRecord.model_construct(problem=p, chosen=None), "s").patch_source
        """
        chosen = self.record.chosen
        if chosen is None or chosen.patch_id is None:
            return None
        slug = model_slug(self.record.problem.model_name)
        return f"wiki/patches/{slug}/{chosen.patch_id}.json"

    @property
    def chosen_point(self):
        """The plan's point of the chosen setting, or None when no setting was chosen.

        Examples:
            >>> from openinterpretability.core.fix_records import FixPlan, PlanPoint
            >>> a = PlanPoint(name="a", generality=0.9, interference=0.1)
            >>> plan = FixPlan(points=[a], frontier=["a"], knee="a", floor=0.8, chosen="a")
            >>> FixView(FixRecord.model_construct(plan=plan), "s").chosen_point.generality
            0.9
            >>> plan = FixPlan(points=[a], frontier=["a"], knee="a", floor=0.8, chosen=None)
            >>> FixView(FixRecord.model_construct(plan=plan), "s").chosen_point
        """
        plan = self.record.plan
        return next((p for p in plan.points if p.name == plan.chosen), None)

    @property
    def evidence(self) -> list[tuple[object, str | None]]:
        """Each evidence prompt, with its explanation's page, or None when it has none.

        Examples:
            >>> from openinterpretability.core.fix_records import FixProblem, PromptEvidence
            >>> p = FixProblem.model_construct(model_name="org/m")
            >>> ev = [PromptEvidence(prompt="p", explanation=f"{'0' * 12}/20261201T000000Z"),
            ...       PromptEvidence(prompt="q")]
            >>> [h for _, h in FixView(FixRecord.model_construct(problem=p, evidence=ev),
            ...                        "s").evidence]
            ['models/org--m/explanations/000000000000/20261201T000000Z.html', None]
        """
        from openinterpretability.builder.hrefs import explanation_href

        slug = model_slug(self.record.problem.model_name)
        out = []
        for e in self.record.evidence:
            href = None
            if e.explanation is not None:
                prompt_id, _, record_id = e.explanation.partition("/")
                href = explanation_href(slug, prompt_id, record_id)
            out.append((e, href))
        return out

    @property
    def scalars(self) -> list[tuple[str, object]]:
        """The interference summary's values that are numbers, strings or booleans, by key.

        The summary's shape comes from ``open-interpretability interference``. The page
        lists only its plain values. The patch record keeps the whole summary.

        Examples:
            >>> from openinterpretability.core.fix_records import ChosenFix
            >>> c = ChosenFix(setting="B", interference={"kl": 0.1, "a": "x", "rows": [1]})
            >>> FixView(FixRecord.model_construct(chosen=c), "s").scalars
            [('a', 'x'), ('kl', 0.1)]
            >>> FixView(FixRecord.model_construct(chosen=None), "s").scalars
            []
        """
        chosen = self.record.chosen
        found = (chosen.interference or {}) if chosen is not None else {}
        return sorted((k, v) for k, v in found.items() if isinstance(v, int | float | str | bool))

    @property
    def example_output(self) -> PatchedOutput | None:
        """The patched output for the failure example, or None when none is stored.

        Examples:
            >>> from openinterpretability.core.fix_records import ChosenFix, PatchedOutput
            >>> ex = PatchedOutput(prompt="p", before=" b", after=" a", target=" a")
            >>> ho = PatchedOutput(prompt="q", before=" b", after=" a", target=" a", heldout=True)
            >>> c = ChosenFix(setting="B", outputs=[ho, ex])
            >>> FixView(FixRecord.model_construct(chosen=c), "s").example_output.prompt
            'p'
            >>> FixView(FixRecord.model_construct(chosen=None), "s").example_output
        """
        chosen = self.record.chosen
        if chosen is None:
            return None
        return next((o for o in chosen.outputs if not o.heldout), None)

    @property
    def heldout_outputs(self) -> list[PatchedOutput]:
        """The patched outputs for held-out failures, or empty when none are stored.

        Examples:
            >>> from openinterpretability.core.fix_records import ChosenFix, PatchedOutput
            >>> ex = PatchedOutput(prompt="p", before=" b", after=" a", target=" a")
            >>> ho = PatchedOutput(prompt="q", before=" b", after=" a", target=" a", heldout=True)
            >>> c = ChosenFix(setting="B", outputs=[ex, ho])
            >>> v = FixView(FixRecord.model_construct(chosen=c), "s")
            >>> [o.prompt for o in v.heldout_outputs]
            ['q']
            >>> FixView(FixRecord.model_construct(chosen=None), "s").heldout_outputs
            []
        """
        chosen = self.record.chosen
        if chosen is None:
            return []
        return [o for o in chosen.outputs if o.heldout]


def load_fixes(wiki_dir: Path) -> list[FixView]:
    """The newest version of each fix, newest first; none without ``wiki/fixes/``.

    A record that doesn't validate is left out with a warning, so one bad file can't stop
    the build. ``open-interpretability check`` rejects it. Each record's text is scrubbed of
    personal data, as the site publishes it.

    Args:
        wiki_dir: Root wiki directory that holds ``fixes/``.

    Returns:
        One view for each fix with a valid version.

    Examples:
        >>> load_fixes(Path("no-such-wiki"))
        []
    """
    from labinacan.site.pii import scrub
    from pydantic import ValidationError

    root = wiki_dir / FIXES_WIKI
    folders: dict[Path, list[tuple[Path, FixRecord]]] = {}
    for path in sorted(root.glob("*/*/*.json")) if root.is_dir() else []:
        try:
            record = FixRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            print(f"warning: skipping an invalid fix record: {path}", file=sys.stderr)
            continue
        folders.setdefault(path.parent, []).append((path, record))
    views = []
    for pairs in folders.values():
        path, newest = max(pairs, key=lambda pair: pair[1].written)
        source = path.relative_to(wiki_dir.parent).as_posix()
        views.append(FixView(scrub(newest), source, len(pairs)))
    return sorted(views, key=lambda v: v.record.written, reverse=True)


# The frontier figure's size and margins, in viewBox units.
WIDTH, HEIGHT = 480, 300
LEFT, RIGHT, TOP, BOTTOM = 52, 16, 16, 44
TICKS = 4  # the intervals on each axis


def frontier_chart(record: FixRecord) -> dict:
    """The frontier figure of a fix: each setting at its interference and generality.

    Interference is on x, from 0 to the largest value, and generality is on y, from 0 to 1.
    Each point says whether it is on the frontier, the knee, the chosen setting or a control.
    The frontier is a line through its points, in order of interference.

    Args:
        record: The fix record whose plan to draw.

    Returns:
        The figure's size, axes, floor line, frontier line and points.

    Examples:
        >>> from openinterpretability.core.fix_records import FixPlan, PlanPoint
        >>> pts = [PlanPoint(name="a", generality=1.0, interference=0.0),
        ...        PlanPoint(name="b", generality=0.0, interference=2.0, control=True)]
        >>> plan = FixPlan(points=pts, frontier=["a"], knee="a", floor=0.5, chosen="a")
        >>> c = frontier_chart(FixRecord.model_construct(plan=plan))
        >>> [(p["x"], p["y"]) for p in c["points"]]
        [(52.0, 16.0), (464.0, 256.0)]
        >>> c["floor_y"], c["points"][0]["chosen"], c["points"][1]["control"]
        (136.0, True, True)
    """
    plan = record.plan
    hi = max(p.interference for p in plan.points) or 1.0
    span_x, span_y = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    def x(v: float) -> float:
        """The x of an interference value.

        Args:
            v: The interference.
        """
        return round(LEFT + span_x * v / hi, 1)

    def y(v: float) -> float:
        """The y of a generality value.

        Args:
            v: The generality.
        """
        return round(TOP + span_y * (1.0 - v), 1)

    on = set(plan.frontier)
    points = [{"name": p.name, "x": x(p.interference), "y": y(p.generality),
               "generality": p.generality, "interference": p.interference,
               "frontier": p.name in on, "knee": p.name == plan.knee,
               "chosen": p.name == plan.chosen, "control": p.control}
              for p in plan.points]  # fmt: skip
    line = sorted((p for p in points if p["frontier"]), key=lambda p: p["x"])
    steps = [i / TICKS for i in range(TICKS + 1)]
    return {
        "width": WIDTH, "height": HEIGHT, "left": LEFT, "right": WIDTH - RIGHT,
        "top": TOP, "axis_y": HEIGHT - BOTTOM, "floor_y": y(plan.floor),
        "x_ticks": [(x(s * hi), s * hi) for s in steps],
        "y_ticks": [(y(s), s) for s in steps],
        "line": " ".join(f"{p['x']},{p['y']}" for p in line),
        "points": points,
    }  # fmt: skip


def by_model(views: list[FixView]) -> dict[str, list[FixView]]:
    """The views of each model, keyed by model name, in the order given.

    Args:
        views: The fix views.

    Returns:
        The views by model.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> v = [N(record=N(problem=N(model_name=m))) for m in "aba"]
        >>> {k: len(vs) for k, vs in by_model(v).items()}
        {'a': 2, 'b': 1}
    """
    out: dict[str, list[FixView]] = {}
    for view in views:
        out.setdefault(view.record.problem.model_name, []).append(view)
    return out


def render_fixes(render, views: list[FixView]) -> None:
    """Write the Fixes index and one page for each fix. With no fix, write nothing.

    Args:
        render: The site's renderer.
        views: The newest version of each fix (:func:`load_fixes`).

    Examples:
        >>> render_fixes(lambda *a, **k: print("written"), [])  # no fix: no section
    """
    if not views:
        return
    render(FIXES_INDEX, "fixes.html", groups=by_model(views))
    for view in views:
        render(view.href, "fix.html", view=view, frontier=frontier_chart(view.record))
