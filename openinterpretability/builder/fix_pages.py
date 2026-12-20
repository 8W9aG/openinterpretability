"""Fix pages: the Fixes section of the site, with one page for each fix (#13182).

A fix is a record kind of its own (:mod:`openinterpretability.core.fix_records`). Each
version of a fix is a file, ``wiki/fixes/<model slug>/<fix id>/<UTC stamp>.json``. The
newest file is the fix's current state. ``open-interpretability build`` loads the newest
version of each fix. It writes ``fixes/index.html``, which lists the fixes by model, and
``fixes/<model slug>/<fix id>.html`` for each fix. A fix's page shows these parts:

- the problem: the model, the failure family and one failure;
- the plan's frontier as a figure, with a table of every setting;
- the summary of the chosen patch's interference report;
- the prompts that the fix trained on, each with its answers before and after the fix and
  its best explanation. A sample also has the patched model's coverage and units (#13533);
- the patch, with how to export it or load it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from openinterpretability.core.fix_records import (
    EXPLAINED_COVERAGE,
    FIXES_WIKI,
    FixRecord,
    PatchedOutput,
)
from openinterpretability.core.identifiers import model_slug

FIXES_INDEX = f"{FIXES_WIKI}/index.html"


@dataclass(frozen=True)
class Choice:
    """The patch that one version of a fix chose (#15079)."""

    written: datetime
    setting: str
    patch_id: str


@dataclass
class FixView:
    """The newest version of one fix, with its source and the number of its versions."""

    record: FixRecord
    source: str  # its path in the repository, for the source link
    versions: int = 1
    signature: str = "Unsigned"  # "Signed by X", "Unsigned" or "Signature not trusted" (#13618)
    choices: tuple[Choice, ...] = ()  # of each version that chose a patch, newest first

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
    def explained(self) -> tuple[int, float, float, float] | None:
        """The explained sample: its size, the coverage that counts, and its two shares.

        The shares are :attr:`FixRecord.explained_shares`, before and after the fix.

        Examples:
            >>> from openinterpretability.core.fix_records import PromptEvidence
            >>> ev = [PromptEvidence(prompt="p", coverage=0.9, patched_coverage=0.9),
            ...       PromptEvidence(prompt="q")]
            >>> FixView(FixRecord.model_construct(evidence=ev), "s").explained
            (1, 0.8, 1.0, 1.0)
            >>> FixView(FixRecord.model_construct(evidence=ev[1:]), "s").explained
        """
        shares = self.record.explained_shares
        if shares is None:
            return None
        size = sum(e.patched_coverage is not None for e in self.record.evidence)
        return size, EXPLAINED_COVERAGE, *shares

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
        return scalars_of(chosen.interference if chosen is not None else None)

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


def scalars_of(summary: dict | None) -> list[tuple[str, object]]:
    """The plain values of an interference summary, by key. The patch page uses it too.

    Args:
        summary: The ``interference`` part of a fix or of a patch's evidence, or None.

    Returns:
        The values that are numbers, strings or booleans.

    Examples:
        >>> scalars_of({"kl": 0.1, "a": "x", "rows": [1]}), scalars_of(None)
        ([('a', 'x'), ('kl', 0.1)], [])
    """
    found = summary or {}
    return sorted((k, v) for k, v in found.items() if isinstance(v, int | float | str | bool))


def choices_of(records: Iterable[FixRecord]) -> tuple[Choice, ...]:
    """The patch that each version of a fix chose, newest first.

    Args:
        records: The versions of one fix.

    Returns:
        One choice for each version that chose a setting with a patch.

    Examples:
        >>> choices_of([FixRecord.model_construct(chosen=None)])
        ()
    """
    found = [Choice(r.written, r.chosen.setting, r.chosen.patch_id) for r in records
             if r.chosen is not None and r.chosen.patch_id is not None]  # fmt: skip
    return tuple(sorted(found, key=lambda c: c.written, reverse=True))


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
    # Equivalent mutant: a folder that doesn't exist globs to nothing.
    for path in sorted(root.glob("*/*/*.json")) if root.is_dir() else []:  # pragma: no mutate
        try:
            record = FixRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            print(f"warning: skipping an invalid fix record: {path}", file=sys.stderr)
            continue
        folders.setdefault(path.parent, []).append((path, record))
    signers = signers_of(wiki_dir.parent / ".github" / "allowed_signers")
    views = []
    for pairs in folders.values():
        path, newest = max(pairs, key=lambda pair: pair[1].written)
        source = path.relative_to(wiki_dir.parent).as_posix()
        views.append(FixView(scrub(newest), source, len(pairs), signature_of(path, signers),
                             choices_of(record for _, record in pairs)))  # fmt: skip
    return sorted(views, key=lambda v: v.record.written, reverse=True)


def signers_of(path: Path) -> str:
    """The text of the allowed-signers file at ``path``, or "" when there is none.

    Args:
        path: The allowed-signers file next to the wiki.

    Examples:
        >>> signers_of(Path("no-such-file"))
        ''
    """
    return path.read_text(encoding="utf-8") if path.exists() else ""


def signature_of(path: Path, signers: str) -> str:
    """What the fix page says about the signature of the record at ``path`` (#13618).

    Args:
        path: The fix record's file.
        signers: The text of the allowed-signers file.

    Returns:
        ``"Signed by <principal>"``, ``"Unsigned"`` with no ``.sig`` file, or ``"Signature
        not trusted"`` when the signature doesn't verify now.

    Examples:
        >>> signature_of(Path("no-such-record.json"), "")
        'Unsigned'
    """
    from openinterpretability.signing import SignatureError, verify_record

    try:
        signer = verify_record(path, signers)
    except SignatureError:
        return "Signature not trusted"
    return f"Signed by {signer}" if signer else "Unsigned"


# The frontier figure's size and margins, in viewBox units.
WIDTH, HEIGHT = 480, 300
LEFT, RIGHT, TOP, BOTTOM = 52, 16, 16, 44
TICKS = 4  # the intervals on each axis


def log_axis(values: list[float]) -> tuple[float, float]:
    """The threshold and the top of a symmetric log axis for ``values`` (#13527).

    Below the threshold the axis is linear, so 0 has a place. Above it, the axis is
    logarithmic, so one large value does not press the small ones against 0. The threshold
    is the decade of the smallest positive value, and the top is the decade at or above the
    largest. With no positive value, the axis is linear from 0 to 1.

    Args:
        values: The interference values.

    Returns:
        ``(threshold, top)``.

    Examples:
        >>> log_axis([0.0, 0.0075, 4.29])
        (0.001, 10.0)
        >>> log_axis([0.0])
        (1.0, 1.0)
    """
    positive = [v for v in values if v > 0]
    if not positive:
        return 1.0, 1.0
    low = 10.0 ** math.floor(math.log10(min(positive)))
    return low, 10.0 ** math.ceil(math.log10(max(positive)))


def tick_label(value: float) -> str:
    """A tick's label: the number with no trailing zeros and no exponent.

    Args:
        value: The tick's value.

    Returns:
        The label.

    Examples:
        >>> tick_label(0.0), tick_label(0.0001), tick_label(10.0)
        ('0', '0.0001', '10')
    """
    # Equivalent mutants: a fixed-point number has no other character to strip.
    return f"{value:.10f}".rstrip("0").rstrip(".")  # pragma: no mutate


def role(point) -> str:
    """The roles of a plan point, for the table and the hover text.

    Args:
        point: The point, with ``chosen``, ``knee``, ``frontier`` and ``control``.

    Returns:
        The roles joined with commas, or an em dash for none.

    Examples:
        >>> role({"chosen": True, "knee": False, "frontier": True, "control": False})
        'chosen, frontier'
    """
    names = ("chosen", "knee", "frontier", "control")
    return ", ".join(n for n in names if point[n]) or "—"


def place_labels(points: list[dict]) -> None:
    """Set ``label_dy`` on the chosen and the knee points, so their two labels never overlap.

    The higher of the two gets its label above it, and the lower one below it.

    Args:
        points: The chart's points, with ``y``, ``chosen`` and ``knee``.

    Examples:
        >>> pts = [{"y": 50, "chosen": True, "knee": False},
        ...        {"y": 40, "chosen": False, "knee": True}]
        >>> place_labels(pts)
        >>> [p["label_dy"] for p in pts]
        [16, -8]
    """
    marked = sorted((p for p in points if p["chosen"] or p["knee"]), key=lambda p: p["y"])
    for i, point in enumerate(marked):
        point["label_dy"] = -8 if i == 0 else 16


def chart_points(plan, x, y) -> list[dict]:
    """The chart's points: place, values, roles, words, table row and draw rank.

    Args:
        plan: The fix plan.
        x: The x of an interference value.
        y: The y of a generality value.

    Returns:
        One dict for each point, in the plan's order.

    Examples:
        >>> from openinterpretability.core.fix_records import FixPlan, PlanPoint
        >>> pts = [PlanPoint(name="E", generality=0.5, interference=0.0)]
        >>> plan = FixPlan(points=pts, frontier=["E"], knee="E", floor=0.8, chosen=None)
        >>> [(p["row"], p["rank"], p["role"]) for p in chart_points(plan, float, float)]
        [(1, 2, 'knee, frontier')]
    """
    from openinterpretability.fix.settings import describe

    on = set(plan.frontier)
    points = [{"name": p.name, "x": x(p.interference), "y": y(p.generality),
               "generality": p.generality, "interference": p.interference,
               "frontier": p.name in on, "knee": p.name == plan.knee,
               "chosen": p.name == plan.chosen, "control": p.control,
               "about": describe(p.name)}
              for p in plan.points]  # fmt: skip
    for row, point in enumerate(points, start=1):
        point["role"], point["row"] = role(point), row
        # The chart draws the points in order of this rank. So a point that matters is on top,
        # and its hover area is never under another point's.
        point["rank"] = 3 if point["chosen"] else 2 if point["knee"] else int(point["frontier"])
    place_labels(points)
    return points


def frontier_chart(record: FixRecord) -> dict:
    """The frontier figure of a fix: each setting at its interference and generality.

    Interference is on x, on a symmetric log axis (:func:`log_axis`), and generality is on
    y, from 0 to 1. Each point says whether it is on the frontier, the knee, the chosen
    setting or a control, and what its setting does (``fix/settings.py``). The frontier is
    a line through its points, in order of interference.

    Args:
        record: The fix record whose plan to draw.

    Returns:
        The figure's size, axes, floor line, frontier line and points.

    Examples:
        >>> from openinterpretability.core.fix_records import FixPlan, PlanPoint
        >>> pts = [PlanPoint(name="E", generality=1.0, interference=0.0),
        ...        PlanPoint(name="P-r1-mu1", generality=0.0, interference=1.0, control=True)]
        >>> plan = FixPlan(points=pts, frontier=["E"], knee="E", floor=0.5, chosen="E")
        >>> c = frontier_chart(FixRecord.model_construct(plan=plan))
        >>> [(p["x"], p["y"]) for p in c["points"]]
        [(52.0, 16.0), (464.0, 256.0)]
        >>> c["floor_y"], c["points"][0]["role"], c["points"][1]["control"]
        (136.0, 'chosen, knee, frontier', True)
        >>> [label for _, label in c["x_ticks"]]
        ['0', '1']
    """
    plan = record.plan
    low, top = log_axis([p.interference for p in plan.points])
    span_x, span_y = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    def x(v: float) -> float:
        """The x of an interference value.

        Args:
            v: The interference.
        """
        return round(LEFT + span_x * math.log10(1 + v / low) / math.log10(1 + top / low), 1)

    def y(v: float) -> float:
        """The y of a generality value.

        Args:
            v: The generality.
        """
        return round(TOP + span_y * (1.0 - v), 1)

    points = chart_points(plan, x, y)
    line = sorted((p for p in points if p["frontier"]), key=lambda p: p["x"])
    decades = round(math.log10(top / low))
    # A decade tick too near 0 would print over the 0 label, so it is left out. The top is
    # a whole number of decades above the threshold. No tick is then exactly 30 px from 0,
    # and ">=" or ">" give the same ticks.
    decade_ticks = (low * 10.0**k for k in range(decades + 1))
    ticks = [0.0] + [t for t in decade_ticks if x(t) - LEFT >= 30]  # pragma: no mutate
    return {
        "width": WIDTH, "height": HEIGHT, "left": LEFT, "right": WIDTH - RIGHT,
        "top": TOP, "axis_y": HEIGHT - BOTTOM, "floor_y": y(plan.floor),
        "x_ticks": [(x(t), tick_label(t)) for t in ticks],
        "y_ticks": [(y(i / TICKS), i / TICKS) for i in range(TICKS + 1)],
        "line": " ".join(f"{p['x']},{p['y']}" for p in line),
        "points": points, "log": low < top,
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
    from openinterpretability.fix.settings import SUFFIXES, rungs_in

    if not views:
        return
    render(FIXES_INDEX, "fixes.html", groups=by_model(views))
    for view in views:
        names = [p.name for p in view.record.plan.points]
        render(view.href, "fix.html", view=view, frontier=frontier_chart(view.record),
               setting_rungs=rungs_in(names), setting_suffixes=SUFFIXES)  # fmt: skip
