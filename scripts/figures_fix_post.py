"""Draw the fix post's figures (posts/fix/media/), from measured data only.

There are three sources. One is the copy-family fix record. One is the results of
papers/explanation-guided-fixes/. The last is posts/fix/media/data.json, which
scripts/fix_post_data.py measures. No figure draws a value that these don't hold.

No point rests on colour alone: each kind of mark has its own shape or fill pattern.

Run it with ``uv run python scripts/figures_fix_post.py``. ``--check`` writes nothing, and
fails if a file differs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from explain_post_marks import END, _at, _end, _figure, _group, _token
from figures_explanation_fixes import _shape
from labinacan.figures.svg import WIDTH, Figure, Panel

ROOT = Path(__file__).parents[1]
MEDIA = ROOT / "posts/fix/media"
RECORD = ROOT / "wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T050717Z.json"
RESULTS = ROOT / "papers/explanation-guided-fixes/results.jsonl"
WEEK = "A week has seven days and a year has twelve"
LOW, HIGH = -4.0, 1.0  # the change axis, as log10 of the token KL
FLOOR = 0.8  # the least share of unseen mistakes that the chosen fix must correct
LEAST = 9  # a head gets a row when it is a top unit of this many answers, on either side
KINDS = (
    ("elsewhere", "circle", "open sneutral", "somewhere else"),
    ("explained", "triangle", "fc1 ring", "where the explanation points"),
    ("chosen", "diamond", "fc2 ring", "the fix we chose"),
)
REACH = (
    ("new_first", "new thing first, known thing second"),
    ("new_subject", "new thing second, known unit"),
    ("new_unit", "new thing second, new unit"),
)


def before_after(data: dict) -> str:
    """The top next tokens of the week prompt, on the base model and on the fixed model.

    Args:
        data: The measured data of the post, from data.json.
    """
    sides = (("Before", data["before"][WEEK]), ("After", data["after"][WEEK]))
    said = "; ".join(
        f"{name.lower()}: " + ", ".join(f"{_token(word)} {p:.1%}" for word, p in top)
        for name, top in sides
    )
    fig = _figure(
        "One patch later, a year has twelve months",
        f"“{WEEK}…” The model's top next tokens, before and after the fix. "
        "Solid bar: the right answer.",
        f"Two bar charts of the top next tokens of “{WEEK}”. {said}.",
        drawn=True,
    )
    # Both panels share one scale, so that a bar before compares with a bar after.
    width = (WIDTH - 60) / 2
    top = fig.body_top + 28
    for k, (name, tokens) in enumerate(sides):
        _group(fig, f"side{k}", END * k / 2)
        left = 20 + k * (width + 20)
        fig.text(left, top - 8, name, "head")
        panel = Panel(fig, (left + 76, top, width - 136, 4 * 30), (0, 1), (0, 1))
        panel.vertical(0, "axis")
        for i, (word, p) in enumerate(tokens):
            y = top + 30 * i
            length = panel.x(p) - panel.x(0)
            right = word == " months"
            fig.bar(panel.x(0), y + 5, length, 20, "fc1" if right else "fhatch")
            fig.text(panel.left - 8, y + 20, _token(word), "head" if right else "small", "end")
            shown = f"{p:.0%}" if p >= 0.01 else f"{p:.2%}"
            fig.text(panel.x(0) + length + 6, y + 20, shown, "small")
        _end(fig)
    fig.bottom = top + 4 * 30 + 4
    return fig.render()


def kind(setting: str, chosen: str) -> str:
    """How the site of a setting was chosen: by the explanation, or not.

    Args:
        setting: The name of the setting, such as ``B-r1-mu1`` or ``F-full+B-r1-mu1``.
        chosen: The name of the chosen setting.

    Examples:
        >>> [kind(s, "F-full+C-r1") for s in ("A-r1-mu1", "F-full+B-r1", "C-r1", "F-full+C-r1")]
        ['explained', 'explained', 'elsewhere', 'chosen']
    """
    if setting == chosen:
        return "chosen"
    guided = any(part.split("-")[0] in ("A", "B") for part in setting.split("+"))
    return "explained" if guided else "elsewhere"


def _legend(fig: Figure, y: float, entries) -> None:
    """One row of marks with their names.

    Args:
        fig: The figure to draw in.
        y: The baseline of the row.
        entries: The x position, shape, style and name of each mark.
    """
    for x, shape, style, name in entries:
        _shape(fig, shape, x + 5, y - 4, 5, style)
        fig.text(x + 17, y, name, "small")
    fig.bottom = y


def frontier(record: dict) -> str:  # long-function: one figure, drawn mark by mark
    """Each fix that the plan tried: the mistakes it corrects against what it changes.

    Args:
        record: The fix record, with its plan.
    """
    plan = record["plan"]
    points = {p["name"]: p for p in plan["points"]}
    chosen = points[plan["chosen"]]
    best = max((p for n, p in points.items() if kind(n, plan["chosen"]) == "explained"),
               key=lambda p: p["generality"])  # fmt: skip
    fig = _figure(
        "The best fixes were not where the explanation pointed",
        f"Each mark is one of the {len(points)} fixes we tried. Higher corrects more unseen "
        "mistakes. Further left changes less of everything else.",
        f"A scatter of {len(points)} fixes. The chosen fix corrects "
        f"{chosen['generality']:.0%} of unseen mistakes at a token KL of "
        f"{chosen['interference']:.4f}. The most general fix at the explanation's sites corrects "
        f"{best['generality']:.0%} at {best['interference']:.3f}.",
        drawn=True,
    )
    panel = Panel(fig, (70, fig.body_top + 28, 650, 290), (LOW, HIGH), (0, 1))
    panel.grid_y([0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
    for tick in range(int(LOW), int(HIGH) + 1):
        x = panel.x(tick)
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, f"{10.0**tick:g}", "small", "middle")
    panel.horizontal(FLOOR, "rule")
    fig.text(panel.left + 4, panel.y(FLOOR) - 5, "we wanted at least this", "small")
    fig.text(panel.left - 50, panel.top - 10, "share of unseen mistakes corrected", "small")

    def at(point: dict) -> tuple[float, float]:
        """The pixel position of a fix, with a change under the axis drawn at its left end.

        Args:
            point: The fix, with its generality and its interference.
        """
        change = math.log10(max(point["interference"], 10**LOW))
        return panel.x(change), panel.y(point["generality"])

    # The chosen fix comes last, so that no other mark covers it.
    for k, (name, shape, style, _) in enumerate(KINDS):
        _group(fig, f"k{k}", _at(k, len(KINDS)))
        for setting, point in points.items():
            if kind(setting, plan["chosen"]) == name:
                _shape(fig, shape, *at(point), 8 if name == "chosen" else 5, style)
        _end(fig)
    x, y = at(chosen)
    fig.text(x - 14, y + 4, "chosen", "head", "end")
    panel.x_title("change to ordinary text (token KL, log scale)")
    places = (20, 200, 450)
    _legend(fig, panel.top + panel.height + 60,
            [(x, *k[1:]) for x, k in zip(places, KINDS, strict=True)])  # fmt: skip
    return fig.render()


def heads(rows: list[dict]) -> str:
    """How many of the 50 answers each head carries, before and after the fix.

    Args:
        rows: The results of the paper, with their ``fixed_answer`` rows.
    """
    got = [r for r in rows if r["table"] == "fixed_answer"]
    total = next(r for r in got if r["unit"] == "summary")["prompts"]
    shown = [r for r in got if r["unit"] != "summary" and max(r["before"], r["after"]) >= LEAST]
    fig = _figure(
        "The fix built a new route instead of mending the old one",
        f"For {total} prompts: how many have this head among the five units that push the answer "
        "most. The patch changes the heads marked “edited”.",
        "; ".join(
            f"{r['unit']}{' (edited)' if r['edited'] else ''}: {r['before']} before, "
            f"{r['after']} after"
            for r in shown
        ),
    )
    # A line joins the two marks of a head, so the direction of its change is clear.
    n = len(shown)
    panel = Panel(fig, (150, fig.body_top + 16, 540, 26 * n), (0, total), (0, n))
    panel.grid_x([0, 10, 20, 30, 40, 50], 0)
    panel.x_title(f"prompts (of {total})")
    for i, r in enumerate(shown):
        y = panel.y(n - i - 0.5)
        fig.text(24, y + 4, r["unit"] + ("  edited" if r["edited"] else ""), "small")
        fig.line(panel.x(r["before"]), y, panel.x(r["after"]), y, "thin")
        _shape(fig, "circle", panel.x(r["before"]), y, 5, "open sc1")
        _shape(fig, "diamond", panel.x(r["after"]), y, 5, "fc2 ring")
    _legend(fig, panel.top + panel.height + 58, [
        (20, "circle", "open sc1", "before, on the wrong answer"),
        (300, "diamond", "fc2 ring", "after, on the right answer"),
    ])  # fmt: skip
    return fig.render()


def reach(rows: list[dict]) -> str:
    """The share of new mistakes that the fix corrects, by what is new in the prompt.

    Args:
        rows: The results of the paper, with their ``transfer`` rows.
    """
    failures = [r for r in rows if r["table"] == "transfer" and r["side"] == "failure"]
    got = {r["group"]: r for r in failures if r["arm"] == "patch"}
    fig = _figure(
        "It learned a list of answers, not the idea of a unit",
        "The share of mistakes corrected on facts that the fix never saw. A “unit” is a word such "
        "as legs, months or bits.",
        "; ".join(f"{name}: {got[g]['share']:.1%} of {got[g]['n']:,}" for g, name in REACH),
    )
    # The panel ends before the right edge, to leave room for the label of a full bar.
    panel = Panel(fig, (270, fig.body_top + 12, WIDTH - 350, 34 * len(REACH)), (0, 1), (0, 1))
    panel.vertical(0, "axis")
    for i, (group, name) in enumerate(REACH):
        y = panel.top + 34 * i
        length = panel.x(got[group]["share"]) - panel.x(0)
        fig.text(panel.left - 10, y + 21, name, "small", "end")
        fig.bar(panel.x(0), y + 6, length, 22, "fc1")
        fig.text(panel.x(0) + length + 6, y + 21, f"{got[group]['share']:.0%}", "head")
    fig.bottom = panel.top + panel.height + 4
    return fig.render()


def build() -> dict[str, str]:
    """Each figure's SVG text by its file name."""
    data = json.loads((MEDIA / "data.json").read_text(encoding="utf-8"))
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines()]
    return {
        "before-after.svg": before_after(data),
        "frontier.svg": frontier(record),
        "heads.svg": heads(rows),
        "reach.svg": reach(rows),
    }


def main() -> int:
    """Write the figures, or with ``--check`` fail if one differs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    stale = []
    for name, svg in build().items():
        path = MEDIA / name
        if not check:
            path.write_text(svg, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != svg:
            stale.append(name)
    if stale:
        print("stale: " + ", ".join(stale), file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
