"""The figures of papers/explanation-guided-fixes/README.md, from its results.jsonl (#7007).

Each setting has one colour and one shape by how its site was chosen, so that no point
rests on colour alone. The explanation's sites (A, B) are triangles. Sites chosen without
it are circles. The edits that train no weights (E, F, G, H) are squares. The nulls (D, P)
are open grey circles. A two-arm stack (#5220) is an open diamond.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel
from figures_random_change_keep import _mark

from openinterpretability.interference.fisher import spearman

CYCLE = "10s"
LABEL_CHAR = 6.2  # the mean width of a character of a small label, in pixels
LOG_LOW, LOG_HIGH = -4.0, 1.0  # the token KL axis, as log10: 1e-4 to 10 nats (layer0 is at 1.05)
GROUPS = (
    ("edit", "square", "fc3 ring", "no-gradient edit or prompt (E, F, G, H)"),
    ("free", "circle", "fc2 ring", "site or arm chosen without the explanation"),
    ("guided", "triangle", "fc1 ring", "the explanation's site (A, B)"),
    ("null", "circle", "open sneutral", "null: random heads (D), placebo (P)"),
    ("stack", "diamond", "open sc2", "two-arm stack: MEMIT (F-full) + a later arm"),
)  # fmt: skip
NAMES = {"A": "copy heads (A)", "B": "fact-layer MLPs (B)", "C": "every MLP (C)",
         "D": "random heads (D)", "P": "placebo (P)", "mlp-early": "early MLPs",
         "heads-all": "random heads", "heads-early": "random early heads",
         "F-rfull": "closed-form edit (F)"}  # fmt: skip


def group(setting: str) -> str:
    """The group of a setting, by how its site was chosen.

    Args:
        setting: The setting, such as ``B-r1-mu1``, ``F-full`` or ``F-full+heads-all-r1-mu1``.

    Returns:
        ``edit``, ``free``, ``guided``, ``null``, or ``stack`` for a stack's setting or draft.

    Examples:
        >>> [group(s) for s in ("E", "F-alpha-r1", "G", "H", "B-r4-gated", "A-r1-mu1")]
        ['edit', 'edit', 'edit', 'edit', 'guided', 'guided']
        >>> [group(s) for s in ("D-r1-mu1", "P-r4-mu1", "layer3-mu1", "F-full+heads-all-r1-mu1",
        ...                     "heads-all-r1-f0-s0-mu1-on-F-full-stack")]
        ['null', 'null', 'free', 'stack', 'stack']
    """
    if "+" in setting or "-on-" in setting:
        return "stack"
    head = setting.split("-")[0]
    if head in ("E", "F", "G", "H"):
        return "edit"
    if head in ("A", "B"):
        return "guided"
    return "null" if head in ("D", "P") else "free"


def label(draft: str) -> str:
    """A reader's name for a report's draft.

    Args:
        draft: The draft, such as ``C-r1-f0-s0-mu1`` or
            ``heads-all-r1-f0-s0-mu1-on-F-full-stack``.

    Returns:
        The site's name and the rank.

    Examples:
        >>> label("mlp-early-r4-f0-s0-mu1"), label("F-rfull-f0-s0-mu1")
        ('early MLPs, rank 4', 'closed-form edit (F)')
        >>> label("heads-all-r1-f0-s0-mu1-on-F-full-stack")
        'MEMIT + random heads, rank 1'
    """
    head, rank = draft.split("-f0-")[0].rsplit("-r", 1)
    if head == "F":
        return NAMES["F-rfull"]
    name = f"{NAMES[head]}, rank {rank}"
    return f"MEMIT + {name}" if "-on-F-full-stack" in draft else name


def _shape(fig: Figure, shape: str, x: float, y: float, size: float, style: str) -> None:
    """One mark: a circle, a triangle, a square or a diamond.

    Args:
        fig: The figure.
        shape: ``circle``, ``triangle``, ``square`` or ``diamond``.
        x: The mark's centre, in pixels.
        y: The mark's centre, in pixels.
        size: The mark's radius, in pixels.
        style: The mark's CSS classes.
    """
    if shape == "circle":
        fig.dot(x, y, size, style)
    elif shape == "triangle":
        h = size * 1.2
        fig.path([(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)], style, close=True)
    elif shape == "diamond":
        h = size * 1.25
        fig.path([(x, y - h), (x + h, y), (x, y + h), (x - h, y)], style, close=True)
    else:
        h = size * 0.9
        fig.path([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)], style,
                 close=True)  # fmt: skip


def _log(value: float) -> float:
    """The log10 of a token KL, clipped to the axis.

    Args:
        value: The token KL, in nats.
    """
    return min(max(math.log10(max(value, 1e-9)), LOG_LOW), LOG_HIGH)


def _legend(fig: Figure, y: float) -> None:
    """Each group's mark and name, two to a row.

    Args:
        fig: The figure.
        y: The first row's baseline, in pixels.
    """
    for i, (_, shape, style, name) in enumerate(GROUPS):
        x, row = 20.0 + 370 * (i % 2), y + 18 * (i // 2)
        _shape(fig, shape, x + 5, row - 4, 5, style)
        fig.text(x + 15, row, name, "small")
    fig.bottom = y + 18 * ((len(GROUPS) - 1) // 2)


def _frontier_title(chosen: dict, settings: list[dict]) -> list[str]:
    """The title of Figure 1: does a frontier fix beat every fix at the explanation's sites?

    Args:
        chosen: The chosen setting's row.
        settings: Every setting's row.

    Returns:
        The two lines of the title.
    """
    guided = [r for r in settings if group(r["setting"]) == "guided"]

    def beats_all(row: dict) -> bool:
        """True when ``row`` beats every guided setting on both axes.

        Args:
            row: One setting row.
        """
        return all(row["generality"] > g["generality"] and row["interference"] < g["interference"]
                   for g in guided)  # fmt: skip

    if beats_all(chosen):
        site = NAMES[chosen["setting"].rsplit("-r", 1)[0]]
        return [f"A fix at {site} beats every fix", "at the explanation's sites on both axes"]
    winners = [r for r in settings if r.get("frontier") and not r.get("control") and beats_all(r)]
    if winners:
        best = min(winners, key=lambda r: r["interference"])
        part = best["setting"].split("+")[-1].rsplit("-r", 1)[0]
        prefix = "MEMIT + " if "+" in best["setting"] else "A fix at "
        return [f"{prefix}{NAMES[part]} beats every fix", "at the explanation's sites on both axes"]
    return ["No fix beats the best fix at the explanation's sites", "on both axes"]


def frontier(rows: list[dict]) -> Figure:
    """Generality against token KL for every setting, with the frontier and the choice.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The groups appear in turn, then the frontier.
    """
    settings = [r for r in rows if r["table"] == "setting"]
    chosen = next(r for r in settings if r["chosen"])
    guided = max((r for r in settings if group(r["setting"]) == "guided"),
                 key=lambda r: r["generality"])  # fmt: skip
    fig = Figure(
        _frontier_title(chosen, settings),
        ["Each mark is one fix setting, averaged over 2 folds of wordings (and 3 replicates "
         "where trained).",
         "The line joins the settings that no other setting beats on both axes."],
        f"{len(settings)} settings. The chosen fix, {chosen['setting']}, fixes "
        f"{chosen['generality']:.2f} of the unseen failures at a token KL of "
        f"{chosen['interference']:.3f}. The best setting at the explanation's sites, "
        f"{guided['setting']}, fixes {guided['generality']:.2f} at "
        f"{guided['interference']:.3f}.",
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 650, 300), (LOG_LOW, LOG_HIGH), (0, 1))
    panel.grid_y([0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
    for tick in range(int(LOG_LOW), int(LOG_HIGH) + 1):
        x = panel.x(tick)
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, f"{10.0**tick:g}", "small", "middle")
    panel.horizontal(0.8, "dip")
    fig.text(panel.left + 4, panel.y(0.8) - 5, "floor 0.8", "small")
    front = sorted((r for r in settings if r["frontier"]), key=lambda r: r["interference"])
    fig.path([(panel.x(_log(r["interference"])), panel.y(r["generality"])) for r in front],
             "line sneutral front")  # fmt: skip
    for i, (name, shape, style, _) in enumerate(GROUPS):
        for r in settings:
            if group(r["setting"]) == name:
                x, y = panel.x(_log(r["interference"])), panel.y(r["generality"])
                _shape(fig, shape, x, y, 7 if r["chosen"] else 5, f"{style} g{i}")
        fig.motion += reveal(f"g{i}", 8 + 18 * i, CYCLE)
    fig.motion += reveal("front", 80, CYCLE)
    knee = next((r for r in settings if r["knee"] and not r["chosen"]), None)
    _annotate(fig, panel, chosen, guided, knee)
    fig.text(panel.left - 52, panel.top - 8, "share of unseen failures fixed", "small")
    panel.x_title("token KL from the base model on ordinary text (nats, log scale)")
    _legend(fig, panel.top + panel.height + 60)
    return fig


def _annotate(fig: Figure, panel: Panel, chosen: dict, guided: dict, knee: dict | None) -> None:
    """Name the chosen setting, the knee, and the best setting at the explanation's sites.

    Args:
        fig: The figure.
        panel: The frontier's panel.
        chosen: The chosen setting's row.
        guided: The best guided setting's row.
        knee: The knee's row, or None when the knee is the chosen setting.
    """
    if knee:
        x, y = panel.x(_log(knee["interference"])), panel.y(knee["generality"])
        fig.text(x - 6, y - 12, f"knee: {knee['setting']}", "small front", "end")
    x, y = panel.x(_log(chosen["interference"])), panel.y(chosen["generality"])
    # Level with the mark, so that it clears the knee's label above it.
    fig.text(x - 14, y + 4, f"chosen: {chosen['setting']}", "small front", "end")
    x, y = panel.x(_log(guided["interference"])), panel.y(guided["generality"])
    low = panel.y(0.7)  # an empty band between the low-rank fits and the edits
    fig.line(x + 2, y + 7, x + 60, low - 10, "grid g2")
    fig.text(x + 62, low - 4, f"best at the explanation's sites: {guided['setting']}",
             "small g2")  # fmt: skip


def reports(rows: list[dict]) -> Figure:
    """The poles that each fix flips, against the poles its matched random change flips.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    reps = sorted((r for r in rows if r["table"] == "report"), key=lambda r: r["flipped"])
    worse = sorted(r["flipped"] - r["flipped_random"] for r in reps
                   if r["flipped"] > r["flipped_random"])  # fmt: skip
    by = (f"{worse[0]} to {worse[-1]} of them" if len(worse) > 1
          else f"{worse[0]} of them" if worse else "none")  # fmt: skip
    poles = reps[0]["poles"]
    top = max(max(r["flipped"], r["flipped_random"]) for r in reps)
    high = 20 * math.ceil(top / 20)
    fig = Figure(
        [f"{len(worse)} of {len(reps)} fixes flip more explained neurons than a random change "
         "at the same",
         f"sites, by {by}"],
        [f"Each row is one fix's interference report on the {poles} neuron poles whose "
         "explanation",
         "passed our adversarial review. A circle is the fix, a triangle its matched random "
         "change."],
        "; ".join(f"{label(r['draft'])}: {r['flipped']} flipped by the fix, "
                  f"{r['flipped_random']} by the random change" for r in reps),
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 24, 470, 32 * len(reps)), (0, high),
                  (0, len(reps)))  # fmt: skip
    panel.grid_x(list(range(0, high + 1, 20)), 0)
    for i, r in enumerate(reps):
        y = panel.y(len(reps) - i - 0.5)
        fig.text(20, y + 4, label(r["draft"]), "small")
        fig.line(panel.x(r["flipped"]), y, panel.x(r["flipped_random"]), y, "grid")
        _mark(fig, "random", panel.x(r["flipped_random"]), y, 5, "fneutral")
        _mark(fig, "instruct", panel.x(r["flipped"]), y, 6, "fc2 ring")
    panel.x_title(f"explained poles that fail their test prompts (of {poles})")
    return fig


def traffic(rows: list[dict]) -> Figure:
    """The traffic map's prediction for each fix, against the poles that it flips.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    pts = [r for r in rows if r["table"] == "traffic"]
    rho = spearman([r["predicted"] for r in pts], [r["flipped"] for r in pts])
    high_x = max(r["predicted"] for r in pts) * 1.1
    top = max(r["flipped"] for r in pts)
    high_y = 20 * math.ceil(top / 20)
    fig = Figure(
        ["The traffic map's prediction ranks the fixes' flips",
         f"with a Spearman correlation of {rho:.2f}"]
        if rho is not None else ["The traffic map's prediction against the fixes' flips"],
        ["Each mark is one fix. The prediction sums each changed site's traffic times the "
         "size",
         "of the change there."],
        "; ".join(f"{label(r['draft'])}: predicted {r['predicted']:.1f}, "
                  f"{r['flipped']} flipped" for r in pts),
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 560, 260), (0, high_x), (0, high_y))
    step = 10 ** math.floor(math.log10(high_x))
    step /= 5 if high_x / step < 3 else 1  # at least three ticks
    panel.grid_x([round(step * i, 6) for i in range(int(high_x // step) + 1)], 0)
    panel.grid_y(list(range(0, high_y + 1, 20)), 0)
    marks = [(panel.x(r["predicted"]), panel.y(r["flipped"])) for r in pts]
    placed = [(x - 6, x + 6, y + 4) for x, y in marks]  # each mark or label: left, right, baseline
    for r, (x, y) in sorted(zip(pts, marks, strict=True), key=lambda p: p[1][1]):
        _, shape, style, _ = GROUPS[_index(r["draft"])]
        _shape(fig, shape, x, y, 5, style)
        text = label(r["draft"])
        width = LABEL_CHAR * len(text)
        sides = [x + 9, x - 9 - width]  # right of the mark, then left of it
        if r["predicted"] > high_x / 2:  # a label in the right half goes left of its mark first
            sides.reverse()
        left, base = _free(placed, sides, width, y + 4)
        placed.append((left, left + width, base))
        fig.text(left, base, text, "small")
    fig.text(panel.left - 52, panel.top - 8, "explained poles flipped", "small")
    panel.x_title("predicted disturbance (traffic times the norm of the change)")
    return fig


def _free(placed: list[tuple[float, float, float]], sides: list[float], width: float,
          base: float) -> tuple[float, float]:  # fmt: skip
    """The first place for a label that clears every placed mark and label.

    Each side is tried at the mark's baseline, then each side again 12 pixels lower, and so
    on.

    Args:
        placed: Each placed mark or label, as its left edge, right edge and baseline.
        sides: The label's left edge on each side of its mark, in order of preference.
        width: The label's width, in pixels.
        base: The label's baseline beside its mark, in pixels.

    Returns:
        The label's left edge and baseline.

    Examples:
        >>> _free([(0, 50, 10)], [10, 100], 30, 10), _free([(0, 200, 10)], [10], 30, 10)
        ((100, 10), (10, 22))
    """
    while True:
        for left in sides:
            if not any(a < left + width and left < b and abs(base - c) < 12
                       for a, b, c in placed):  # fmt: skip
                return left, base
        base += 12


def _index(draft: str) -> int:
    """The index in :data:`GROUPS` of a draft's group.

    Args:
        draft: The draft, such as ``C-r1-f0-s0-mu1``.
    """
    name = group(draft)
    return next(i for i, (g, _, _, _) in enumerate(GROUPS) if g == name)


TRANSFER_GROUPS = (
    ("new_first", "new first fact, family's second fact"),
    ("new_subject", "new subject, a family unit"),
    ("new_unit", "a unit the family never uses"),
    ("single", "second clause alone"),
)  # fmt: skip
TRANSFER_ARMS = (  # arm, shape, style, offset (rows), name
    ("null", "triangle", "open sneutral", -0.22, "matched random change (min to max of 5)"),
    ("patch", "circle", "fc2 ring", 0.0, "the fixed patch"),
    ("refit", "diamond", "open sc2", 0.22, "the widened refit"),
)  # fmt: skip


def transfer(rows: list[dict]) -> Figure:
    """The share right of the fixed patch, its null and the widened refit, by group (#13748).

    Args:
        rows: The paper's results, with ``transfer`` rows.

    Returns:
        The figure: failures repaired on the left, right answers kept on the right.
    """
    got = {(r["arm"], r["group"], r["side"]): r for r in rows if r["table"] == "transfer"}
    arms = [a for a in TRANSFER_ARMS if any(k[0] == a[0] for k in got)]
    share = {k: v["share"] for k, v in got.items()}
    fig = Figure(
        [f"The copy patch fixes {share[('patch', 'new_subject', 'failure')]:.0%} of new "
         "subjects with a family unit, and "
         f"{share[('patch', 'new_unit', 'failure')]:.0%} with a new unit"],
        ["Each row is a group of prompts that the fix never saw. A line is a 95% interval "
         "(for the null, its range).",
         "Left: base-model failures answered right. Right: base-model right answers kept."],
        "; ".join(f"{name}: patch repairs {share[('patch', g, 'failure')]:.2f} and keeps "
                  f"{share[('patch', g, 'keep')]:.2f}"
                  for g, name in TRANSFER_GROUPS if ("patch", g, "keep") in share),
    )  # fmt: skip
    n = len(TRANSFER_GROUPS)
    for col, (side, head) in enumerate((("failure", "failures repaired"),
                                         ("keep", "right answers kept"))):  # fmt: skip
        panel = Panel(fig, (250 + 240 * col, fig.body_top + 30, 210, 44 * n), (0, 1), (0, n))
        panel.grid_x([0, 0.5, 1.0], 1)
        panel.head(head)
        for i, (g, name) in enumerate(TRANSFER_GROUPS):
            centre = n - i - 0.5
            if col == 0:
                fig.text(20, panel.y(centre) + 4, name, "small")
            for arm, shape, style, offset, _ in arms:
                r = got.get((arm, g, side))
                if r is None:
                    continue
                y = panel.y(centre + offset)
                fig.line(panel.x(r["lo"]), y, panel.x(r["hi"]), y, "grid")
                _shape(fig, shape, panel.x(r["share"]), y, 4.5, style)
    y = fig.bottom + 50
    for i, (_, shape, style, _, name) in enumerate(arms):
        x = 20.0 + 240 * i
        _shape(fig, shape, x + 5, y - 4, 4.5, style)
        fig.text(x + 15, y, name, "small")
    fig.bottom = y
    return fig


ADDITION_PARTS = (  # part, shape, style, name
    ("core", "square", "fc2 ring", "core: the a + b table, sure operands"),
    ("write", "square", "fc2 ring", "write adapter, with the right sum read"),
    ("read", "square", "fc2 ring", "read adapter: both operands right"),
    ("gate", "square", "fc2 ring", "gate opens at the answer slot"),
    ("patch", "circle", "fc2 ring", "whole patch"),
    ("ungated", "circle", "open sc2", "whole patch, gate forced open"),
    ("null-table", "triangle", "open sneutral", "null: shuffled core (5 seeds)"),
    ("null-write", "triangle", "open sneutral", "null: random write rows (5 seeds)"),
    ("base", "diamond", "open sneutral", "base model"),
)  # fmt: skip


def addition(rows: list[dict]) -> Figure:
    """Each part of the compiled addition skill, on train and held-out phrasings (#13748).

    Args:
        rows: The paper's results, with ``addition`` rows.

    Returns:
        The figure: one panel for each split, one row for each part.
    """
    got = {(r["part"], r["split"]): r for r in rows if r["table"] == "addition"}
    share = {k: v["share"] for k, v in got.items()}
    fig = Figure(
        ["The written core is right on all 100 pairs, but on new phrasings the whole",
         f"patch gets {share[('patch', 'heldout')]:.0%} right: the read adapter reads "
         f"{share[('read', 'heldout')]:.0%}, the write adapter {share[('write', 'heldout')]:.0%}"],
        ["Each row is one part of the patch, measured alone; the last rows are the whole "
         "patch and its controls.",
         "A line is a 95% interval (for a null, the range of its seeds). Right: phrasings "
         "that the fit never saw."],
        "; ".join(f"{name}: train {share[(p, 'train')]:.2f}, held-out "
                  f"{share[(p, 'heldout')]:.2f}"
                  for p, _, _, name in ADDITION_PARTS
                  if (p, "train") in share and (p, "heldout") in share),
    )  # fmt: skip
    n = len(ADDITION_PARTS)
    for col, (split, head) in enumerate((("train", "16 train phrasings"),
                                          ("heldout", "8 held-out phrasings"))):  # fmt: skip
        panel = Panel(fig, (290 + 250 * col, fig.body_top + 30, 195, 30 * n), (0, 1), (0, n))
        panel.grid_x([0, 0.5, 1.0], 1)
        panel.head(head)
        for i, (part, shape, style, name) in enumerate(ADDITION_PARTS):
            centre = n - i - 0.5
            if col == 0:
                fig.text(20, panel.y(centre) + 4, name, "small")
            r = got.get((part, split))
            if r is None:
                continue
            y = panel.y(centre)
            fig.line(panel.x(r["lo"]), y, panel.x(r["hi"]), y, "grid")
            _shape(fig, shape, panel.x(r["share"]), y, 4.5, style)
    fig.bottom += 20
    return fig


FIXED_LEAST = 9  # a head gets a row when it is a top unit of this many prompts, on either side


def fixed_answer(rows: list[dict]) -> Figure:
    """How many answers each head carries, before and after the fix (#5240).

    Args:
        rows: The paper's results, with ``fixed_answer`` rows.

    Returns:
        The figure: one row per head, an open circle before and a filled diamond after.
    """
    got = [r for r in rows if r["table"] == "fixed_answer"]
    summary = next(r for r in got if r["unit"] == "summary")
    heads = [r for r in got if r is not summary and max(r["before"], r["after"]) >= FIXED_LEAST]
    total, n = summary["prompts"], len(heads)
    fig = Figure(
        [f"After the fix, {heads[0]['after']} of {total} answers run through one head that "
         "the fix edits"],
        ["Each row is an attention head. The marks count the prompts that have it among their "
         "five strongest units.",
         "The fix edits the heads marked \u201cedited\u201d."],
        "; ".join(f"head {r['unit'][1:].replace('/H', '.')}"
                  f"{' (edited)' if r['edited'] else ''}: {r['before']} before, "
                  f"{r['after']} after" for r in heads),
    )  # fmt: skip
    panel = Panel(fig, (150, fig.body_top + 20, 540, 26 * n), (0, total), (0, n))
    panel.grid_x([0, 10, 20, 30, 40, 50], 0)
    panel.x_title("prompts (of 50)")
    for i, r in enumerate(heads):
        y = panel.y(n - i - 0.5)
        name = r["unit"][1:].replace("/H", ".")
        fig.text(20, y + 4, f"{name}  edited" if r["edited"] else name, "small")
        fig.line(panel.x(r["before"]), y, panel.x(r["after"]), y, "line sneutral")
        _shape(fig, "circle", panel.x(r["before"]), y, 5, "open sc1")
        _shape(fig, "diamond", panel.x(r["after"]), y, 5, "fc2 ring")
    y = panel.top + panel.height + 58
    for x, shape, style, name in ((20, "circle", "open sc1", "before the fix (the wrong copy)"),
                                  (280, "diamond", "fc2 ring", "after the fix (the right unit)")):  # fmt: skip
        _shape(fig, shape, x + 5, y - 4, 5, style)
        fig.text(x + 17, y, name, "small")
    fig.bottom = y
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    out = {"frontier.svg": frontier(rows), "reports.svg": reports(rows),
           "traffic.svg": traffic(rows)}  # fmt: skip
    if any(r["table"] == "transfer" for r in rows):
        out["transfer.svg"] = transfer(rows)
    if any(r["table"] == "addition" for r in rows):
        out["addition.svg"] = addition(rows)
    if any(r["table"] == "fixed_answer" for r in rows):
        out["fixed-answer.svg"] = fixed_answer(rows)
    return out
