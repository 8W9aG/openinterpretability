"""Draw paired ARC corrections and the two development searches."""

from figure_motion import counter, reveal
from figure_svg import Figure


def transfer(data):
    """Compare only items wrong in both forms before the edit.

    Args:
        data: Frozen paired evaluation records.
    """
    word = data["word"]
    start = data["target"]["n"] - word["n"]
    original = data["target"]["before"][start:]
    missed = [i for i, a in enumerate(original) if a == word["before"][i] == "0"]
    fig = Figure(
        ["One in five corrections survives a change in wording"],
        [f"Pythia-70M   /   {len(missed):,} ARC-Easy questions missed twice before editing"],
        "The edit corrected 1,099 originals and 227 revised questions.",
    )
    # Use the same denominator and scale for both rows.
    for i, (label, hits) in enumerate(
        [("Fitted wording", data["target"]["after"][start:]), ("Revised wording", word["after"])]
    ):
        y = fig.body_top + 34 + i * 94
        count = sum(int(hits[j]) for j in missed)
        fig.text(22, y, label, "head")
        fig.text(738, y, f"{count:,} correct    /    {count / len(missed):.1%}", "head", "end")
        fig.line(22, y + 46, 738, y + 46, "axis")
        width = 716 * count / len(missed)
        fig.bar(22, y + 11, width, 30, "fc1")
        if count < len(missed):
            fig.text(34 + width, y + 30, f"{len(missed) - count:,} still wrong", "head")
    fig.bottom = y + 43
    fig.text(
        22, y + 70, "Bar length gives the share corrected on the same set of questions.", "sub"
    )
    return fig


def search(first, second):
    """Count complete fits and complete fits with no losses in each search.

    Args:
        first: Unconstrained edits and control.
        second: Projected edits and control.
    """
    fig = Figure(
        ["Projection preserved seven complete fits and removed their losses"],
        ["Each column shows fitted errors and nearby losses for one edit."],
        "Seven complete fits lost no nearby answers after projection.",
    )
    fig.motion += reveal("projected", 45, "6s")
    for j, (cls, css) in enumerate(counter("round", [0, 45], "6s")):
        fig.motion += css
        fig.text(734, fig.body_top + 16, f"Search {j + 1} of 2", "small " + cls, "end")
    # Match configurations across searches even when their ranks change.
    keys = sorted((r["seeds"], r["shift"]) for r in first if r["seeds"])
    for j, label in enumerate(["162630", "Combined", "162631", "162632"]):
        fig.text(262 + 134 * j, fig.body_top + 43, label, "head", "middle")
    for i, (seeds, shift) in enumerate(keys):
        x = 220 + 44 * i + 2 * (i // 3)
        fig.text(x, fig.body_top + 63, f"{shift:+.1f}", "small", "middle")
        for j, rows in enumerate([first, second]):
            row = next(r for r in rows if (r["seeds"], r["shift"]) == (seeds, shift))
            scores = row["scores"]
            errors = scores["target"]["n"] - scores["target"]["right"]
            y = fig.body_top + 104 + 101 * j
            style = ["", " projected"][j]
            for k, n in enumerate((errors, scores["near"]["lost"])):
                fig.text(x, y + 29 * k, str(n), ("head" if n else "small") + style, "middle")
    for j, label in enumerate(["Initial", "After projection"]):
        y = fig.body_top + 104 + 101 * j
        fig.line(22, y - 25, 738, y - 25, "axis")
        fig.text(22, y, label, "head")
        fig.text(184, y, "Errors", "small", "end")
        fig.text(184, y + 29, "Losses", "small", "end")
    fig.bottom = y + 35
    fig.text(
        22,
        y + 61,
        "Columns group edits by seed and bias shift. Combined uses all three seeds.",
        "sub",
    )
    return fig


def build(rows):
    """Read the archived selection and evaluation.

    Args:
        rows: Three records in run order.
    """
    return {
        "transfer.svg": transfer(rows[2]["evaluation"]),
        "search.svg": search(rows[0]["initial"], rows[1]["projected"]),
    }
