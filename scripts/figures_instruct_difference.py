"""The figure and summary of papers/instruct-difference, drawn from its results (#5140)."""

import functools
import math
import random
import statistics

from figure_svg import Figure, Panel

DESIGNS = {"into_instruct": "base", "into_base": "none"}  # each design's reference condition
BOOT, SEED = 1000, 0


def _kl(rows: list[dict], design: str) -> dict:
    """``(layer, condition) -> {conversation: (all, early)}`` for one design.

    Args:
        rows: The results.
        design: ``into_instruct`` or ``into_base``.

    Returns:
        The KL of each conversation, by layer and condition.
    """
    out: dict = {}
    for r in rows:
        if r.get("table") == "kl" and r["design"] == design:
            out.setdefault((r["layer"], r["condition"]), {})[r["conversation"]] = r["kl"]
    return out


def share(kl: dict, ref: dict, convs: list[int], which: int) -> float:
    """The share of the reference KL that a condition removes, pooled over ``convs``.

    Args:
        kl: The condition's KL by conversation.
        ref: The reference condition's KL by conversation.
        convs: The conversations to pool.
        which: 0 for every response token, 1 for response tokens 2 to 10.

    Returns:
        ``1 - mean(kl) / mean(ref)``.

    Examples:
        >>> share({0: (1.0, 0), 1: (1.0, 0)}, {0: (2.0, 0), 1: (2.0, 0)}, [0, 1], 0)
        0.5
    """
    return 1 - sum(kl[c][which] for c in convs) / sum(ref[c][which] for c in convs)


@functools.cache
def _draws(convs: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """The :data:`BOOT` bootstrap draws of ``convs``, from a new random source of :data:`SEED`.

    Every condition of a design and layer has the same conversations, so it gets the same
    draws. The cache makes them once, not once for each condition (#11991).

    Args:
        convs: The conversations, in order.

    Returns:
        Each draw, with as many conversations as ``convs``.
    """
    rng = random.Random(SEED)
    return tuple(tuple(rng.choice(convs) for _ in convs) for _ in range(BOOT))


def summary(rows: list[dict], which: int = 0) -> list[dict]:
    """For each design and layer, the share that each condition removes, with a 95% interval.

    The intervals resample the conversations (:data:`BOOT` draws, seed :data:`SEED`). The
    random poles' share is the mean of their draws.

    Args:
        rows: The results.
        which: 0 for every response token, 1 for response tokens 2 to 10.

    Returns:
        One row per design, layer and condition.
    """
    out = []
    for design, reference in DESIGNS.items():
        kl = _kl(rows, design)
        layers = sorted({layer for layer, _ in kl if layer is not None})
        for layer in layers:
            ref = kl[(None if design == "into_base" else layer, reference)]
            convs = sorted(ref)
            names = sorted({c for la, c in kl if la == layer and c != reference})
            draws = [n for n in names if n.startswith("random")]
            for name in [n for n in names if not n.startswith("random")] + ["random"]:
                group = draws if name == "random" else [name]

                def value(cs, group=group, ref=ref, kl=kl, layer=layer):
                    """Return the mean KL share removed across ``group`` for ``cs``.

                    Args:
                        cs: Conversation indices to pool.
                        group: Condition names to average across.
                        ref: Reference condition KL by conversation.
                        kl: KL values by ``(layer, condition)``.
                        layer: Layer index to evaluate.
                    """
                    return sum(share(kl[(layer, g)], ref, cs, which) for g in group) / len(group)

                boots = sorted(value(draw) for draw in _draws(tuple(convs)))
                out.append({"design": design, "layer": layer, "condition": name,
                            "share": value(convs), "low": boots[int(0.025 * BOOT)],
                            "high": boots[int(0.975 * BOOT) - 1]})  # fmt: skip
    return out


def _lines(panel: Panel, rows: list[dict], design: str) -> None:
    """The VERIFIED and random shares by layer, each labelled at its end.

    Args:
        panel: The panel.
        rows: The summary rows.
        design: The design.
    """
    styles = {"verified": "curve", "random": "line sneutral dash"}
    labels = {"verified": "passing poles", "random": "random poles"}
    ends = []
    for name, cls in styles.items():
        own = sorted((r for r in rows if r["design"] == design and r["condition"] == name),
                     key=lambda r: r["layer"])  # fmt: skip
        if name == "verified":
            upper = [(panel.x(r["layer"]), panel.y(r["high"])) for r in own]
            lower = [(panel.x(r["layer"]), panel.y(r["low"])) for r in reversed(own)]
            panel.figure.shaded(upper + lower, "fwash", 0.9)
        panel.curve([r["layer"] for r in own], [r["share"] for r in own], cls)
        ends.append((panel.y(own[-1]["share"]), labels[name]))
    last = -1e9
    for y, label in sorted(ends):  # top to bottom, 13 px apart so labels don't overlap
        y = max(y + 4, last + 13)
        panel.figure.text(panel.x(23) + 6, y, label, "small")
        last = y


def figure(rows: list[dict]) -> Figure:
    """The share of the base-to-instruct KL that each layer's poles carry, in each design.

    Args:
        rows: The results.

    Returns:
        The figure.
    """
    found = summary(rows)
    fig = Figure(
        ["Each layer's passing poles carry little of the base-to-instruct difference"],
        [
            "The share of the KL from Qwen2.5-0.5B-Instruct that patching one layer's poles",
            "removes, over every response token, by layer. Left: the instruct model with that",
            "layer at its base activation, except the patched poles. Right: the base model with",
            "the patched poles at their instruct activation. The band is the passing poles'",
            "95% interval. The panels' scales differ.",
        ],
        "Two line charts over 24 layers: the share of the KL that passing poles and as many "
        "random poles remove. Both stay within about 2% of zero at every layer.",
    )
    fig.motion += ".dash{stroke-dasharray:6 4}"
    for left, design, head in ((64, "into_instruct", "Into the instruct model"),
                               (440, "into_base", "Into the base model")):  # fmt: skip
        shown = [
            r for r in found if r["design"] == design and r["condition"] in ("verified", "random")
        ]
        low, high = min(r["low"] for r in shown), max(r["high"] for r in shown)
        step = 0.01 if high - low > 0.01 else 0.002  # a tick every 1 or 0.2 points of share
        low, high = step * math.floor(low / step), step * math.ceil(high / step)
        panel = Panel(fig, (left, fig.body_top + 28, 220, 230), (0, 23), (low, high))
        panel.head(head)
        panel.grid_x((0, 6, 12, 18, 23), places=0)
        ticks = [round(low + k * step, 4) for k in range(round((high - low) / step) + 1)]
        panel.grid_y(ticks, places=3 if step < 0.01 else 2)
        panel.horizontal(0.0, "dip")
        panel.x_title("layer")
        _lines(panel, found, design)
    fig.bottom = fig.body_top + 28 + 230 + 36
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: The results.

    Returns:
        The figures.
    """
    return {"layers.svg": figure(rows)}


def _cell(row: dict) -> str:
    """A share in percent, with its interval.

    Args:
        row: A summary row.

    Returns:
        For example ``+0.60 (+0.37 to +0.90)``.

    Examples:
        >>> _cell({"share": 0.006, "low": 0.0037, "high": 0.009})
        '+0.60 (+0.37 to +0.90)'
    """
    return f"{row['share'] * 100:+.2f} ({row['low'] * 100:+.2f} to {row['high'] * 100:+.2f})"


def headline(rows: list[dict]) -> dict:
    """The numbers that the paper's prose quotes, from the results.

    Args:
        rows: The results.

    Returns:
        By design: the median share of the passing poles, of the random poles, and of the whole
        layer (``into_base`` only); the count of layers where the other-prompt share is below
        zero, and where the passing poles' interval lies wholly above or below the random
        poles' share; the largest passing share and its layer; the median KL with one layer at
        its base (``into_instruct``) and the layers' count.
    """
    by = {(r["design"], r["layer"], r["condition"]): r for r in summary(rows)}
    out: dict = {}
    for design in DESIGNS:
        layers = sorted({layer for d, layer, _ in by if d == design and layer is not None})
        shares = {c: [by[(design, la, c)]["share"] for la in layers]
                  for c in ("verified", "random", "other")}  # fmt: skip
        got = {f"median_{c}": statistics.median(v) for c, v in shares.items()}
        if design == "into_base":
            got["median_all"] = statistics.median(by[(design, la, "all")]["share"] for la in layers)
        verified = [by[(design, la, "verified")] for la in layers]
        got["layers"] = len(layers)
        got["other_below_zero"] = sum(v < 0 for v in shares["other"])
        got["above_random"] = sum(
            r["low"] > x for r, x in zip(verified, shares["random"], strict=True)
        )
        got["below_random"] = sum(
            r["high"] < x for r, x in zip(verified, shares["random"], strict=True)
        )
        top = max(range(len(layers)), key=lambda k: shares["verified"][k])
        got["max_verified"], got["max_layer"] = shares["verified"][top], layers[top]
        out[design] = got
    kl = _kl(rows, "into_instruct")
    layers = sorted({layer for layer, _ in kl})
    out["median_base_kl"] = statistics.median(
        sum(v[0] for v in kl[(la, "base")].values()) / len(kl[(la, "base")]) for la in layers
    )
    return out


def _pct(table: dict, design: str, layer: int, condition: str) -> str:
    """A share in percent, without its interval.

    Args:
        table: The shares, by design, layer and condition.
        design: ``into_instruct`` or ``into_base``.
        layer: The layer.
        condition: The condition, such as ``verified``.

    Returns:
        The share, signed, to two places.
    """
    return f"{table[(design, layer, condition)]['share'] * 100:+.2f}"


def tables(rows: list[dict]) -> str:
    """The paper's two tables of shares, in markdown, from the results.

    Args:
        rows: The results, with their ``setup`` row.

    Returns:
        The table into the instruct model, then the table into the base model.
    """
    setup = next(r for r in rows if r.get("table") == "setup")
    by = {(r["design"], r["layer"], r["condition"]): r for r in summary(rows)}
    early = {(r["design"], r["layer"], r["condition"]): r for r in summary(rows, 1)}
    kl = _kl(rows, "into_instruct")
    layers = sorted({layer for design, layer, _ in by if design == "into_instruct"})

    head = ["Layer", "Passing poles", "KL with the layer at base", "Passing poles",
            "Random poles", "Other prompt", "Passing, tokens 2 to 10"]  # fmt: skip
    out = ["| " + " | ".join(head) + " |", "| ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for layer in layers:
        ref = kl[(layer, "base")]
        cells = [layer, setup["poles"][str(layer)],
                 f"{sum(v[0] for v in ref.values()) / len(ref):.4f}",
                 _cell(by[("into_instruct", layer, "verified")]),
                 _pct(by, "into_instruct", layer, "random"),
                 _pct(by, "into_instruct", layer, "other"),
                 _pct(early, "into_instruct", layer, "verified")]  # fmt: skip
        out.append("| " + " | ".join(map(str, cells)) + " |")
    out += ["", "| Layer | Passing poles | Random poles | Other prompt | Whole layer |",
            "| ---: | --- | ---: | ---: | ---: |"]  # fmt: skip
    for layer in layers:
        cells = [layer, _cell(by[("into_base", layer, "verified")]),
                 _pct(by, "into_base", layer, "random"), _pct(by, "into_base", layer, "other"),
                 _cell(by[("into_base", layer, "all")])]  # fmt: skip
        out.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(out)


def _mean(kl: dict, convs: list[int]) -> float:
    """The mean KL over every response token, pooled over ``convs``.

    Args:
        kl: A condition's KL by conversation.
        convs: The conversations.

    Returns:
        The mean.

    Examples:
        >>> _mean({0: (1.0, 0), 1: (3.0, 0)}, [0, 1])
        2.0
    """
    return sum(kl[c][0] for c in convs) / len(convs)


def joint(joint_rows: list[dict], single_rows: list[dict]) -> list[dict]:
    """The poles of every layer patched at once, against the sum of the layers one by one (#6693).

    Args:
        joint_rows: The joint run's rows: ``layer`` None, one row per condition.
        single_rows: The single-layer run's rows, on the same poles and conversations.

    Returns:
        One row per design and condition: its joint ``share`` with a 95% interval, and for
        ``verified`` and ``random`` the ``sum`` of the single-layer shares, and the KL that it
        removes in nats, ``joint_nats``, against the ``sum_nats`` of the layers' reductions.
        The reference of ``into_base`` is the same for every layer, so its sum is exact. The
        reference of ``into_instruct`` is each layer's own, so the nats are the fair
        comparison there.
    """
    single = summary(single_rows)
    out = []
    for design, reference in DESIGNS.items():
        kl, one = _kl(joint_rows, design), _kl(single_rows, design)
        ref = kl[(None, reference)]
        convs = sorted(ref)
        layers = sorted({la for la, _ in one if la is not None})
        draws = sorted(c for _, c in kl if c.startswith("random"))
        for name in ("verified", "random", "other"):
            group = draws if name == "random" else [name]

            def value(cs, group=group, kl=kl, ref=ref):
                """The mean share of ``group`` over ``cs``.

                Args:
                    cs: The conversations.
                    group: The conditions to average.
                    kl: The joint KL by ``(None, condition)``.
                    ref: The reference KL by conversation.
                """
                return sum(share(kl[(None, g)], ref, cs, 0) for g in group) / len(group)

            boots = sorted(value(d) for d in _draws(tuple(convs)))
            low, high = boots[int(0.025 * BOOT)], boots[int(0.975 * BOOT) - 1]
            row = {"design": design, "condition": name, "share": value(convs),
                   "low": low, "high": high}  # fmt: skip
            if name != "other":
                shares = {(r["layer"], r["condition"]): r["share"]
                          for r in single if r["design"] == design}  # fmt: skip
                row["sum"] = sum(shares[(la, name)] for la in layers)
                row["joint_nats"] = _mean(ref, convs) - sum(_mean(kl[(None, g)], convs)
                                                           for g in group) / len(group)  # fmt: skip
                row["sum_nats"] = sum(
                    _mean(one[(la if design == "into_instruct" else None, reference)], convs)
                    - sum(_mean(one[(la, g)], convs) for g in group) / len(group)
                    for la in layers
                )
            out.append(row)
    return out


if __name__ == "__main__":  # pragma: no cover - prints the tables of a results file
    import json
    import sys
    from pathlib import Path

    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    if len(sys.argv) > 2:  # a second file: the joint run, for Table A1 (#6693)
        both = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
        print(json.dumps(joint(both, rows), indent=1))
    else:
        print(tables(rows))
        print(json.dumps(headline(rows), indent=1))
