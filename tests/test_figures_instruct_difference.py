"""The bootstrap draws of scripts/figures_instruct_difference.py (#11991)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_instruct_difference as fid  # noqa: E402


def test_draws_are_those_of_a_new_random_source_for_each_condition():
    # Before #11991, each condition drew its own BOOT samples from a new Random(SEED).
    convs = (3, 5, 8, 13)
    rng = random.Random(fid.SEED)
    old = tuple(tuple(rng.choice(convs) for _ in convs) for _ in range(fid.BOOT))
    assert fid._draws(convs) == old
    assert len(old) == fid.BOOT and all(len(draw) == len(convs) for draw in old)
    assert fid._draws(convs) is fid._draws(convs)  # made once, then used again


def test_summary_gives_each_condition_its_share_and_interval():
    rows = [
        {
            "table": "kl",
            "design": "into_instruct",
            "layer": 0,
            "condition": condition,
            "conversation": c,
            "kl": (kl + c, 0.0),
        }
        for c in range(4)
        for condition, kl in (
            ("base", 4.0),
            ("verified", 2.0),
            ("random-0", 3.0),
            ("random-1", 3.5),
        )
    ]
    verified, random_ = fid.summary(rows)
    assert verified["condition"] == "verified" and random_["condition"] == "random"
    assert verified["share"] == 1 - (2 * 4 + 6) / (4 * 4 + 6)
    assert verified["low"] <= verified["share"] <= verified["high"]
    assert verified["low"] < verified["high"]


def test_tables_give_a_row_for_each_layer_in_both_designs():
    names = ("verified", "random0", "other", "base")
    rows = [{"table": "setup", "poles": {"4": 3}}]
    rows += [
        {
            "table": "kl",
            "design": "into_instruct",
            "layer": 4,
            "condition": name,
            "conversation": c,
            "kl": (kl + c, kl + c),
        }
        for c in range(4)
        for name, kl in zip(names, (2.0, 3.0, 5.0, 4.0), strict=True)
    ]
    rows += [
        {
            "table": "kl",
            "design": "into_base",
            "layer": layer,
            "condition": name,
            "conversation": c,
            "kl": (kl + c, kl + c),
        }
        for c in range(4)
        for layer, name, kl in (
            (None, "none", 4.0),
            (4, "verified", 3.0),
            (4, "random0", 4.0),
            (4, "other", 5.0),
            (4, "all", 2.0),
        )
    ]
    first, second = fid.tables(rows).split("\n\n")
    cells = [c.strip(" |") for c in first.splitlines()[2].split(" | ")]
    assert cells[:3] == ["4", "3", "5.5000"]  # the layer, its poles, the mean KL at base
    assert cells[3].startswith("+36.36 (") and cells[4:] == ["+18.18", "-18.18", "+36.36"]
    assert second.splitlines()[2].startswith("| 4 | +18.18 (")
    assert second.splitlines()[2].endswith("| +36.36 (+30.77 to +44.44) |")
    assert len(second.splitlines()) == 3


def test_headline_counts_the_layers_and_takes_the_medians():
    rows = [
        {
            "table": "kl",
            "design": design,
            "layer": layer,
            "condition": name,
            "conversation": c,
            "kl": (kl + c, kl + c),
        }
        for design, ref, extra in (("into_instruct", "base", ()), ("into_base", "none", ("all",)))
        for layer in (0, 1)
        for c in range(3)
        for name, kl in (
            ("verified", 1.0 if layer == 0 else 4.0),
            ("random0", 2.0),
            ("other", 6.0),
            (ref, 4.0),
            *((e, 3.0) for e in extra),
        )
    ]
    rows += [
        {
            "table": "kl",
            "design": "into_base",
            "layer": None,
            "condition": "none",
            "conversation": c,
            "kl": (4.0 + c, 4.0 + c),
        }
        for c in range(3)
    ]
    rows = [
        r
        for r in rows
        if not (r["design"] == "into_base" and r["condition"] == "none" and r["layer"] is not None)
    ]
    got = fid.headline(rows)
    assert got["into_instruct"]["layers"] == 2 and got["into_instruct"]["max_layer"] == 0
    assert got["into_instruct"]["other_below_zero"] == 2
    assert got["into_instruct"]["above_random"] == 1 and got["into_instruct"]["below_random"] == 1
    assert abs(got["into_base"]["median_all"] - 0.2) < 1e-9  # 1 - (3 * 3 + 3) / (3 * 4 + 3)
    assert got["median_base_kl"] == 5.0  # the base reference's mean over conversations 0 to 2
