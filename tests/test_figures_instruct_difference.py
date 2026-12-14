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
    rows = [{"table": "kl", "design": "into_instruct", "layer": 0, "condition": condition,
             "conversation": c, "kl": (kl + c, 0.0)}
            for c in range(4)
            for condition, kl in (("base", 4.0), ("verified", 2.0), ("random-0", 3.0),
                                  ("random-1", 3.5))]  # fmt: skip
    verified, random_ = fid.summary(rows)
    assert verified["condition"] == "verified" and random_["condition"] == "random"
    assert verified["share"] == 1 - (2 * 4 + 6) / (4 * 4 + 6)
    assert verified["low"] <= verified["share"] <= verified["high"]
    assert verified["low"] < verified["high"]
