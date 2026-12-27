"""The tests of scripts/lora_keep_stats.py (#6890)."""

import json
import sys
from pathlib import Path

from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import lora_keep_stats as ls  # noqa: E402

SLUGS = [f"m/L{i}/N0-positive" for i in range(6)]
GATES = {"specificity": 0.9, "sensitivity": 0.8}


def pole(condition, seed, slug, layer, keeps, touch=0.0, passes=True):
    return {"table": "pole", "model": "m", "condition": condition, "seed": seed, "slug": slug,
            "layer": layer, "base_passes": passes, "keeps": keeps and passes,
            "touch_in": touch, "touch_out": 0.0}  # fmt: skip


def rows():
    out = [{"table": "base", "model": "m", "slug": s, "readings": {"specificity": 1.0 - i / 100,
           "sensitivity": 1.0}} for i, s in enumerate(SLUGS)]  # fmt: skip
    for i, slug in enumerate(SLUGS):
        out.append(pole("lora_mlp", 0, slug, i, keeps=i not in (0, 5), touch=float(i)))
        out.append(pole("lora_mlp_random", 0, slug, i, keeps=i != 5, touch=float(i)))
        out.append(pole("lora_attn", 0, slug, i, keeps=True))
    return out


def test_the_full_fine_tune_flips_are_the_stage_one_failures_of_reproduced_poles():
    tuning = [
        {"table": "pole", "arm": "base", "stage": 0, "slug": "a", "keeps": True},
        {"table": "pole", "arm": "base", "stage": 1, "slug": "a", "keeps": False},
        {"table": "pole", "arm": "base", "stage": 0, "slug": "b", "keeps": False},
        {"table": "pole", "arm": "base", "stage": 1, "slug": "b", "keeps": False},
        {"table": "pole", "arm": "base", "stage": 2, "slug": "a", "keeps": False},
        {"table": "pole", "arm": "instruct", "stage": 1, "slug": "a", "keeps": False},
        {"table": "summary"},
    ]
    assert ls.full_fine_tune_flips(tuning) == ({"a"}, {"a"})


def test_paired_compares_each_arm_with_its_null_and_the_full_fine_tune():
    reproduced = set(SLUGS)
    flips = {("lora_mlp", 0): {SLUGS[0], SLUGS[5]}, ("lora_mlp_random", 0): {SLUGS[5]},
             ("lora_attn", 0): set()}  # fmt: skip
    got = ls.paired(flips, ({SLUGS[5], SLUGS[3], "gone"}, set(SLUGS[1:]) | {"gone"}), reproduced)
    assert [r["condition"] for r in got] == ["lora_attn", "lora_mlp"]  # nulls get no row
    mlp = got[1]
    assert (mlp["flips"], mlp["null_flips"], mlp["only_arm_vs_null"], mlp["only_null"]) == (
        2,
        1,
        1,
        0,
    )
    # SLUGS[0] is not tested by the full fine-tune, so its flip is left out of the comparison.
    assert mlp["shared_poles"] == 5
    assert (mlp["full_flips"], mlp["only_arm_vs_full"], mlp["only_full"]) == (2, 0, 1)
    assert mlp["mcnemar_vs_null"] == 1.0


def test_layer_thirds_count_the_flips_of_each_third():
    found = ls.layer_thirds(rows(), {("lora_mlp", 0): {SLUGS[0], SLUGS[5]}}, set(SLUGS), "m")
    assert found == [{"table": "layer_third", "condition": "lora_mlp", "seed": 0,
                      "third_sizes": [2, 2, 2], "flips_by_third": [1, 0, 1]}]  # fmt: skip


def test_touch_halves_split_the_poles_at_the_median_and_skip_untouched_runs():
    flips = {("lora_mlp", 0): {SLUGS[0], SLUGS[5]}, ("lora_attn", 0): set()}
    found = ls.touch_halves(rows(), flips, set(SLUGS), "m")
    assert found == [{"table": "touch", "condition": "lora_mlp", "seed": 0, "sizes": [3, 3],
                      "flips_less_touched": 1, "flips_more_touched": 1}]  # fmt: skip


def test_main_prints_every_table(tmp_path):
    results = tmp_path / "r.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows()))
    tuning = tmp_path / "t.jsonl"
    tuning.write_text(json.dumps({"table": "summary"}) + "\n")
    out = CliRunner().invoke(ls.main, [str(results), "--tuning", str(tuning)])
    assert out.exit_code == 0, out.output
    tables = {json.loads(line)["table"] for line in out.output.splitlines()}
    assert tables == {"paired", "layer_third", "touch", "margin"}
