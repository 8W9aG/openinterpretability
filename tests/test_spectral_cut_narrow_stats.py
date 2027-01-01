"""The derived tables of papers/spectral-cut-narrow, on small made-up results (#16312)."""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import spectral_cut_narrow_stats as stats  # noqa: E402

POLES = [f"p{i}" for i in range(10)]
# Each edit: the poles that fail, the SST-2 items correct, and the corpus KL.
EDITS = {
    "fine_tune": ("0123456", 80, 0.4),
    "dg_hard": ("012345", 78, 0.3),
    "random_matched:0": ("7", 95, 0.05),
    "wise_ft:0.5": ("01", 90, 0.1),
    "wise_ft:0.25": ("0", 70, 0.02),
}


def results(seed=0, edits=EDITS):
    """The rows of one results file: ten poles that pass on the base, and one that does not."""
    rows = [{"table": "run", "seed": seed}]
    for scale in (1.0, 2.0):
        rows.append({"table": "matrix", "name": f"m{scale}", "rank": 10, "kept_hard": 2,
                     "kept_shrinkage": 3, "norm": 5 * scale, "norm_hard": 4 * scale,
                     "norm_shrinkage": 3 * scale})  # fmt: skip
    for name, (failed, correct, kl) in edits.items():
        rows.append({"table": "summary", "condition": name, "seed": seed,
                     "keeps": 10 - len(failed), "reproduced_on_base": 10, "sst2_correct": correct,
                     "sst2_items": 100, "arc_correct": 1, "arc_items": 4, "kl_from_base": kl,
                     "change_norm": 1.0})  # fmt: skip
        rows += [{"table": "pole", "condition": name, "seed": seed, "slug": p, "base_passes": True,
                  "keeps": p[1] not in failed} for p in POLES]  # fmt: skip
        rows.append({"table": "pole", "condition": name, "seed": seed, "slug": "never",
                     "base_passes": False, "keeps": False})  # fmt: skip
    return rows


def pick(rows, **want):
    """The one row that has every value in ``want``."""
    (row,) = [r for r in rows if all(r[k] == v for k, v in want.items())]
    return row


def test_a_pole_that_fails_on_the_base_is_not_a_flip():
    failed = stats.flips(stats.join([results()]), 0)
    assert list(failed) == list(EDITS)
    assert failed["wise_ft:0.5"] == {"p0", "p1"}


def test_condition_stats_count_recovered_and_newly_broken_poles():
    rows = stats.condition_stats(stats.join([results()]))
    row = pick(rows, condition="random_matched:0")
    assert (row["keeps"], row["of"]) == (9, 10)
    assert (row["recovered"], row["newly_broken"]) == (7, 1)
    assert (row["sst2_share"], row["arc_share"]) == (0.95, 0.25)
    assert row["keep_ci95"][0] < 0.9 < row["keep_ci95"][1]


def test_condition_stats_refuse_a_summary_that_disagrees_with_its_poles():
    rows = stats.join([results()])
    pick(rows, table="summary", condition="dg_hard")["keeps"] = 9
    with pytest.raises(ValueError, match="seed 0, dg_hard: 4 poles keep, not 9"):
        stats.condition_stats(rows)


def test_paired_tests_name_the_side_that_keeps():
    rows = stats.paired(stats.join([results()]))
    row = pick(rows, first="dg_hard", second="random_matched:0")
    assert (row["only_first_keeps"], row["only_second_keeps"]) == (1, 6)
    assert row["p"] == 0.125  # 2 * (1 + 7) / 2**7
    assert pick(rows, first="wise_ft:0.5", second="fine_tune")["only_first_keeps"] == 5
    assert len(rows) == 4 + 3


def test_at_kl_reads_between_the_two_steps_around_the_kl():
    curve = stats.steps(stats.summaries(stats.join([results()]), 0))
    assert [alpha for alpha, _ in curve] == [0.25, 0.5, 1.0]
    assert stats.at_kl(curve, 0.25, "keeps") == 5.5  # halfway from 8 to 3
    assert stats.at_kl(curve, 0.4, "keeps") == 3
    assert stats.at_kl(curve, 0.01, "keeps") is None
    assert stats.at_kl(curve, 0.5, "keeps") is None


def test_at_kl_takes_the_first_of_two_steps_with_one_kl():
    flat = [(0.5, {"kl_from_base": 0.1, "keeps": 8}), (1.0, {"kl_from_base": 0.1, "keeps": 3})]
    assert stats.at_kl(flat, 0.1, "keeps") == 8


def test_matched_compares_at_the_same_kl_and_at_the_same_accuracy():
    rows = stats.matched(stats.join([results()]))
    assert [r["condition"] for r in rows] == ["dg_hard", "random_matched:0"]
    hard, drawn = rows
    assert hard["wise_keeps_at_kl"] == pytest.approx(4.67)  # 8 - 5 * 2/3
    assert (hard["nearest_step"], hard["nearest"]["only_first_keeps"]) == ("fine_tune", 1)
    assert (hard["accuracy_step"], hard["accuracy"]["only_second_keeps"]) == ("wise_ft:0.5", 4)
    assert (drawn["accuracy_step"], drawn["accuracy"]) == (None, None)  # no step scores 95


def test_spectrum_pools_the_squared_norms_of_each_seed():
    rows = stats.spectrum(stats.join([results(1), results(0)]))
    assert [r["seed"] for r in rows] == [0, 1]
    assert (rows[0]["matrices"], rows[0]["directions"]) == (2, 20)
    assert (rows[0]["kept_hard"], rows[0]["kept_shrinkage"]) == (4, 6)
    assert (rows[0]["norm_share_hard"], rows[0]["norm_share_shrinkage"]) == (0.8, 0.6)


def test_seed_pairs_count_the_poles_on_which_two_seeds_disagree():
    other = {**EDITS, "fine_tune": ("56789", 80, 0.4)}
    (row,) = stats.seed_pairs(stats.join([results(0), results(1, other)]))
    assert row == {"table": "seed_pair", "seeds": [0, 1], "differ": 8, "both_fail": 2}


def test_a_repeat_is_compared_with_the_run_of_its_own_seed():
    rows = stats.join([results(0, {**EDITS, "fine_tune": ("9", 80, 0.4)}), results(1)])
    row = stats.repeat_row(rows, results(1, {"fine_tune": ("12345678", 81, 0.5)}), "second")
    assert (row["seed"], row["run"], row["keeps"], row["of"]) == (1, "second", 2, 10)
    assert (row["only_main_keeps"], row["only_run_keeps"], row["differ"]) == (2, 1, 3)
    assert row["p"] == 1.0
    assert row["failed"] == [f"p{i}" for i in range(1, 9)]


def test_join_refuses_a_repeated_seed_and_a_partial_file():
    with pytest.raises(ValueError, match="same seed"):
        stats.join([results(0), results(0)])
    part = {k: v for k, v in EDITS.items() if k != "wise_ft:0.5"}
    with pytest.raises(ValueError, match="same edits"):
        stats.join([results(0), results(1, part)])


def test_main_writes_the_joined_rows_and_the_tables(tmp_path):
    paths = []
    for seed in (1, 0):
        paths.append(tmp_path / f"seed{seed}.jsonl")
        paths[-1].write_text("".join(json.dumps(r) + "\n" for r in results(seed)))
    out = tmp_path / "results.jsonl"
    ran = CliRunner().invoke(
        stats.main, [*map(str, paths), "--repeat", str(paths[0]), "--out", str(out)]
    )
    assert ran.exit_code == 0, ran.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {"table": "run", "seed": 0}
    added = {"condition_stats", "paired", "matched", "spectrum", "seed_pair", "repeat"}
    assert added <= {r["table"] for r in rows}
    assert len(ran.output.splitlines()) == sum(r["table"] in added for r in rows)
