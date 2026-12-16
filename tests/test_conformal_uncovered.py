"""``scripts/conformal_uncovered.py``: a conformal line from uncovered windows only (#6552)."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "conformal_uncovered", Path(__file__).parents[1] / "scripts" / "conformal_uncovered.py"
)
cu = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cu)

POLICY = {
    "activation_threshold": 0.25,
    "min_specificity": 0.8,
    "min_sensitivity": 0.6,
    "probe_cluster_threshold": 0.5,
}
WORDS = ["apple", "river", "candle", "mountain", "violin", "harbour", "pepper", "glacier"]


def _record(probes):
    ident = {"model_name": "m/x", "layer": 1, "kind": "mlp_neuron_pole", "neuron_idx": 2,
             "pole": "positive"}  # fmt: skip
    return {"submission": {"identifier": ident, "max_activation": 4.0},
            "verdict": {"status": "VERIFIED", "policy": POLICY,
                        "adversarial_test_results": probes}}  # fmt: skip


def _probe(kind, activation, word):
    return {"kind": kind, "activation": activation, "expected_active": kind == "positive_holdout",
            "prompt": f"{word} {word} {word}"}  # fmt: skip


def test_the_draw_is_seeded_and_per_model():
    rows = [{"table": "pole", "model": m, "slug": f"{m}/{i}"} for m in "ab" for i in range(10)]
    first = cu.sample_slugs(rows, per_model=3)
    assert first == cu.sample_slugs(list(reversed(rows)), per_model=3)  # order doesn't matter
    assert [s[0] for s in first].count("a") == 3 and [s[0] for s in first].count("b") == 3
    assert first != cu.sample_slugs(rows, per_model=3, seed=1)
    assert len(cu.sample_slugs(rows[:2], per_model=5)) == 2  # a model with too few poles


def test_the_paper_record_is_the_newest_before_the_day(tmp_path):
    folder = tmp_path / "experiments" / "m--x" / "L1" / "N2-positive"
    folder.mkdir(parents=True)
    for name in ("20261101T000000Z.json", "20261124T120000Z.json", "20261201T000000Z.json"):
        (folder / name).write_text("{}")
    path = cu.paper_record(tmp_path, "m--x/L1/N2-positive")
    assert path.name == "20261124T120000Z.json"
    with pytest.raises(FileNotFoundError):
        cu.paper_record(tmp_path, "m--x/L1/N2-positive", before="20261101")


def test_covered_flags_come_from_one_based_numbers():
    assert cu.covered([], 2) == [False, False]
    assert cu.covered([2], 2) == [False, True]
    with pytest.raises(ValueError):
        cu.covered([3], 2)


def test_leaving_out_covered_windows_lowers_the_line():
    cal = [float(i) for i in range(1, 41)]  # n = 40: the 5% line is above the 39th
    flags = [p >= 37 for p in cal]  # the explanation covers the four highest windows
    held = [float(i) + 0.5 for i in range(40)]
    probes = [_probe("hard_negative", a, w) for a, w in zip((10.0, 20.0, 30.0, 34.0, 38.5),
                                                              WORDS, strict=False)]  # fmt: skip
    probes += [_probe("positive_holdout", a, w) for a, w in zip((35.0, 39.5, 40.5), WORDS[5:],
                                                                  strict=True)]  # fmt: skip
    row = cu.compare(_record(probes), cal, held, flags)
    assert (row["labelled"], row["covered"]) == (40, 4)
    both = row["a0.05"]
    assert both["all"]["line"] == math.nextafter(39.0, math.inf)
    assert both["uncovered"]["line"] == math.nextafter(36.0, math.inf)  # rank 36 of 36
    assert both["covered_above"] == 1  # only 40 reaches the line just above 39
    assert both["all"]["cover"] == 39 / 40  # 39.5 is above the line
    assert both["uncovered"]["cover"] == 36 / 40  # 36.5 to 39.5 are above the lower line
    assert both["all"]["specificity"] == 1.0 and both["uncovered"]["specificity"] == 0.8
    assert row["a0.01"]["uncovered"]["line"] == math.inf  # rank 37 of 36: too few windows
    assert json.dumps(row)  # a row must be JSON


def test_the_prompt_name_flattens_the_slug():
    assert cu._prompt_name("a/L1/N2-positive", 0) == "a__L1__N2-positive.0"


def test_the_figure_marks_an_undefined_line_by_shape_and_counts_low_ratios():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import figures_conformal as fc

    def row(slug, all_line, unc_line, count):
        both = {"all": {"line": all_line}, "uncovered": {"line": unc_line}}
        return {"slug": slug, "covered": count, "a0.05": both}

    rows = [row("EleutherAI--pythia-70m/L0/N1-negative", 0.2, math.inf, 200),
            row("openai-community--gpt2/L1/N2-positive", 2.0, 1.0, 37),
            row("Qwen--Qwen2.5-0.5B/L1/N3-positive", 1.0, 1.0, 0),
            row("Qwen--Qwen2.5-1.5B/L1/N4-positive", 1.0, 1.01, 2)]  # fmt: skip
    assert fc.ratio(rows[1]) == 0.5 and fc.ratio(rows[0]) == math.inf
    svg = fc.uncovered(rows).render()
    assert svg.count('class="open sneutral"') == 1  # the undefined line: a hollow ring
    assert svg.count('class="fneutral ring"') == 3
    assert ">37<" in svg and ">0<" not in svg and ">2<" not in svg  # only ratios below 0.95
    assert "2 of 4 poles" in svg and "0.50, for a GPT-2 pole covered on 37" in svg


def test_each_chunk_gets_its_own_prompt(tmp_path):
    windows = [f"text number {i}" for i in range(cu.LABELLED + 5)]
    cu._write_prompts(tmp_path, "a/L1/N2-positive", "Fires on numbers.", windows)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [f"a__L1__N2-positive.{c}.prompt.md" for c in range(cu.LABELLED // cu.CHUNK)]
    first = (tmp_path / names[0]).read_text()
    assert "text number 0" in first and f"text number {cu.CHUNK}\n" not in first
    assert "a__L1__N2-positive.0.json" in first  # where the judge writes its answer
    assert f"text number {cu.LABELLED}" not in (tmp_path / names[-1]).read_text()


def test_the_split_figure_counts_poles_below_the_exchangeable_band():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import figures_conformal as fc

    models = list(fc.SHORT)

    def rows(covers):
        return [{"table": "model"}] + [
            {"table": "pole", "model": m, "a0.05": {"cover": c}}
            for m, c in zip(models, covers, strict=True)
        ]

    bound = 0.95 - 1.96 * fc.law_sd()
    assert 0.93 < bound < 0.932
    svg = fc.split(rows([0.95, 0.95, 0.95, 0.95]), rows([0.95, 0.92, bound, 0.85])).render()
    assert "band, 0 poles with the split by window and 2 with the split by document" in svg
    assert svg.count(">1 below<") == 2 and svg.count(">0 below<") == 6
    assert fc.law_sd(alpha=0.01) < fc.law_sd()
