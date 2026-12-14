"""Calibrate Jev's label flags on stored token checks (#9222)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.agents import jev

_SPEC = importlib.util.spec_from_file_location(
    "label_flag_calibration",
    Path(__file__).parents[1] / "scripts" / "label_flag_calibration.py",
)
cal = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cal)

PROMPT = """Neuron: m L0/N1+
Hypothesis: fires on May
Claimed activating tokens: [' May']
0. expected active: 'In May we'
   tokens: 'In' | ' May' | ' we'
1. expected inactive: 'Mayday!'
   tokens: 'May' | 'day' | '!'
2. expected active: 'In May|day|.'
   check the split of: ' May'
3. expected inactive: 'a  b'
   tokens: 'a' | 'b'
"""


def _unit(folder: Path, final: list[tuple[str, bool]], prompt: str = PROMPT) -> Path:
    folder.mkdir(parents=True)
    (folder / "review.check.prompt.md").write_text(prompt)
    probes = [{"text": t, "expected_active": a, "rationale": ""} for t, a in final]
    (folder / "review.probes.json").write_text(json.dumps({"probes": probes}))
    return folder / "review.check.prompt.md"


def test_read_unit_finds_fixes_splits_and_todays_sizes(tmp_path):
    final = [("In May we", True), ("Mayday!", True), ("In Mayday.", True), ("a b", False)]
    unit = cal.read_unit(_unit(tmp_path / "u", final))
    assert (unit["hypothesis"], unit["noun"]) == ("fires on May", "neuron")
    assert unit["fixed"] == [False, True, False, True]  # relabelled, and rewritten
    assert unit["split"] == [False, True, True, False]
    # A compact block with only separate punctuation is clean under the narrowed rule (#9270).
    clean_compact = PROMPT.replace("'In May|day|.'", "'In May|.'")
    assert cal.read_unit(_unit(tmp_path / "c", final, clean_compact))["split"][2] is False
    # Leading marks produce no empty token in _unmark.
    assert cal._unmark("|In May|.") == ["In", " May", "."]
    # The first block is rebuilt in today's compact form; the last can't be.
    assert unit["size"][0] == len("0. expected active: 'In May we'")
    assert unit["size"][3] == len("3. expected inactive: 'a  b'\n   tokens: 'a' | 'b'")
    before, after = cal.prompt_sizes(unit, [True, False, False, False])
    assert before == sum(unit["size"])
    assert after == (
        unit["size"][0] + 1 + len(cal.token_check.flag_line(True))
        + unit["size"][1] + unit["size"][2]
        + len(cal.token_check.short_line(3, False, "a  b"))
    )  # fmt: skip


def test_read_unit_skips_what_it_cannot_read(tmp_path):
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "review.check.prompt.md").write_text(PROMPT)
    assert cal.read_unit(lone / "review.check.prompt.md") is None  # no probes file
    bad = _unit(tmp_path / "bad", [], PROMPT + "4. expected active: not a string\n")
    assert cal.read_unit(bad) is None
    assert cal.read_unit(_unit(tmp_path / "empty", [], "Neuron: m\n")) is None
    odd = PROMPT.replace("'May' | 'day' | '!'", "'May' | 'day")
    assert cal.read_unit(_unit(tmp_path / "odd", [], odd))["split"][1] is True


def test_the_report_uses_the_cache_and_leaves_out_new_sets(tmp_path, monkeypatch):
    kept = [("In May we", True), ("Mayday!", False), ("In Mayday.", True), ("a  b", True)]
    _unit(tmp_path / "ex" / "keep", kept)
    _unit(tmp_path / "ex" / "new", [("x", True)])  # every probe gone: a new set
    calls = []

    def fake(hypothesis, texts, noun):
        calls.append(texts)
        return [0.9, 0.1, 0.9, 0.9]

    monkeypatch.setattr(jev, "predict_labels", fake)
    cache, out = tmp_path / "cache.jsonl", tmp_path / "out.json"
    args = [str(tmp_path / "ex"), "--cache", str(cache), "--out", str(out)]
    assert CliRunner().invoke(cal.main, args).exit_code == 0
    assert CliRunner().invoke(cal.main, args).exit_code == 0
    assert len(calls) == 1  # the second run read the cache
    report = json.loads(out.read_text())
    assert (report["units"], report["probes"], report["fixed"], report["split"]) == (1, 4, 1, 2)
    row = next(r for r in report["thresholds"] if r["threshold"] == 0.5)
    assert (row["flagged"], row["fixed_flagged"], row["fixed_in_full"]) == (1, 1, 1)


def test_the_skip_report_bounds_the_skips_by_the_units_with_no_split_probe(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "token_check_skips", Path(__file__).parents[1] / "scripts" / "token_check_skips.py"
    )
    skips = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skips)
    _unit(tmp_path / "ex" / "split", [("In May we", True), ("Mayday!", False)])
    clear = PROMPT.split("1. expected")[0]  # one probe, with no split
    _unit(tmp_path / "ex" / "clear", [("In May we", False)], clear)
    out = tmp_path / "out.json"
    result = CliRunner().invoke(skips.main, [str(tmp_path / "ex"), "--out", str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text())
    assert (report["units"], report["no_split_units"], report["no_split_changed_probes"]) == (
        2, 1, 1,
    )  # fmt: skip
    assert (report["probes"], report["split_probes"], report["split_changed_probes"]) == (5, 2, 1)
    assert report["minutes_saved"] == skips.CHECK_ROUND_MINUTES
