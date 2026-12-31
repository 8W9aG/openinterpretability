"""``scripts/score_bands.py``: VERIFIED explanations across the activation range (#3222)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import archive_record
from openinterpretability.core.analysis.explanation import ExplanationScores, JudgeScore
from openinterpretability.core.schemas import NeuronIdentifier

_SPEC = importlib.util.spec_from_file_location(
    "score_bands", Path(__file__).parents[1] / "scripts" / "score_bands.py"
)
sb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sb)


def _judge(recall, fpr=0.2):
    return JudgeScore(balanced_accuracy=0.5, true_positive_rate=0.5, false_positive_rate=fpr,
                      recall_by_quantile=recall)  # fmt: skip


def _pole(record, neuron, recall=(0.0, 0.2, 0.4, 0.6, 0.8), status="VERIFIED", layer=3,
          quantiles=5, fuzzing=None, fpr=0.2):  # fmt: skip
    ident = NeuronIdentifier(model_name="Qwen/Qwen2.5-0.5B", layer=layer, neuron_idx=neuron,
                             pole="positive")  # fmt: skip
    scores = ExplanationScores(
        slug=ident.slug, explanation="x", threshold=0.6, window_tokens=32, quantiles=quantiles,
        quantile_edges=[1.0, 2.0, 3.0, 4.0], seed=3, corpus="c", candidate_windows=100,
        active_windows=25, judge_model="external/j", detection=_judge(list(recall), fpr),
        fuzzing=fuzzing,
    )  # fmt: skip
    sub = record.submission.model_copy(update={"identifier": ident, "model_num_layers": 24})
    verdict = record.verdict.model_copy(update={"status": status, "explanation_scores": scores})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


def test_depth_cuts_the_model_in_thirds():
    assert [sb.depth(layer, 24) for layer in (0, 7, 8, 15, 16, 23)] == [
        "early", "early", "middle", "middle", "late", "late"]  # fmt: skip
    assert sb.depth(3, None) is None and sb.depth(0, 1) is None


def test_band_precision_and_failure_compare_recall_with_the_false_positive_rate():
    got = sb.band_scores(_judge([0.0, 0.2, None, 0.6, 1.0]).model_dump())
    assert got["precision"] == [0.0, 0.5, None, 0.75, 0.8333]
    assert got["fails"] == [True, True, None, False, False]  # equal to the FPR fails
    none = sb.band_scores(_judge([0.0] * 5, fpr=0.0).model_dump())
    assert none["precision"] == [None] * 5 and none["fails"] == [True] * 5
    assert sb.band_scores(None) is None
    assert sb.band_scores(_judge([0.2] * 5, fpr=None).model_dump()) is None
    assert sb.band_scores(_judge([0.2] * 4).model_dump()) is None


def test_pole_row_needs_five_bands_of_detection(record):
    row = sb.pole_row(_pole(record, 1))
    assert row["slug"] == "Qwen--Qwen2.5-0.5B/L3/N1-positive" and row["depth"] == "early"
    assert row["detection"]["fails"] == [True, True, False, False, False]
    assert row["fuzzing"] is None
    assert sb.pole_row(_pole(record, 1, quantiles=4)) is None
    no_scores = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": None})}
    )
    assert sb.pole_row(no_scores) is None
    assert sb.pole_row(_pole(record, 1, fpr=None)) is None


def test_the_summary_counts_failures_beyond_chance(record):
    rows = [
        sb.pole_row(_pole(record, 1)),  # fails the bottom band only
        sb.pole_row(_pole(record, 2, recall=(0.8, 0.6, 0.4, 0.2, 0.0))),  # the top only
        sb.pole_row(_pole(record, 3, recall=(0.0, 0.0, 0.0, 0.0, 0.0))),  # both
        sb.pole_row(_pole(record, 4, recall=(None, 0.4, 0.4, 0.4, 0.4), layer=20)),
    ]
    summary = sb.summary_rows(rows, others=2)
    assert summary[0] == {"table": "count", "poles": 4, "other_units_left_out": 2}
    pooled = next(r for r in summary[1:] if r["by"] == "all" and r["kind"] == "detection")
    assert pooled["poles"] == 4 and pooled["fpr"] == 0.2
    assert pooled["bands"][0]["fails"]["n"] == 3 and pooled["bands"][0]["fails"]["share"] == 0.667
    assert pooled["bands"][4]["fails"]["share"] == 0.5
    assert pooled["low_not_top"]["share"] == 0.333 and pooled["top_not_low"]["share"] == 0.333
    assert pooled["excess"]["value"] == 0.0
    fuzzing = next(r for r in summary[1:] if r["by"] == "all" and r["kind"] == "fuzzing")
    assert fuzzing["poles"] == 0 and fuzzing["excess"] is None
    assert fuzzing["bands"][0] == {"recall": None, "precision": None,
                                   "fails": {"n": 0, "share": None, "interval": None}}  # fmt: skip
    groups = {(r["by"], r["group"]) for r in summary[1:]}
    assert ("depth", "middle") not in groups  # an empty group has no rows
    assert {
        ("depth", "early"),
        ("depth", "late"),
        ("model", "Qwen/Qwen2.5-0.5B"),
        ("layer", "Qwen/Qwen2.5-0.5B/L3"),
        ("layer", "Qwen/Qwen2.5-0.5B/L20"),
    } <= groups


def test_main_reads_the_standing_verified_neuron_poles(record, tmp_path):
    wiki = tmp_path / "wiki"
    archive_record(_pole(record, 1, fuzzing=_judge([0.4] * 5, fpr=0.0)), wiki)
    archive_record(_pole(record, 2, status="REJECTED"), wiki)
    archive_record(_pole(record, 3, quantiles=4), wiki)  # VERIFIED, but no bands
    out = tmp_path / "bands.jsonl"
    result = CliRunner().invoke(sb.main, ["--wiki-dir", str(wiki), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {"table": "count", "poles": 1, "other_units_left_out": 0}
    (pole,) = [r for r in rows if r["table"] == "pole"]
    assert pole["slug"].endswith("N1-positive") and pole["fuzzing"]["fails"] == [False] * 5
    assert "1 pole rows" in result.output


def test_main_exits_when_no_record_has_bands(record, tmp_path):
    wiki = tmp_path / "wiki"
    archive_record(_pole(record, 2, status="REJECTED"), wiki)
    result = CliRunner().invoke(sb.main, ["--wiki-dir", str(wiki), "--out",
                                          str(tmp_path / "o.jsonl")])  # fmt: skip
    assert result.exit_code != 0 and not (tmp_path / "o.jsonl").exists()


def test_units_that_are_not_neurons_are_counted_and_left_out(monkeypatch, record):
    def unit(is_neuron, verified):
        standing = SimpleNamespace(verified=verified, lead=SimpleNamespace(record=record))
        return SimpleNamespace(is_neuron=is_neuron, standings={"p": standing})

    layer = SimpleNamespace(units=[unit(True, True), unit(False, True), unit(False, False)])
    tree = sys.modules["openinterpretability.builder.registry.tree"]
    monkeypatch.setattr(tree, "build_tree", lambda *_: [SimpleNamespace(layers=[layer])])
    records, others = sb.standing_verified(Path("unused"))
    assert records == [record] and others == 1
