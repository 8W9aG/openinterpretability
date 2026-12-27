"""The helpers of scripts/latent_audits.py (#8580)."""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import latent_audits as la  # noqa: E402

from tests.test_neuron_features import (  # noqa: E402,F401  (preset and runner are fixtures)
    LATENTS,
    NAME,
    SPEC,
    dictionary,
    preset,  # noqa: F401
    runner,
)


def pole_row(unit: str, *entries: tuple[int, float, bool]) -> dict:
    """A ``pole`` row of pole-features-qwen.jsonl with ``(latent, score, agrees)`` entries."""
    latents = [{"score": s, "latent": {"index": i, "agrees": a}} for i, s, a in entries]
    return {"kind": "pole", "unit": unit, "latents": latents}


def write_record(root: Path, layer: int, feature: int, stamp: str, status: str) -> None:
    """An audit record of a latent, as the CLI stores it."""
    folder = root / la.MODEL_DIR / f"L{layer}" / la.DICTIONARY / f"F{feature}"
    folder.mkdir(parents=True, exist_ok=True)
    record = {"verdict": {"status": status, "confidence_score": 0.9},
              "submission": {"natural_language_explanation": f"{status} text"}}  # fmt: skip
    (folder / f"{stamp}.json").write_text(json.dumps(record), encoding="utf-8")


def test_listed_latents_keeps_high_scores_and_disagreements_of_the_layers():
    rows = [
        {"kind": "layer", "layer": 1},
        pole_row("L1/N5-positive", (7, 0.75, True), (8, 0.65, True), (9, 0.65, False)),
        pole_row("L1/N6-negative", (7, 0.7, True)),
        pole_row("L2/N5-positive", (3, 0.9, True)),
    ]
    listed = la.listed_latents(rows, {1})
    assert sorted(listed) == [(1, 7), (1, 9)]
    assert listed[(1, 7)] == [{"pole": "L1/N5-positive", "score": 0.75, "agrees": True},
                              {"pole": "L1/N6-negative", "score": 0.7, "agrees": True}]  # fmt: skip


def test_latest_record_takes_the_newest_and_none_without_records(tmp_path):
    assert la.latest_record(tmp_path, 1, 5) is None
    write_record(tmp_path, 1, 5, "20261201T000000Z", "REJECTED")
    write_record(tmp_path, 1, 5, "20261202T000000Z", "VERIFIED")
    assert la.latest_record(tmp_path, 1, 5)["verdict"]["status"] == "VERIFIED"


def test_record_summary_of_a_record_and_of_none(tmp_path):
    write_record(tmp_path, 1, 5, "20261201T000000Z", "VERIFIED")
    summary = la.record_summary(la.latest_record(tmp_path, 1, 5))
    assert summary == {
        "audited": True,
        "status": "VERIFIED",
        "confidence": 0.9,
        "explanation": "VERIFIED text",
    }
    assert la.record_summary(None) == {"audited": False}


def test_pole_name_splits_the_pole_and_the_neuron():
    assert la.pole_name(5, 48) == "N5-positive"
    assert la.pole_name(48 + 5, 48) == "N5-negative"


def test_best_poles_gives_the_cumulative_fits_of_three_poles(preset, monkeypatch):  # noqa: F811
    monkeypatch.setattr(la, "load_runner", lambda _name: preset)
    monkeypatch.setattr(la, "load_spec", lambda _s, layer, _d: dictionary(preset, layer))
    got = la.best_poles(1, [0, 3])
    assert sorted(got) == [0, 3]
    assert got[0][0] == {"pole": "N0-positive", "fit": pytest.approx(1.0, abs=1e-3)}
    assert len(got[3]) == la.WIDEST
    fits = [p["fit"] for p in got[3]]
    assert fits == sorted(fits)


def test_main_writes_one_row_for_each_listed_latent(preset, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(la, "load_runner", lambda _name: preset)
    monkeypatch.setattr(la, "load_spec", lambda _s, layer, _d: dictionary(preset, layer))
    features = tmp_path / "features.jsonl"
    lines = [pole_row("L1/N0-positive", (0, 0.95, True)), {"kind": "layer", "layer": 1}]
    features.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    write_record(tmp_path / "wiki", 1, 0, "20261201T000000Z", "VERIFIED")
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(la.main, ["--layers", "1,0", "--features", str(features),
                                          "--experiments", str(tmp_path / "wiki"),
                                          "--out", str(out)])  # fmt: skip
    assert result.exit_code == 0, result.output
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert (row["layer"], row["latent"], row["status"]) == (1, 0, "VERIFIED")
    assert row["listed_with"][0]["pole"] == "L1/N0-positive"
    assert row["best_poles"][0]["pole"] == "N0-positive"
