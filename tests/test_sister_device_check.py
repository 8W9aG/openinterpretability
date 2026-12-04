"""Tests for scripts/sister_device_check.py: stored sister rows searched again (#8285)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.core.legacy_names import LEGACY
from openinterpretability.harness import sisters as harness
from openinterpretability.harness.sisters import Match, Sisters
from openinterpretability.sisters import SisterRow

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "sister_device_check", ROOT / "scripts" / "sister_device_check.py"
)
assert spec and spec.loader
sdc = importlib.util.module_from_spec(spec)
sys.modules["sister_device_check"] = sdc
spec.loader.exec_module(sdc)

SOURCE, OTHER = "Qwen/Qwen2.5-0.5B", "openai-community/gpt2"


def _row(slug: str, rotated: float | None, pearson: float, back: str, **extra) -> SisterRow:
    match = {"layer": 3, "neuron_idx": 7, "pole": "positive", "pearson": pearson,
             "back_slug": back, "back_pearson": 0.5}  # fmt: skip
    return SisterRow(
        slug=slug, other=OTHER, model_revision="r1", other_revision="r2", corpus="c",
        corpus_sha256="s", tokens=100, coverage=0.9, matches=[match], rotated=rotated,
        layers=24, other_layers=12, **extra,
    )  # fmt: skip


def test_the_current_seed_text_gives_the_search_seed():
    assert sdc.seed_with(sdc.SEED_TEXT)("m", 3) == harness._seed("m", 3)


def test_the_legacy_seed_text_gives_another_seed():
    assert sdc.seed_with(sdc.LEGACY_SEED_TEXT)("m", 3) != harness._seed("m", 3)
    assert sdc.LEGACY_SEED_TEXT == LEGACY + " sisters"


def test_units_read_layer_neuron_and_pole_from_the_slug():
    rows = [_row("Qwen--Qwen2.5-0.5B/L5/N3833-positive", 0.1, 0.7, "x"),
            _row("Qwen--Qwen2.5-0.5B/L16/N4241-negative", 0.2, 0.4, "y")]  # fmt: skip
    assert sdc.units_of(rows) == [(5, 3833, "positive"), (16, 4241, "negative")]


def test_compare_puts_stored_and_new_values_side_by_side():
    slug = "Qwen--Qwen2.5-0.5B/L5/N3833-positive"
    stored = _row(slug, 0.0956, 0.7259, slug)
    new = _row(slug, 0.80, 0.7, "Qwen--Qwen2.5-0.5B/L0/N1-positive")
    line = sdc.compare(stored, new, "mps", 12.6)
    assert line["device"] == "mps" and line["seconds"] == 13
    assert (line["rotated"], line["stored_rotated"]) == (0.80, 0.0956)
    assert (line["top_pearson"], line["stored_top_pearson"]) == (0.7, 0.7259)
    assert line["top"] == line["stored_top"] == "openai-community--gpt2/L3/N7-positive"
    assert line["stored_back"] == slug and line["back"] != slug
    assert line["stored_sister"] is True  # mutual and above the reference
    assert line["sister"] is False  # not mutual, and below the reference
    assert (line["tokens"], line["stored_tokens"]) == (100, 100)


@pytest.mark.parametrize(("seed_text", "docs", "read"), [(None, None, 3), ("legacy", 2, 2)])
def test_main_searches_only_the_pairs_measured_rows(tmp_path, monkeypatch, seed_text, docs, read):
    keep = "Qwen--Qwen2.5-0.5B/L5/N3833-positive"
    rows = [
        _row(keep, 0.1, 0.7, keep),
        _row("Qwen--Qwen2.5-0.5B/L6/N1-positive", None, 0.7, "x", rotated_estimate=0.1),
        _row("openai-community--gpt2/L1/N2-positive", 0.1, 0.7, "x"),
    ]
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": f"doc {i}"}) + "\n" for i in range(3)))
    loads, calls = [], {}
    monkeypatch.setattr(harness, "_seed", harness._seed)  # main replaces it; undo after
    monkeypatch.setattr("openinterpretability.cli._load_runner",
                        lambda *a: loads.append(a) or a[0])  # fmt: skip

    def fake_find(src, oth, units, texts, *, other_name, progress):
        calls.update(units=units, texts=len(texts), other_name=other_name)
        calls["seed"] = harness._seed("m", 1)
        progress("forward", 5)
        m = Match(3, 7, "positive", 0.71)
        return {units[0]: Sisters([m], [Match(5, 3833, "positive", 0.6)], 0.2)}, 42

    monkeypatch.setattr(harness, "find_sisters", fake_find)
    out = tmp_path / "out" / "o.jsonl"
    args = ["--source", SOURCE, "--other", OTHER, "--device", "cpu", "--rows", str(rows_path),
            "--corpus", str(corpus), "--out", str(out)]  # fmt: skip
    if seed_text:
        args += ["--seed-text", seed_text]
    if docs:
        args += ["--docs", str(docs)]
    result = CliRunner().invoke(sdc.main, args)
    assert result.exit_code == 0, result.output
    assert loads == [(SOURCE, "cpu", "float32", "r1"), (OTHER, "cpu", "float32", "r2")]
    assert calls["units"] == [(5, 3833, "positive")]
    assert calls["texts"] == read and calls["other_name"] == OTHER
    expected = {None: sdc.SEED_TEXT, "legacy": sdc.LEGACY_SEED_TEXT}[seed_text]
    assert calls["seed"] == sdc.seed_with(expected)("m", 1)
    (line,) = [json.loads(x) for x in out.read_text().splitlines()]
    assert line["slug"] == keep and line["tokens"] == 42 and line["rotated"] == 0.2
    assert line["top_pearson"] == 0.71 and line["sister"] is True
    assert line["seed_text"] == expected
    assert "Wrote 1 rows" in result.output
