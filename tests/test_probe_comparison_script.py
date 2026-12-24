"""``scripts/probe_comparison.py report``: one row per arm, in a fixed order (#3559)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "probe_comparison", Path(__file__).parents[1] / "scripts" / "probe_comparison.py"
)
pc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pc)


def _report(path, slug, split="source", seed=None):
    row = {"slug": slug, "split": split, "explanation": "words", "random_init_seed": seed}
    path.write_text(json.dumps(row))
    return path


def test_report_puts_the_trained_arm_before_each_random_seed(tmp_path):
    reports = [
        _report(tmp_path / "1.json", "m/L1/N2-positive", seed=3),
        _report(tmp_path / "2.json", "m/L1/N2-positive", seed=0),
        _report(tmp_path / "3.json", "m/L1/N2-positive"),
        _report(tmp_path / "4.json", "m/L1/N1-positive", seed=0),
        _report(tmp_path / "5.json", "m/L1/N1-positive", split="document"),
    ]
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(pc.main, ["report", *map(str, reports), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["slug"][-11:], r["split"], r["random_init_seed"]) for r in rows] == [
        ("N1-positive", "document", None),
        ("N1-positive", "source", 0),
        ("N2-positive", "source", None),
        ("N2-positive", "source", 0),
        ("N2-positive", "source", 3),
    ]
    assert all("explanation" not in r for r in rows)


def test_a_row_from_before_the_random_arm_sorts_as_trained():
    old = {"slug": "m/L1/N2-positive", "split": "source"}
    assert pc.row_order(old) == ("m/L1/N2-positive", "source", False, 0, False)


def test_the_kept_embedding_arm_sorts_after_its_seeds_fresh_arm():
    base = {"slug": "m/L1/N2-positive", "split": "source", "random_init_seed": 0}
    kept = {**base, "random_init_keep_embedding": True}
    later = {**base, "random_init_seed": 1}
    assert sorted([later, kept, base], key=pc.row_order) == [base, kept, later]
