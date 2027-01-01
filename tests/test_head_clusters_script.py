"""P1 of #8936: cluster margins against rounds to VERIFIED (scripts/head_clusters.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from openinterpretability.core.profiles import ClusterScore, HeadCluster, HeadClusters
from openinterpretability.core.schemas import HeadIdentifier
from tests.test_builder_wiki_exact import _record

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "head_clusters_script", _SCRIPTS / "head_clusters.py"
)
hcs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hcs)


def test_rounds_count_from_one_to_the_first_verified():
    assert hcs.rounds_to_verified(["VERIFIED", "NEEDS_REVISION"]) == 1
    assert hcs.rounds_to_verified([None, "REJECTED", "VERIFIED", "VERIFIED"]) == 3
    assert hcs.rounds_to_verified([]) is None


def test_mann_whitney_counts_ties_as_half_and_permutes(monkeypatch):
    monkeypatch.setattr(hcs, "PERMUTATIONS", 2000)
    out = hcs.mann_whitney([1.0, 2.0], [1.0, 0.0])
    assert out["u"] == 3.5 and out["auc"] == 0.875
    clear = hcs.mann_whitney([10.0, 11, 12, 13, 14], [0.0, 1, 2, 3, 4])
    assert clear["auc"] == 1.0 and clear["p"] < 0.02  # 1 / 252 by exact count
    reverse = hcs.mann_whitney([0.0, 1, 2, 3, 4], [10.0, 11, 12, 13, 14])
    assert reverse["auc"] == 0.0 and reverse["p"] == 1.0


def _row(rounds, margin, clustered="o"):
    return {"rounds": rounds, "margin": margin, "clustered": clustered}


def test_summary_splits_round_one_from_more_rounds(monkeypatch):
    monkeypatch.setattr(hcs, "PERMUTATIONS", 100)
    rows = [_row(1, 0.1), _row(1, 0.3, None), _row(2, 0.5), _row(4, 0.7)]
    out = hcs.summarize(rows)
    assert out["round one"] == {"heads": 2, "mean_margin": 0.2, "above_null": 1}
    assert out["more rounds"] == {"heads": 2, "mean_margin": 0.6, "above_null": 2}
    assert out["test"]["auc"] == 1.0


def test_a_summary_with_one_group_has_no_test():
    out = hcs.summarize([_row(1, 0.1)])
    assert "test" not in out and out["more rounds"] == {
        "heads": 0,
        "mean_margin": None,
        "above_null": 0,
    }


def _write(wiki: Path, layer: int, head: int, statuses, stamp=0):
    ident = HeadIdentifier(model_name="org/m", layer=layer, head_idx=head)
    folder = wiki / "experiments" / "org--m" / f"L{layer}" / f"H{head}"
    folder.mkdir(parents=True, exist_ok=True)
    for i, status in enumerate(statuses):
        record = _record(ident=ident, status=status or "VERIFIED", reviewed=status is not None)
        (folder / f"2026010{i}T00000{stamp}Z.json").write_text(record.model_dump_json())
    return folder


def _clusters():
    pair = {"query": "a", "key": "b", "context": "ab"}
    return HeadClusters(
        pairs=30, keys_per_example=3, components=3, null_draws=5, seed=0,
        scores=[ClusterScore(vectors="q", score=0.2, null=0.4, k=2),
                ClusterScore(vectors="o", score=0.7, null=0.5, k=3)],
        clustered="o",
        clusters=[HeadCluster(size=20, examples=[pair]), HeadCluster(size=10, examples=[pair])],
    )  # fmt: skip


def test_head_units_group_each_heads_records_in_time_order(tmp_path):
    a = _write(tmp_path, 1, 2, ["REJECTED", "VERIFIED"])
    units = hcs.head_units(tmp_path)
    assert list(units) == [a] and [p.name for p in units[a]] == sorted(p.name for p in units[a])


def test_measure_reads_the_first_record_and_loads_each_model_once(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.readouts.head_clusters as hc

    loads, calls = [], []
    monkeypatch.setattr(
        cli, "_load_unit_runner", lambda ident, d, t, r: loads.append((d, t)) or "run"
    )
    monkeypatch.setattr(
        hc, "head_clusters", lambda run, layer, h, ex: calls.append((run, layer, h)) or _clusters()
    )
    folder = _write(tmp_path, 1, 2, ["NEEDS_REVISION", "VERIFIED"])
    runners = {}
    row = hcs.measure(sorted(folder.iterdir()), "cpu", runners)
    assert row["rounds"] == 2 and row["best"] == "o" and row["margin"] == pytest.approx(0.2)
    assert row["clustered"] == "o" and row["cluster_sizes"] == [20, 10] and row["pairs"] == 30
    assert row["scores"]["q"] == {"score": 0.2, "null": 0.4, "k": 2}
    assert row["record"].endswith("20260100T000000Z.json") and (row["layer"], row["head"]) == (1, 2)
    hcs.measure(sorted(folder.iterdir()), "cpu", runners)
    assert loads == [("cpu", "float32")] and calls == [("run", 1, 2)] * 2


def test_measure_uses_bfloat16_on_the_gpu_and_frees_the_last_model(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.readouts.head_clusters as hc

    freed = []
    monkeypatch.setattr(hcs.torch.cuda, "empty_cache", lambda: freed.append(True))
    monkeypatch.setattr(cli, "_load_unit_runner", lambda ident, d, t, r: (d, t))
    monkeypatch.setattr(hc, "head_clusters", lambda *a: _clusters())
    folder = _write(tmp_path, 1, 2, ["VERIFIED"])
    runners = {"other/model": "old"}
    hcs.measure(sorted(folder.iterdir()), "cuda", runners)
    assert runners == {"org/m": ("cuda", "bfloat16")} and freed == [True]


def test_measure_skips_an_unverified_head_and_one_without_clusters(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.readouts.head_clusters as hc

    monkeypatch.setattr(cli, "_load_unit_runner", lambda *a: "run")
    monkeypatch.setattr(hc, "head_clusters", lambda *a: None)
    never = _write(tmp_path, 1, 2, ["REJECTED", None])
    assert hcs.measure(sorted(never.iterdir()), "cpu", {}) is None
    verified = _write(tmp_path, 1, 3, ["VERIFIED"])
    assert hcs.measure(sorted(verified.iterdir()), "cpu", {}) is None


def test_main_writes_the_rows_and_the_summary(tmp_path, monkeypatch, capsys):
    _write(tmp_path, 1, 2, ["VERIFIED"])
    _write(tmp_path, 1, 3, ["VERIFIED"])
    rows = iter([_row(1, 0.1), None])
    monkeypatch.setattr(hcs, "measure", lambda records, device, runners: next(rows))
    out = tmp_path / "out.jsonl"
    hcs.main(["--out", str(out), "--wiki-dir", str(tmp_path), "--device", "cpu"])
    assert [json.loads(x) for x in out.read_text().splitlines()] == [_row(1, 0.1)]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["round one"]["heads"] == 1 and "test" not in summary
    printed = capsys.readouterr().out
    assert "rounds 1 margin 0.1" in printed and "skipped" in printed


def test_the_device_defaults_to_the_gpu_when_there_is_one(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(hcs.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hcs, "head_units", lambda wiki: {Path("x"): []})
    monkeypatch.setattr(hcs, "measure", lambda records, device, runners: seen.append(device))
    hcs.main(["--out", str(tmp_path / "o.jsonl")])
    assert seen == ["cuda"]
