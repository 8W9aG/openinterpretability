"""P2 of #8936 (#8993): cluster explanations against the record's, per head."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from openinterpretability.core.profiles import ClusterScore, HeadCluster, HeadClusters
from openinterpretability.core.schemas import HeadIdentifier
from tests.test_baseline import scores
from tests.test_builder_wiki_exact import _record

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "head_cluster_explanations", _SCRIPTS / "head_cluster_explanations.py"
)
hce = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hce)

IDENT = HeadIdentifier(model_name="org/m", layer=1, head_idx=2)


def _clusters(clustered="o", sizes=(20, 10)):
    pair = {"query": "a", "key": "b", "context": "xab"}
    return HeadClusters(
        pairs=30, keys_per_example=3, components=3, null_draws=5, seed=0,
        scores=[ClusterScore(vectors="o", score=0.7, null=0.5, k=len(sizes))],
        clustered=clustered,
        clusters=[HeadCluster(size=s, examples=[pair]) for s in sizes] if clustered else [],
    )  # fmt: skip


def _head(tmp_path, statuses=("NEEDS_REVISION", "VERIFIED"), judge="external/judge", head=2):
    """Write a head's records; return its row of #8936's run."""
    ident = IDENT.model_copy(update={"head_idx": head})
    folder = tmp_path / "wiki" / f"H{head}"
    folder.mkdir(parents=True)
    for i, status in enumerate(statuses):
        record = _record(ident=ident, status=status)
        explained = scores().model_copy(update={"judge_model": judge, "explanation": f"own {i}"})
        verdict = record.verdict.model_copy(update={"explanation_scores": explained})
        record = record.model_copy(update={"verdict": verdict})
        (folder / f"2026010{i}T000000Z.json").write_text(record.model_dump_json())
    first = sorted(folder.iterdir())[0]
    return {"model": "org/m", "layer": 1, "head": head, "record": str(first),
            "clustered": "o", "cluster_sizes": [20, 10]}  # fmt: skip


def _answer(tmp_path, row, explanations=("Fires on a.", "Fires on b")):
    folder = tmp_path / "work" / hce.slug_of(row)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "clusters.json").write_text(_clusters().model_dump_json())
    (folder / "explanations.json").write_text(json.dumps({"explanations": list(explanations)}))
    return folder


def test_joined_numbers_each_cluster_and_ends_each_with_one_full_stop():
    assert hce.joined(["Fires on a.", " Fires on b "]) == (
        "The head does one of 2 things. (1) Fires on a. (2) Fires on b."
    )


def test_slug_of_names_the_model_layer_and_head():
    assert hce.slug_of({"model": "a/b", "layer": 3, "head": 4}) == "a--b-L3-H4"


def test_latest_verified_is_the_newest_verified_record(tmp_path):
    row = _head(tmp_path, statuses=("VERIFIED", "VERIFIED", "NEEDS_REVISION"))
    folder = Path(row["record"]).parent
    assert hce.latest_verified(folder).name == "20260101T000000Z.json"
    none = _head(tmp_path, statuses=("REJECTED",), head=3)
    assert hce.latest_verified(Path(none["record"]).parent) is None


def test_clustered_rows_keep_only_heads_with_a_clustered_set(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"clustered": "k"}) + "\n\n" + json.dumps({"clustered": None}))
    assert hce.clustered_rows(rows) == [{"clustered": "k"}]


def test_the_proposer_prompt_shows_each_cluster_and_the_answer_path():
    row = {"model": "org/m", "layer": 1, "head": 2}
    text = hce.proposer_prompt(row, _clusters(), Path("out/explanations.json"))
    assert "## Cluster 1 (20 pairs)" in text and "## Cluster 2 (10 pairs)" in text
    assert "query 'a', key 'b', context: 'xab'" in text
    assert hce.SET_NAMES["o"] in text and "`out/explanations.json`, with 2 explanations" in text


def test_write_prompts_loads_each_model_once_and_reports_other_sizes(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.readouts.head_clusters as hc

    loads = []
    monkeypatch.setattr(cli, "_load_unit_runner", lambda i, d, t, r: loads.append((d, t)) or "run")
    found = iter([_clusters(), _clusters(sizes=(25, 5)), _clusters(clustered=None), None])
    monkeypatch.setattr(hc, "head_clusters", lambda *a: next(found))
    rows = [_head(tmp_path, head=h) for h in (2, 3, 4, 5)]
    differ = hce.write_prompts(rows, tmp_path / "work", "cuda")
    assert loads == [("cuda", "bfloat16")]
    assert differ == [hce.slug_of(r) for r in rows[1:]]
    written = sorted(p.parent.name for p in (tmp_path / "work").rglob("proposer.prompt.md"))
    assert written == [hce.slug_of(r) for r in rows[:2]]


def test_write_prompts_on_the_cpu_uses_float32(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.readouts.head_clusters as hc

    loads = []
    monkeypatch.setattr(cli, "_load_unit_runner", lambda i, d, t, r: loads.append((d, t)) or "run")
    monkeypatch.setattr(hc, "head_clusters", lambda *a: _clusters())
    assert hce.write_prompts([_head(tmp_path)], tmp_path / "work", "cpu") == []
    assert loads == [("cpu", "float32")]


def test_cluster_explanations_wait_and_refuse_a_wrong_count(tmp_path):
    row = _head(tmp_path)
    assert hce.cluster_explanations(tmp_path / "work" / hce.slug_of(row)) is None
    folder = _answer(tmp_path, row)
    assert hce.cluster_explanations(folder) == ["Fires on a.", "Fires on b"]
    _answer(tmp_path, row, explanations=("only one",))
    with pytest.raises(ValueError, match="need 2 non-empty"):
        hce.cluster_explanations(folder)
    _answer(tmp_path, row, explanations=("one", " "))
    with pytest.raises(ValueError, match="need 2 non-empty"):
        hce.cluster_explanations(folder)


def test_judge_tasks_rejudge_the_record_only_under_another_judge(tmp_path):
    other = _head(tmp_path, judge="external/other")
    same = _head(tmp_path, judge=hce.JUDGE, head=3)
    waiting = _head(tmp_path, head=4)
    for row in (other, same):
        _answer(tmp_path, row)
    assert hce.write_judge_tasks([other, same, waiting], tmp_path / "work") == 1
    tasks = sorted(
        str(p.relative_to(tmp_path / "work")) for p in (tmp_path / "work").rglob("*.task.json")
    )
    assert tasks == [
        f"{hce.slug_of(other)}/cluster.task.json",
        f"{hce.slug_of(other)}/record.task.json",
        f"{hce.slug_of(same)}/cluster.task.json",
    ]
    folder = tmp_path / "work" / hce.slug_of(other)
    task = json.loads((folder / "cluster.task.json").read_text())
    assert task["explanation"] == hce.joined(["Fires on a.", "Fires on b"])
    assert task["fuzzing"] == [] and len(task["detection"]) == 4
    assert json.loads((folder / "record.task.json").read_text())["explanation"] == "own 1"
    assert (folder / "cluster.detection.prompt.md").exists()
    assert not (folder / "cluster.fuzzing.prompt.md").exists()
    (folder / "cluster.task.json").write_text("{}")  # an existing task isn't rewritten
    hce.write_judge_tasks([other], tmp_path / "work")
    assert (folder / "cluster.task.json").read_text() == "{}"


def test_head_row_pairs_the_scores_and_waits_for_each_answer(tmp_path):
    other = _head(tmp_path, judge="external/other")
    same = _head(tmp_path, judge=hce.JUDGE, head=3)
    assert hce.head_row(other, tmp_path / "work") is None  # no proposer answer
    for row in (other, same):
        _answer(tmp_path, row)
    assert hce.head_row(other, tmp_path / "work") is None  # no judge answer
    folder = tmp_path / "work" / hce.slug_of(other)
    (folder / "cluster.detection.json").write_text('{"active": [1, 2]}')
    assert hce.head_row(other, tmp_path / "work") is None  # the record's answer waits
    (folder / "record.detection.json").write_text('{"active": [1]}')
    row = hce.head_row(other, tmp_path / "work")
    assert row["cluster_detection"] == 1.0 and row["record_detection"] == 0.75
    assert row["difference"] == 0.25 and row["record_rejudged"] is True
    assert row["record"].endswith("20260101T000000Z.json") and row["clusters"] == 2
    assert row["record_explanation"] == "own 1" and row["record_judge"] == "external/other"
    assert row["cluster_answer"] == [1, 2] and row["record_answer"] == [1]
    folder = tmp_path / "work" / hce.slug_of(same)
    (folder / "cluster.detection.json").write_text('{"active": []}')
    row = hce.head_row(same, tmp_path / "work")
    assert row["record_rejudged"] is False and row["record_detection"] == 0.5
    assert row["cluster_detection"] == 0.5 and row["difference"] == 0.0
    assert row["cluster_answer"] == [] and row["record_answer"] is None


def test_sign_flip_finds_a_clear_gain_and_none_in_a_loss(monkeypatch):
    monkeypatch.setattr(hce, "FLIPS", 4000)
    gain = hce.sign_flip([0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1])
    assert gain["mean"] == pytest.approx(0.1625) and gain["p"] < 0.01
    loss = hce.sign_flip([-0.1, -0.2, -0.1, -0.3])
    assert loss["p"] > 0.9
    assert hce.sign_flip([0.0, 0.0])["p"] == 1.0


def test_bootstrap_brackets_the_mean(monkeypatch):
    monkeypatch.setattr(hce, "RESAMPLES", 2000)
    low, high = hce.bootstrap([0.0, 0.1, 0.2, 0.3])
    assert 0.0 <= low < 0.15 < high <= 0.3
    assert hce.bootstrap([0.1, 0.1]) == [0.1, 0.1]


def _scored(difference, rejudged):
    return {"record_detection": 0.5, "cluster_detection": 0.5 + difference,
            "difference": difference, "record_rejudged": rejudged}  # fmt: skip


def test_summary_counts_wins_ties_losses_and_each_judge_side(monkeypatch):
    monkeypatch.setattr(hce, "FLIPS", 2000)
    monkeypatch.setattr(hce, "RESAMPLES", 500)
    heads = [_scored(0.2, False), _scored(0.0, False), _scored(-0.1, True)]
    out = hce.summarize(heads)
    assert (out["wins"], out["ties"], out["losses"]) == (1, 1, 1)
    assert out["heads"] == 3 and out["record_mean"] == 0.5
    assert out["cluster_mean"] == pytest.approx(0.533333)
    assert out["mean_difference"] == pytest.approx(0.033333) and out["supported"] is False
    assert out["reused"] == {"heads": 2, "mean_difference": 0.1}
    assert out["rejudged"] == {"heads": 1, "mean_difference": -0.1}
    gains = hce.summarize([_scored(0.2, False)] * 8)
    assert gains["supported"] is True and gains["rejudged"]["mean_difference"] is None


def test_main_runs_each_phase(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hce, "FLIPS", 200)
    monkeypatch.setattr(hce, "RESAMPLES", 200)
    row = _head(tmp_path, judge=hce.JUDGE)
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(row) + "\n")
    out = tmp_path / "out.jsonl"
    args = ["--rows", str(rows), "--work-dir", str(tmp_path / "work"), "--out", str(out)]
    monkeypatch.setattr(hce, "write_prompts", lambda r, w, d: ["x"])
    hce.main(["prompts", *args])
    assert "1 heads; cluster sizes differ from the run for 1" in capsys.readouterr().out
    hce.main(["report", *args])
    assert "0 of 1 heads" in capsys.readouterr().out
    assert json.loads(out.with_suffix(".summary.json").read_text()) == {"heads": 0}
    _answer(tmp_path, row)
    hce.main(["judge", *args])
    assert "1 heads have judge tasks; 0 wait" in capsys.readouterr().out
    folder = tmp_path / "work" / hce.slug_of(row)
    (folder / "cluster.detection.json").write_text('{"active": [1, 2]}')
    hce.main(["report", *args])
    assert "1 of 1 heads have every answer" in capsys.readouterr().out
    (written,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert written["difference"] == 0.5
    assert json.loads(out.with_suffix(".summary.json").read_text())["heads"] == 1
