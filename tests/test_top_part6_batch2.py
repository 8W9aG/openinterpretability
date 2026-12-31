"""Unit tests for cli_benchmark, concept_map, and cli_review."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np
import pytest

from openinterpretability.agents.judge import DetectionAnswer, TaskWindow
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet
from openinterpretability.cli.archive import cli_benchmark
from openinterpretability.cli.auditing import cli_review
from openinterpretability.core.costs import ExternalUsage, usage_path
from openinterpretability.core.schemas import (
    ActivatingExample,
    CorpusSource,
    ExperimentProvenance,
)
from openinterpretability.crossmodel import concept_map


def test_cli_benchmark_summary_explanations_and_judges(tmp_path, monkeypatch, capsys):
    import openinterpretability.agents.judge as judge_mod
    import openinterpretability.benchmarks.benchmark as bench_mod

    sum_calls = []

    def spy_summarize(rows, units, seed, split_units):
        sum_calls.append((rows, units, seed, split_units))
        return {
            "mean_balanced_accuracy": 0.75,
            "units": len(units),
            "explained": 1,
            "ci95": [0.5, 1.0],
            "listed_nearly_all": ["u1", "u2"],
        }

    monkeypatch.setattr(bench_mod, "read_manifest", lambda _d: {"version": "v9"})
    monkeypatch.setattr(bench_mod, "summarize", spy_summarize)

    out_path = tmp_path / "run.jsonl"
    meta_full = {"split": "dev", "explanations": "registry", "judge_model": "m", "order": "slug"}
    cli_benchmark._write_summary(tmp_path, out_path, [{"u": 1}], ["u1", "u2"], meta_full, 2)
    assert sum_calls[-1][2] == 0
    assert "run.summary.json" in [p.name for p in tmp_path.iterdir()]
    summary_path = tmp_path / "run.summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["benchmark"] == "v9"
    assert summary["random_sample"] is True
    assert summary_path.read_text() == json.dumps(summary, indent=2, sort_keys=True) + "\n"
    out_full = capsys.readouterr().out
    assert out_full == (
        "dev: mean balanced accuracy 0.75 over 2 units (1 explained), 95% CI [0.5, 1.0]\n"
        f"Warning: the judge listed at least {bench_mod.LISTED_ALL_SHARE:.0%} of the texts for "
        "2 unit(s): u1, u2. An explanation that tells the judge to list every text looks like "
        "this, so read those explanations (#3303).\n"
    )

    cli_benchmark._write_summary(tmp_path, out_path, [{"u": 1}], ["u1"], meta_full, 2)
    out_part_slug = capsys.readouterr().out
    assert "These are 1 of the split's 2 units: not a random sample of it.\n" in out_part_slug

    meta_shuf = {**meta_full, "order": "shuffled"}
    cli_benchmark._write_summary(tmp_path, out_path, [{"u": 1}], ["u1"], meta_shuf, 2)
    out_part_shuf = capsys.readouterr().out
    assert "These are 1 of the split's 2 units: a random sample of it.\n" in out_part_shuf

    # _explanations: test split registry + custom file path.
    test_exp = tmp_path / bench_mod.TEST_EXPLANATIONS
    test_exp.parent.mkdir(parents=True, exist_ok=True)
    test_exp.write_text(json.dumps({"unit": "t1", "explanation": "e_test"}) + "\n")
    assert cli_benchmark._explanations(tmp_path, "test", "registry") == {"t1": "e_test"}
    custom = tmp_path / "custom.jsonl"
    custom.write_text(json.dumps({"unit": "c1", "explanation": "e_custom"}) + "\n")
    assert cli_benchmark._explanations(tmp_path, "dev", str(custom)) == {"c1": "e_custom"}

    # _judge: verifies ExplanationJudge construction, detect(), and answered().
    seen_judge = []

    class FakeJudge:
        def __init__(self, model):
            seen_judge.append(("init", model))

        def detect(self, explanation, windows):
            seen_judge.append(("detect", explanation, windows))
            return DetectionAnswer(active=[1])

    seen_ans = []
    orig_answered = judge_mod.answered

    def spy_answered(indices, total, kind):
        seen_ans.append((indices, total, kind))
        return orig_answered(indices, total, kind)

    monkeypatch.setattr(judge_mod, "ExplanationJudge", FakeJudge)
    monkeypatch.setattr(judge_mod, "answered", spy_answered)
    j = cli_benchmark._judge("m-judge")
    assert j("u/1", "fires on cats", ["cat", "dog"]) == [True, False]
    assert seen_judge == [
        ("init", "m-judge"),
        (
            "detect",
            "fires on cats",
            [TaskWindow(text="cat", tokens=["cat"]), TaskWindow(text="dog", tokens=["dog"])],
        ),
    ]
    assert seen_ans == [([1], 2, "detection")]

    # _file_judge: nested dir creation, "/" -> "--", render_prompt answer_path, error, and valid.
    monkeypatch.undo()
    render_args = []
    orig_render = judge_mod.ExplanationJudge.render_prompt

    def spy_render(cls, prompt, answer_path):
        render_args.append((cls, answer_path))
        return orig_render(cls, prompt, answer_path)

    monkeypatch.setattr(judge_mod.ExplanationJudge, "render_prompt", staticmethod(spy_render))
    jdir = tmp_path / "nested" / "prompts"
    fj = cli_benchmark._file_judge(jdir)
    assert fj("m/L0/N1", "fires on cats", ["cat", "dog"]) is None
    assert (jdir / "m--L0--N1.prompt.md").exists()
    assert render_args == [(DetectionAnswer, jdir / "m--L0--N1.json")]

    (jdir / "m--L0--N1.json").write_text(DetectionAnswer(active=[99]).model_dump_json())
    assert fj("m/L0/N1", "fires on cats", ["cat", "dog"]) is None
    assert (jdir / "m--L0--N1.error.txt").read_text().startswith("detection answer ")
    assert (jdir / "m--L0--N1.rejected.json").exists()

    (jdir / "m--L0--N1.json").write_text(DetectionAnswer(active=[1]).model_dump_json())
    assert fj("m/L0/N1", "fires on cats", ["cat", "dog"]) == [True, False]
    assert not (jdir / "m--L0--N1.error.txt").exists()


def test_concept_map_window_corpus_poles_math_and_io(tmp_path, record, monkeypatch):
    # window(): check exact WINDOW=20 bounds and start index.
    toks = [f"t{i} " for i in range(50)]
    ex = ActivatingExample(
        text="".join(toks),
        tokens=toks,
        activations=[0.0] * 25 + [1.0] + [0.0] * 24,
        max_activation=1.0,
        max_token_index=25,
    )
    w = concept_map.window(ex)
    assert w.startswith("t5 ") and w.endswith("t45") and "«t25 »" in w

    # corpus_family(): blend, dataset with colon, and fallback None.
    p_blend = SimpleNamespace(
        corpus_source=CorpusSource(
            dataset="d",
            blend="mixed-v2",
            revision="rev",
            files="*.parquet",
            documents=1,
            seed=0,
            max_chars=10,
            sha256="a" * 64,
        ),
        corpus="ignored",
    )
    assert concept_map.corpus_family(p_blend) == "mixed"
    p_ds = SimpleNamespace(
        corpus_source=SimpleNamespace(blend=None, dataset="wiki:en"), corpus="ignored"
    )
    assert concept_map.corpus_family(p_ds) == "wiki"
    assert concept_map.corpus_family(SimpleNamespace(corpus_source=None, corpus=None)) == ""

    # studied_poles(): skipped record first, older/newer/equal timestamps, all Pole fields.
    import openinterpretability.builder.archive.wiki as wiki_mod

    prov = ExperimentProvenance(
        corpus="wiki:en",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        dtype="float32",
        harness_version="0.6.4",
    )
    base_sub = record.submission.model_copy(
        update={"top_examples": [ex], "provenance": prov, "natural_language_explanation": "exp-new"}
    )
    t1 = datetime(2026, 1, 2, tzinfo=UTC)
    t2 = datetime(2026, 1, 5, tzinfo=UTC)
    r_other = record.model_copy(
        update={
            "submission": base_sub.model_copy(
                update={
                    "identifier": base_sub.identifier.model_copy(update={"model_name": "other"})
                }
            )
        }
    )
    r_new = record.model_copy(
        update={
            "submission": base_sub,
            "verdict": record.verdict.model_copy(update={"timestamp": t2, "status": "VERIFIED"}),
        }
    )
    r_eq = record.model_copy(
        update={
            "submission": base_sub.model_copy(update={"natural_language_explanation": "exp-tie"}),
            "verdict": record.verdict.model_copy(update={"timestamp": t2, "status": "VERIFIED"}),
        }
    )
    r_old = record.model_copy(
        update={
            "submission": base_sub.model_copy(update={"natural_language_explanation": "exp-old"}),
            "verdict": record.verdict.model_copy(update={"timestamp": t1, "status": "REFUTED"}),
        }
    )
    monkeypatch.setattr(wiki_mod, "load_archive", lambda _d: [r_other, r_new, r_eq, r_old])
    poles = concept_map.studied_poles({base_sub.identifier.model_name}, tmp_path)
    assert len(poles) == 1
    p0 = poles[0]
    assert p0.model == base_sub.identifier.model_name
    assert p0.slug == base_sub.identifier.slug
    assert p0.layer == base_sub.identifier.layer
    assert p0.neuron == base_sub.identifier.neuron_idx
    assert p0.pole == base_sub.identifier.pole
    assert p0.explanation == "exp-new"
    assert p0.status == "VERIFIED"
    assert p0.first == "2026-01-02"
    assert p0.corpus == "wiki"

    # centred(): int raw kills dtype=float removal; norm 0.5 kills > 0 vs > 1 and / vs *.
    raw = np.array([[2, 0], [1, 0]])
    unit_int, norms_int = concept_map.centred(raw, np.array([1, 0]))
    assert unit_int.dtype == float and np.allclose(unit_int, [[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(norms_int, [1.0, 0.0])
    unit, norms = concept_map.centred(np.array([[1.5, 0.0], [1.0, 0.0]]), np.array([1.0, 0.0]))
    assert np.allclose(unit, [[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(norms, [0.5, 0.0])

    # clusters(): first res len=17 (> 2*target) kills best = "", plus abs(len - target).
    leiden_seen = []

    class FakePart:
        def __init__(self, n, membership):
            self._n = n
            self.membership = membership

        def __len__(self):
            return self._n

    fake_igraph = SimpleNamespace(Graph=lambda n, edges: SimpleNamespace(n=n, edges=edges))

    def fake_find_partition(graph, part_cls, resolution_parameter, seed):
        assert graph is not None
        leiden_seen.append((graph.edges, resolution_parameter, seed))
        if resolution_parameter == 0.4:
            return FakePart(17, [0, 0, 1])
        if resolution_parameter == 0.5:
            return FakePart(17, [0, 1, 2])
        return FakePart(17, [2, 1, 0])

    fake_leiden = SimpleNamespace(
        RBConfigurationVertexPartition="RB", find_partition=fake_find_partition
    )
    monkeypatch.setitem(sys.modules, "igraph", fake_igraph)
    monkeypatch.setitem(sys.modules, "leidenalg", fake_leiden)
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    assert concept_map.clusters(vecs, k=1, target=8) == [0, 0, 1]
    assert leiden_seen[0][0] == [(0, 1), (1, 2)]

    def fake_find_partition_best(graph, part_cls, resolution_parameter, seed):
        if resolution_parameter == 0.4:
            return FakePart(3, [0, 0, 1])
        if resolution_parameter == 0.5:
            return FakePart(8, [0, 1, 2])
        return FakePart(12, [2, 1, 0])

    fake_leiden.find_partition = fake_find_partition_best
    assert concept_map.clusters(vecs, k=1, target=8) == [0, 1, 2]

    # layout(): spy umap.UMAP with 20 vectors, int init, non-zero x min, span < 1, int output.
    umap_seen = []

    class FakeUMAP:
        def __init__(self, **kw):
            umap_seen.append(("init", kw))

        def fit_transform(self, v):
            umap_seen.append(("fit", v))
            # x offset by +10.0 so min(0) != min(None); spans 0.6 and 0.3 (< 1); 1/3 -> 0.3333.
            out = np.zeros((len(v), 2))
            out[:, 0] = 10.0
            out[1] = [10.2, 0.1]
            out[2] = [10.6, 0.3]
            return out

    monkeypatch.setitem(sys.modules, "umap", SimpleNamespace(UMAP=FakeUMAP))
    vecs20 = np.eye(20)
    int_init = [(i, i + 1) for i in range(20)]
    coords = concept_map.layout(vecs20, init=int_init)
    assert umap_seen[0][1]["init"].dtype == float
    assert umap_seen[0][1]["n_neighbors"] == 15
    assert umap_seen[1][1] is vecs20
    assert coords[0] == (0.0, 0.0)
    assert coords[1] == (0.3333, 0.3333)
    assert coords[2] == (1.0, 1.0)

    class FakeIntUMAP:
        def __init__(self, **_kw):
            pass

        def fit_transform(self, _v):
            return np.array([[0, 0], [1, 0], [3, 0]])

    monkeypatch.setitem(sys.modules, "umap", SimpleNamespace(UMAP=FakeIntUMAP))
    assert concept_map.layout(vecs) == [(0.0, 0.0), (0.3333, 0.0), (1.0, 0.0)]

    # place_new(): zero-positive weights fallback, cumulative cluster votes, 4-decimal round.
    old_vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    old_pts = [
        {"x": 0.0, "y": 0.0, "cluster": 1},
        {"x": 1.0, "y": 0.0, "cluster": 2},
        {"x": 0.0, "y": 1.0, "cluster": 2},
    ]
    # Negative sim with all old -> weights fallback to ones -> mean (1/3, 1/3), cluster 2 (2 vs 1).
    placed_neg = concept_map.place_new(old_vecs, old_pts, np.array([[-1.0, -1.0]]), k=3)
    assert placed_neg == [(0.3333, 0.3333, 2)]

    # Cumulative votes: cluster 2 gets 0.4 + 0.4 = 0.8 > cluster 1's 0.5 (kills = vs +=).
    ov2 = np.array([[1.0, 0.0], [0.8, 0.6], [0.8, -0.6]])
    op2 = [
        {"x": 0.0, "y": 0.0, "cluster": 1},
        {"x": 1.0, "y": 0.0, "cluster": 2},
        {"x": 1.0, "y": 1.0, "cluster": 2},
    ]
    # Cluster 2 sums to 1.6 > 1.0, whereas replacing += with = gives 0.8 < 1.0.
    placed_vote = concept_map.place_new(ov2, op2, np.array([[1.0, 0.0]]), k=3)
    assert placed_vote[0][2] == 2

    # _point(): exact keys and 4-decimal norm rounding.
    pt = concept_map._point(p0, 0.1, 0.2, 3, 0.12346)
    assert pt == {
        "model": p0.model,
        "slug": p0.slug,
        "layer": p0.layer,
        "neuron": p0.neuron,
        "pole": p0.pole,
        "x": 0.1,
        "y": 0.2,
        "cluster": 3,
        "norm": 0.1235,
        "first": "2026-01-02",
        "corpus": "wiki",
    }

    # _start(), _extend(), _fit(), build(), _shared(), write(), load().
    p1 = concept_map.Pole("m", "s1", 0, 1, "positive", ("a",), "e1", "VERIFIED", "2026-01-01", "c")
    p2 = concept_map.Pole("m", "s2", 0, 2, "positive", ("b",), "e2", "VERIFIED", "2026-01-01", "c")
    p3 = concept_map.Pole("m", "s3", 0, 3, "positive", ("c",), "e3", "VERIFIED", "2026-01-01", "c")
    old_map = {
        "version": 2,
        "fitted": "2025-01-01",
        "centre": [0.0, 0.0],
        "points": [
            {"slug": "s1", "x": 0, "y": 1, "cluster": 0},
            {"slug": "s2", "x": 1, "y": 0, "cluster": 1},
        ],
    }
    vecs3 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    st_only_old = concept_map._start([p1, p2], vecs3[:2], old_map)
    assert st_only_old.dtype == float
    st = concept_map._start([p1, p2, p3], vecs3, old_map)
    assert st.dtype == float
    assert np.allclose(st, [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])

    _, ext_pts = concept_map._extend([p1, p2, p3], vecs3, old_map)
    assert ext_pts[0]["y"] == 1 and ext_pts[1]["y"] == 0 and ext_pts[2]["y"] == 0.0

    # _fit with old=None must call place(vectors) without init kwarg and preserve (x, y).
    _, fit_pts = concept_map._fit(
        [p1, p2], vecs3[:2], None, lambda v: [(0.1, 0.2), (0.3, 0.4)], lambda v: [0, 1]
    )
    assert fit_pts[0]["x"] == 0.1 and fit_pts[0]["y"] == 0.2

    # build(refit=True) resets fitted to today and checks _shared fields & UTC date.
    tz_seen = []

    class FakeDatetime:
        @classmethod
        def now(cls, tz=None):
            tz_seen.append(tz)
            return datetime(2026, 7, 9, 12, 0, tzinfo=tz)

    monkeypatch.setattr(concept_map, "datetime", FakeDatetime)
    built = concept_map.build(
        [p1, p2],
        lambda texts: np.array([[0.1234567, 0.0]]) if texts == ["a"] else np.array([[0.0, 1.0]]),
        old=old_map,
        refit=True,
        place=lambda v, init=None: [(0.1, 0.2), (0.3, 0.4)],
        group=lambda v: [0, 1],
    )
    assert tz_seen == [UTC]
    assert built["version"] == 3
    assert built["fitted"] == "2026-07-09"
    assert built["date"] == "2026-07-09"
    assert built["embedder"] == concept_map.EMBEDDER
    assert "coverage" in built
    assert built["centre"] == [0.061728, 0.5]

    # write() + load(): nested dir, non-ASCII, indent=1, single centre key, ensure_ascii=False.
    out_file = tmp_path / "deep" / "dir" / "shared.json"
    sample_map = {
        "version": 1,
        "note": "café",
        "points": [{"slug": "s1", "name": "naïve"}],
        "centre": [0.1, 0.2],
    }
    dumps_kwargs = []
    orig_dumps = json.dumps

    def spy_dumps(obj, **kw):
        dumps_kwargs.append(kw)
        return orig_dumps(obj, **kw)

    monkeypatch.setattr(concept_map.json, "dumps", spy_dumps)
    concept_map.write(sample_map, out_file)
    assert dumps_kwargs[0].get("ensure_ascii") is False
    assert dumps_kwargs[1].get("ensure_ascii") is False
    raw_txt = out_file.read_text(encoding="utf-8")
    assert "café" in raw_txt and "naïve" in raw_txt
    assert raw_txt.startswith('{\n "version": 1,')
    assert raw_txt.count('"centre"') == 1
    assert concept_map.load(out_file) == sample_map
    assert concept_map.load(tmp_path / "missing.json") is None


def test_cli_review_helpers_and_untested_functions(tmp_path, record, monkeypatch, capsys):
    import transformers

    import openinterpretability.agents.reviewer as rev_mod
    import openinterpretability.builder.archive.wiki as wiki_mod
    import openinterpretability.cli as cli_mod
    import openinterpretability.cli.auditing.cli_evidence as cli_ev_mod
    import openinterpretability.core.costs as costs_mod
    import openinterpretability.crossmodel.crossref as crossref_mod
    import openinterpretability.crossmodel.sisters as sisters_mod
    import openinterpretability.harness.confounds as conf_mod
    import openinterpretability.scans.partner_context as partner_mod

    sub = record.submission

    # load_submission: raw submission vs AuditRecord (_clear_costs).
    sub_file = tmp_path / "sub.json"
    sub_file.write_text(sub.model_dump_json())
    assert cli_review.load_submission(sub_file) == sub

    rec_file = tmp_path / "rec.json"
    rec_file.write_text(record.model_dump_json())
    cleared = []
    monkeypatch.setattr(cli_mod, "_clear_costs", lambda s: cleared.append(s) or s)
    assert cli_review.load_submission(rec_file) == sub
    assert cleared == [sub]

    # sisters_text: skip wiki, exclude forwarding, count the sister bullet lines.
    section = "hdr\n- a\n- b\n"
    sis_calls = []
    monkeypatch.setattr(
        sisters_mod,
        "sister_context",
        lambda ident, wd, role, exclude=(): sis_calls.append((ident, wd, role, exclude)) or section,
    )
    assert cli_review.sisters_text(sub.identifier, "", "reviewer", ("ex",)) == ""
    assert cli_review.sisters_text(sub.identifier, Path("w"), "reviewer", ("ex",)) == section
    assert sis_calls == [(sub.identifier, Path("w"), "reviewer", ("ex",))]
    assert capsys.readouterr().err == "Showing the reviewer 2 studied sister neurons\n"

    # partners_text: skip wiki vs real wiki_dir.
    pc_calls = []
    monkeypatch.setattr(
        partner_mod,
        "partner_context",
        lambda ident, corr, wiki: pc_calls.append((ident, corr, wiki)) or "PARTNERS",
    )
    ev = SimpleNamespace(identifier=sub.identifier, correlated_neurons=[("n1", 0.5)])
    assert cli_review.partners_text(ev, "") == "PARTNERS"
    assert cli_review.partners_text(ev, Path("w")) == "PARTNERS"
    assert pc_calls == [
        (sub.identifier, [("n1", 0.5)], None),
        (sub.identifier, [("n1", 0.5)], Path("w")),
    ]

    # aligned_latents_text: empty rows, skip wiki -> {}, real wiki -> registry explanations.
    monkeypatch.setattr(crossref_mod, "load_rows", lambda: {})
    assert cli_review.aligned_latents_text(sub, Path("w")) == ""
    assert f"warning: no aligned latents for {sub.identifier.slug}\n" == capsys.readouterr().err

    desc_calls = []
    monkeypatch.setattr(crossref_mod, "load_rows", lambda: {sub.identifier.slug: ["row1"]})
    monkeypatch.setattr(wiki_mod, "load_archive", lambda wd: ["ARCH", wd])
    monkeypatch.setattr(crossref_mod, "registry_explanations", lambda a: {"reg": a})
    monkeypatch.setattr(
        crossref_mod,
        "describe",
        lambda rows, reg=None: desc_calls.append((rows, reg)) or "DESC",
    )
    monkeypatch.setattr(crossref_mod, "format_for_reviewer", lambda d: f"FMT:{d}")
    assert cli_review.aligned_latents_text(sub, "") == "FMT:DESC"
    assert cli_review.aligned_latents_text(sub, Path("w")) == "FMT:DESC"
    assert desc_calls == [
        (["row1"], {}),
        (["row1"], {"reg": ["ARCH", Path("w")]}),
    ]

    # write_review_prompt: 2-level nested parent, second call (exist_ok), default latents="".
    emit_file = tmp_path / "deep" / "nested" / "rev.prompt.md"
    monkeypatch.setattr(cli_ev_mod, "answer_path", lambda p, sfx: p.with_name(f"ans{sfx}"))
    monkeypatch.setattr(
        rev_mod.ReviewerAgent,
        "probe_prompt",
        staticmethod(
            lambda s, n, fs, lat: (assert_sub := s is sub) and f"TASK:{assert_sub}:{n}:{fs}:{lat}"
        ),
    )
    monkeypatch.setattr(
        rev_mod.ReviewerAgent,
        "render_prompt",
        staticmethod(lambda cls, task, ans: f"REND:{cls.__name__}:{task}:{ans.name}"),
    )
    cli_review.write_review_prompt(sub, emit_file, 12, True)
    assert emit_file.read_text() == "REND:ProbeSet:TASK:True:12:True::ans.probes.json"
    capsys.readouterr()
    cli_review.write_review_prompt(sub, emit_file, 12, True, "LAT")
    assert emit_file.read_text() == "REND:ProbeSet:TASK:True:12:True:LAT:ans.probes.json"
    assert capsys.readouterr().out == (
        f"Reviewer prompt: {emit_file} (answer in {emit_file.with_name('ans.probes.json')})\n"
    )

    # write_token_check: stem stripping, revision forwarding, prompt output, submission non-None.
    probes_list = [
        AdversarialProbe(
            text=f"hello {i}",
            expected_active=(i < 5),
            rationale="r",
            rival_expected_active=[],
        )
        for i in range(10)
    ]
    probes_path = tmp_path / "u.probes.json"
    probes_path.write_text(ProbeSet(probes=probes_list).model_dump_json())
    tok_calls = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda m, revision=None: tok_calls.append((m, revision)) or "TOK"),
    )
    monkeypatch.setattr(
        rev_mod.ReviewerAgent,
        "token_check_prompt",
        staticmethod(lambda s, ps, tok, flags: f"CHK:{s is not None}:{len(ps)}:{tok}:{flags}"),
    )
    from openinterpretability.agents import label_flags

    monkeypatch.setattr(label_flags, "flag_probes", lambda *a: None)  # no key: no flags
    sub_rev = sub.model_copy(
        update={
            "provenance": ExperimentProvenance(
                corpus="c",
                corpus_sha256="a" * 64,
                n_snippets=1,
                tokens_scanned=10,
                selection="random",
                model_revision="rev9",
                dtype="float32",
                harness_version="0.6.4",
            )
        }
    )
    cli_review.write_token_check(sub_rev, probes_path)
    check_md = tmp_path / "u.check.prompt.md"
    assert tok_calls == [(sub.identifier.model_name, "rev9")]
    assert check_md.read_text() == "REND:ProbeSet:CHK:True:10:TOK:None:u.probes.json"
    assert capsys.readouterr().out == (
        f"Token check: {check_md} (answer by rewriting {probes_path})\n"
    )

    # check_review_options: exact errors and valid combinations.
    with pytest.raises(click.UsageError) as e1:
        cli_review.check_review_options("", None, None, None, Path("s"), None)
    assert e1.value.message == "--out is required when --wiki-dir '' skips the registry."

    with pytest.raises(click.UsageError) as e2:
        cli_review.check_review_options(Path("w"), None, probes_path, None, Path("s"), None)
    assert (
        e2.value.message
        == "--agent-model is required with --probes: name the model that wrote them."
    )

    with pytest.raises(click.UsageError) as e3:
        cli_review.check_review_options(Path("w"), None, probes_path, "m", None, Path("c"))
    assert e3.value.message == (
        "--explanation-scores is required (from `open-interpretability score`, "
        "docs/PROTOCOL.md §4); without --probes, --corpus <the scan's corpus> also works."
    )

    # Valid combinations that kill mutations of the guards.
    cli_review.check_review_options(Path("w"), None, None, None, Path("s"), None)
    cli_review.check_review_options(Path("w"), None, None, None, None, Path("c"))
    cli_review.check_review_options(Path("w"), None, None, None, None, None, inverse=True)

    # refuse_unisolated: two blocked paths -> exact message.
    u_path = usage_path(probes_path)
    u_path.write_text(
        ExternalUsage(
            model="external/x",
            forbidden_reads=["/secret/a", "/secret/b"],
        ).model_dump_json()
    )
    with pytest.raises(click.ClickException) as e4:
        cli_review.refuse_unisolated(probes_path)
    assert e4.value.message == (
        f"The reviewer that wrote {probes_path} read blocked paths (/secret/a, /secret/b). "
        "They can hold probe activations (docs/PROTOCOL.md §2). Ask a new reviewer."
    )
    u_path.unlink()
    cli_review.refuse_unisolated(probes_path)

    # warn_self_review: exact stderr string.
    cli_review.warn_self_review(sub.submitting_agent_model, sub)
    assert capsys.readouterr().err == (
        f"warning: {sub.submitting_agent_model} both proposed and reviewed this, so the review is "
        "not independent. It will be recorded and badged as self-reviewed; a different reviewer "
        "model is preferred (docs/PROTOCOL.md §2).\n"
    )

    # warn_unequal_lengths: bool(submission.first_token_floor) is True.
    lw_calls = []
    monkeypatch.setattr(
        conf_mod,
        "length_warning",
        lambda ps, tok, floor: lw_calls.append((ps, tok, floor)) or "short",
    )
    sub_floor = sub.model_copy(update={"first_token_floor": 1.25})
    cli_review.warn_unequal_lengths(probes_list, SimpleNamespace(tokenizer="TOK"), sub_floor)
    assert lw_calls == [(probes_list, "TOK", True)]
    assert capsys.readouterr().err == "warning: short\n"

    # review_probes: probes_file branch + LLM branch.
    ext_calls, gen_calls = [], []
    monkeypatch.setattr(costs_mod, "add_external", lambda *a: ext_calls.append(a))

    class FakeReviewer:
        model = "rev-m"

        def generate_probes(self, s, n, full_snippets, related):
            gen_calls.append((s, n, full_snippets, related))
            return ProbeSet(probes=probes_list)

    assert cli_review.review_probes(FakeReviewer(), sub, probes_path, 10, False) == probes_list
    assert ext_calls == [("reviewer", "rev-m", tmp_path / "u.prompt.md", probes_path)]

    assert cli_review.review_probes(FakeReviewer(), sub, None, 12, True) == probes_list
    assert gen_calls == [(sub, 12, True, "")]
    assert capsys.readouterr().err == "Generating 12 adversarial probes with rev-m…\n"
