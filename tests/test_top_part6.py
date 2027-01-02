"""Unit tests for cli_corpus and cli_baseline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer
from openinterpretability.cli import cli, cli_corpus
from openinterpretability.cli.auditing import cli_baseline
from openinterpretability.core.analysis.explanation import (
    ExplanationScores,
    JudgeScore,
    ScoredWindow,
)
from openinterpretability.core.analysis.patchscope import PatchscopeReading, PatchscopeReadout
from openinterpretability.core.profiles import (
    DictionaryProfile,
    HeadProfile,
    SuperpositionMember,
    SuperpositionProfile,
)
from openinterpretability.core.schemas import (
    ExperimentProvenance,
    FeatureIdentifier,
    HeadIdentifier,
)
from openinterpretability.corpora.blends import DEFAULT_DATASET
from openinterpretability.corpora.corpus import LAYOUTS, PRESETS
from openinterpretability.scans.baseline import METRICS, BaselineRow


def test_cli_corpus_options_checks_report_and_commands(tmp_path, monkeypatch, capsys):
    params = {p.name: p for p in cli_corpus.corpus.params}
    assert params["dataset"].default == DEFAULT_DATASET
    assert params["dataset"].show_default is True
    assert "A blend of presets" in params["dataset"].help
    assert "Glob of Parquet files" in params["files"].help
    assert "Column holding the text" in params["text_column"].help
    assert "Dataset branch" in params["revision"].help
    assert list(params["layout"].type.choices) == list(LAYOUTS)
    assert params["documents"].default == 500 and params["documents"].show_default is True
    assert params["documents"].type.min == 1
    assert params["seed"].default == 0 and params["seed"].show_default is True
    assert params["seed"].type is click.INT
    assert params["max_chars"].default == 3000 and params["max_chars"].show_default is True
    assert params["max_chars"].type.min == 1
    assert params["docs_per_row_group"].type.min == 1
    assert params["first"].is_flag is True and params["ascii_"].is_flag is True
    assert params["detect_lang"].is_flag is True and params["detect_code"].is_flag is True
    assert params["chat_template"].metavar == "MODEL"
    assert params["same_as"].type.exists is True and params["same_as"].type.dir_okay is False
    assert params["same_as"].type.type is Path
    assert params["out"].default == Path("corpus.jsonl") and params["out"].show_default is True
    assert params["out"].type.type is Path

    cc_params = {p.name: p for p in cli_corpus.corpus_cache.params}
    assert cc_params["clear"].is_flag is True
    assert cc_params["clear"].help == "Delete everything cached."

    with pytest.raises(
        click.UsageError, match=r"^--detect-lang and --lang-pattern both set the languages\.$"
    ):
        cli_corpus._check_dataset("d", None, "f", "pat", True, False)

    code_preset = SimpleNamespace(code_language_column="lang")
    cli_corpus._check_dataset("gh", code_preset, None, None, False, False)
    with pytest.raises(
        click.UsageError, match=r"^'gh' has exact programming languages: no --detect-code\.$"
    ):
        cli_corpus._check_dataset("gh", code_preset, None, None, False, True)

    with pytest.raises(
        click.UsageError, match=r"^--files is required for 'org/d', which is not a preset\.$"
    ):
        cli_corpus._check_dataset("org/d", None, None, None, False, False)

    src_full = SimpleNamespace(
        documents=8,
        lang_detector="fasttext",
        code_detector="magika",
        license="MIT",
        components=[SimpleNamespace(documents=5), SimpleNamespace(documents=3)],
    )
    cli_corpus._report(src_full, Path("c.jsonl"), 10)
    cap = capsys.readouterr()
    assert cap.out == f"Wrote 8 documents to c.jsonl: {src_full}\nLicence: MIT\n"
    assert cap.err == (
        "Languages detected by fasttext\n"
        "Programming languages detected by magika\n"
        "warning: only 8 of 10 documents found\n"
    )

    src_min = SimpleNamespace(
        documents=10,
        lang_detector=None,
        code_detector=None,
        license=None,
        components=[],
    )
    cli_corpus._report(src_min, Path("c.jsonl"), 10)
    cap2 = capsys.readouterr()
    assert cap2.out == (
        f"Wrote 10 documents to c.jsonl: {src_min}\nLicence: not stated on the dataset card\n"
    )
    assert cap2.err == ""

    import openinterpretability.cli.auditing.cli_review as cli_review_mod
    import openinterpretability.corpora.blends as blends_mod
    import openinterpretability.corpora.corpus as corpus_mod
    import openinterpretability.corpora.corpus_cache as cc_mod
    import openinterpretability.corpora.corpus_rebuild as rebuild_mod

    runner = CliRunner()
    rec_file = tmp_path / "rec.json"
    rec_file.write_text("{}")

    r_bad_same = runner.invoke(
        cli, ["corpus", "--same-as", str(rec_file), "--docs", "5", "--seed", "1"]
    )
    assert r_bad_same.exit_code != 0
    assert "--same-as sets the source, so not with: documents, seed." in r_bad_same.output

    monkeypatch.setattr(cli_review_mod, "load_submission", lambda p: ("SUB", p))
    monkeypatch.setattr(rebuild_mod, "scanned_source", lambda s: ("SRC", s))
    monkeypatch.setattr(
        rebuild_mod, "rebuild", lambda _s, _o: (_ for _ in ()).throw(ValueError("bad sha"))
    )
    r_same_err = runner.invoke(
        cli, ["corpus", "--same-as", str(rec_file), "--out", str(tmp_path / "o.jsonl")]
    )
    assert r_same_err.exit_code != 0
    assert f"{rec_file}: bad sha" in r_same_err.output

    seen_rebuild = []
    monkeypatch.setattr(
        rebuild_mod,
        "rebuild",
        lambda src, out: seen_rebuild.append((src, out)) or src_min,
    )
    r_same_ok = runner.invoke(
        cli, ["corpus", "--same-as", str(rec_file), "--out", str(tmp_path / "o.jsonl")]
    )
    assert r_same_ok.exit_code == 0, r_same_ok.output
    assert seen_rebuild == [(("SRC", ("SUB", rec_file)), tmp_path / "o.jsonl")]
    assert f"Wrote 10 documents to {tmp_path / 'o.jsonl'}:" in r_same_ok.output

    r_bad_blend2 = runner.invoke(cli, ["corpus", "--dataset", "mixed", "--first", "--detect-lang"])
    assert r_bad_blend2.exit_code != 0
    assert (
        "--first, --detect-lang: set per preset, so not with the blend 'mixed'."
        in r_bad_blend2.output
    )

    for flag, val in [
        ("--files", "a.parquet"),
        ("--text-column", "t"),
        ("--revision", "main"),
        ("--layout", list(LAYOUTS)[0]),
        ("--docs-per-row-group", "5"),
        ("--first", None),
        ("--lang-pattern", "en"),
        ("--detect-lang", None),
        ("--detect-code", None),
        ("--chat-template", "m"),
    ]:
        argv = ["corpus", "--dataset", "mixed", flag] + ([val] if val is not None else [])
        r_bad_blend = runner.invoke(cli, argv)
        assert r_bad_blend.exit_code != 0
        assert f"{flag}: set per preset, so not with the blend 'mixed'." in r_bad_blend.output

    blend_calls = []
    monkeypatch.setattr(
        blends_mod,
        "build_blend",
        lambda ds, out, **kw: blend_calls.append((ds, out, kw)) or src_full,
    )
    r_blend = runner.invoke(
        cli,
        [
            "corpus",
            "--dataset",
            "mixed",
            "--docs",
            "10",
            "--seed",
            "3",
            "--max-chars",
            "200",
            "--ascii",
            "--out",
            str(tmp_path / "b.jsonl"),
        ],
    )
    assert r_blend.exit_code == 0, r_blend.output
    assert blend_calls == [
        (
            "mixed",
            tmp_path / "b.jsonl",
            {"documents": 10, "seed": 3, "max_chars": 200, "ascii": True},
        )
    ]
    assert "  5 from " in r_blend.output and "  3 from " in r_blend.output
    assert f"Wrote 8 documents to {tmp_path / 'b.jsonl'}:" in r_blend.output

    hub_calls = []
    monkeypatch.setattr(
        corpus_mod,
        "build_from_hub",
        lambda ds, out, **kw: hub_calls.append((ds, out, kw)) or src_min,
    )
    preset_name = next(iter(PRESETS))
    p_obj = PRESETS[preset_name]
    r_preset = runner.invoke(
        cli,
        ["corpus", "--dataset", preset_name, "--out", str(tmp_path / "p.jsonl")],
    )
    assert r_preset.exit_code == 0, r_preset.output
    assert hub_calls[0] == (
        p_obj.dataset,
        tmp_path / "p.jsonl",
        {
            "files": p_obj.files,
            "text_column": p_obj.text_column,
            "revision": p_obj.revision,
            "layout": p_obj.layout,
            "documents": 500,
            "seed": 0,
            "max_chars": 3000,
            "docs_per_row_group": p_obj.docs_per_row_group,
            "first": False,
            "ascii": False,
            "lang_pattern": p_obj.lang_pattern,
            "detect_lang": False,
            "code_language_column": p_obj.code_language_column,
            "detect_code": False,
            "chat_template": p_obj.chat_template,
        },
    )

    hub_calls.clear()
    r_preset_dl = runner.invoke(
        cli,
        ["corpus", "--dataset", preset_name, "--detect-lang", "--out", str(tmp_path / "p2.jsonl")],
    )
    assert r_preset_dl.exit_code == 0, r_preset_dl.output
    assert hub_calls[0][2]["lang_pattern"] is None
    assert hub_calls[0][2]["detect_lang"] is True

    hub_calls.clear()
    r_custom = runner.invoke(
        cli,
        [
            "corpus",
            "--dataset",
            "org/custom",
            "--files",
            "*.parquet",
            "--out",
            str(tmp_path / "c.jsonl"),
        ],
    )
    assert r_custom.exit_code == 0, r_custom.output
    assert hub_calls[0] == (
        "org/custom",
        tmp_path / "c.jsonl",
        {
            "files": "*.parquet",
            "text_column": "text",
            "revision": None,
            "layout": None,
            "documents": 500,
            "seed": 0,
            "max_chars": 3000,
            "docs_per_row_group": 20,
            "first": False,
            "ascii": False,
            "lang_pattern": None,
            "detect_lang": False,
            "code_language_column": None,
            "detect_code": False,
            "chat_template": None,
        },
    )

    monkeypatch.setattr(
        corpus_mod,
        "build_from_hub",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("no template")),
    )
    r_hub_err = runner.invoke(cli, ["corpus", "--dataset", "org/custom", "--files", "*.parquet"])
    assert r_hub_err.exit_code != 0 and "no template" in r_hub_err.output

    monkeypatch.setattr(cc_mod.ParquetCache, "default", classmethod(lambda _cls: None))
    assert (
        runner.invoke(cli, ["corpus-cache"]).output
        == "The corpus cache is off ($OPENINTERPRETABILITY_CORPUS_CACHE).\n"
    )

    fake_cc = SimpleNamespace(
        root=Path("/cc"),
        clear=lambda: 3,
        entries=lambda: ["e1", "e2"],
        size=lambda: 1_250_000_000,
        max_bytes=5_000_000_000,
    )
    monkeypatch.setattr(cc_mod.ParquetCache, "default", classmethod(lambda _cls: fake_cc))
    assert runner.invoke(cli, ["corpus-cache", "--clear"]).output == "Deleted 3 entries from /cc\n"
    assert runner.invoke(cli, ["corpus-cache"]).output == "/cc: 2 entries, 1.25 of 5 GB\n"


def _make_scored_record(record, *, ident=None, with_fuzz=True, with_emb=True, with_prov=True):
    w_det = ScoredWindow(
        text="hello world",
        tokens=["hello", " world"],
        highlighted=[1],
        activations=[0.0, 1.5],
        label=True,
        quantile=0,
    )
    w_fuz = ScoredWindow(
        text="fuzz text",
        tokens=["fuzz", " text"],
        highlighted=[0],
        activations=[1.0, 0.0],
        label=True,
        quantile=0,
    )
    js = JudgeScore(
        balanced_accuracy=0.8,
        true_positive_rate=0.8,
        false_positive_rate=0.2,
        recall_by_quantile=[],
    )
    scores = ExplanationScores(
        slug=(ident or record.submission.identifier).slug,
        explanation="agent exp",
        judge_model="external/glm-5.3-flash",
        seed=42,
        threshold=0.5,
        window_tokens=16,
        quantiles=2,
        quantile_edges=[0.5, 1.0],
        corpus="c",
        corpus_sha256="a" * 64,
        candidate_windows=4,
        active_windows=2,
        detection=js,
        fuzzing=js if with_fuzz else None,
        detection_windows=[w_det],
        fuzzing_windows=[w_fuz] if with_fuzz else [],
        embedding_model="emb-m" if with_emb else None,
        embedding_auroc=0.9 if with_emb else None,
    )
    prov = (
        ExperimentProvenance(
            corpus="c",
            corpus_sha256="a" * 64,
            n_snippets=2,
            tokens_scanned=20,
            selection="random",
            dtype="float32",
            harness_version="0.6.4",
        )
        if with_prov
        else None
    )
    sub = record.submission.model_copy(
        update={
            "identifier": ident or record.submission.identifier,
            "provenance": prov,
        }
    )
    return record.model_copy(
        update={
            "submission": sub,
            "verdict": record.verdict.model_copy(update={"explanation_scores": scores}),
        }
    )


def test_cli_baseline_helpers_and_commands(tmp_path, record, monkeypatch, capsys):
    import openinterpretability.benchmarks.neuronpedia_baseline as np_base_mod
    import openinterpretability.builder.archive.wiki as wiki_mod
    import openinterpretability.cli as cli_mod
    import openinterpretability.cli.auditing.cli_score as cli_score_mod
    import openinterpretability.crossmodel.crossref as crossref_mod
    import openinterpretability.harness.explanation_scores as h_es_mod
    import openinterpretability.harness.patchscope as h_ps_mod
    import openinterpretability.harness.units as h_units_mod
    import openinterpretability.reproduction.reproduce as reproduce_mod
    import openinterpretability.scans.baseline as base_mod

    pb_p = {p.name: p for p in cli_baseline.patchscope_baseline.params}
    assert pb_p["work_dir"].default == "exchange/patchscope-baseline"
    assert pb_p["work_dir"].show_default is True and pb_p["work_dir"].type.type is Path
    assert pb_p["judge_model"].default == "external/glm-5.3-flash"
    assert pb_p["judge_model"].show_default is True
    assert pb_p["out"].default == "docs/analyses/patchscope-baseline"
    assert pb_p["out"].show_default is True and pb_p["out"].type.type is Path

    nb_p = {p.name: p for p in cli_baseline.neuronpedia_baseline.params}
    assert nb_p["work_dir"].default == "exchange/neuronpedia-baseline"
    assert nb_p["work_dir"].show_default is True and nb_p["work_dir"].type.type is Path
    assert nb_p["judge_model"].default == "external/glm-5.3-flash"
    assert nb_p["judge_model"].show_default is True
    assert nb_p["out"].default == "docs/analyses/neuronpedia-baseline"
    assert nb_p["out"].show_default is True and nb_p["out"].type.type is Path

    bad_ans = tmp_path / "bad.json"
    bad_ans.write_text("not-json")
    with pytest.raises(click.ClickException) as exc:
        cli_baseline._answer(DetectionAnswer, bad_ans)
    assert f"{bad_ans} is not a valid answer; judge it again:" in exc.value.message

    rec_full = _make_scored_record(record, with_fuzz=True, with_emb=True, with_prov=True)
    rec_nofuz = _make_scored_record(record, with_fuzz=False, with_emb=False, with_prov=False)
    rec_emb_only_model = rec_full.model_copy(
        update={
            "verdict": rec_full.verdict.model_copy(
                update={
                    "explanation_scores": rec_full.verdict.explanation_scores.model_copy(
                        update={"embedding_auroc": None}
                    )
                }
            )
        }
    )

    def spy_eid(r):
        assert r is not None
        return f"exp-{r.submission.identifier.neuron_idx}"

    monkeypatch.setattr(wiki_mod, "experiment_id", spy_eid)

    hp = HeadProfile(
        mean_output=[0.1],
        mean_tokens=1,
        previous_token_score=0.0,
        duplicate_token_score=0.0,
        induction_score=0.0,
        pattern_sequences=1,
        pattern_length=2,
        pattern_seed=0,
    )
    dp = DictionaryProfile(
        kind="sae",
        repo="r/d",
        path="p",
        input_site="resid_post",
        output_site="resid_post",
        activation="relu",
        n_features=1,
        density=0.1,
        tokens=1,
    )
    sp = SuperpositionProfile(
        members=[
            SuperpositionMember(neuron_idx=0, weight=0.6),
            SuperpositionMember(neuron_idx=1, weight=0.8),
        ],
        method="m",
        source="s",
    )
    rec_prof = rec_full.model_copy(
        update={
            "submission": rec_full.submission.model_copy(
                update={
                    "head_profile": hp,
                    "dictionary_profile": dp,
                    "superposition_profile": sp,
                }
            )
        }
    )
    task = cli_baseline._task(rec_prof, "base exp")
    assert task.identifier == rec_full.submission.identifier
    assert task.head_profile == hp
    assert task.dictionary_profile == dp
    assert task.superposition_profile == sp
    assert task.explanation == "base exp"
    assert task.threshold == 0.5 and task.window_tokens == 16 and task.quantiles == 2
    assert task.quantile_edges == [0.5, 1.0] and task.seed == 42
    assert task.corpus == "c" and task.corpus_sha256 == "a" * 64
    assert task.candidate_windows == 4 and task.active_windows == 2
    assert len(task.detection) == 1 and task.detection[0].text == "hello world"
    assert task.detection[0].tokens == ["hello", " world"]
    assert task.detection[0].highlighted == [1]
    assert len(task.fuzzing) == 1 and task.fuzzing[0].text == "fuzz text"

    rf1 = cli_baseline._row_fields(rec_full, "rd", "be", True)
    assert rf1["experiment_id"] == f"exp-{rec_full.submission.identifier.neuron_idx}"
    assert rf1["slug"] == rec_full.submission.identifier.slug
    assert rf1["status"] == rec_full.verdict.status
    assert rf1["selection"] == "random" and rf1["dev"] is True
    assert rf1["reading"] == "rd" and rf1["agent_explanation"] == "agent exp"
    assert rf1["baseline_explanation"] == "be"
    assert rf1["judge_model"] == "external/glm-5.3-flash"
    assert rf1["baseline"] == dict.fromkeys(METRICS)
    assert cli_baseline._row_fields(rec_nofuz, "rd", None, False)["selection"] is None

    task_path = tmp_path / "j" / "exp-1.task.json"
    task_path.parent.mkdir(parents=True)
    written_tasks = []
    seen_suffixes = []
    orig_sibling = cli_score_mod._sibling

    def spy_sibling(p, sfx):
        seen_suffixes.append(sfx)
        return orig_sibling(p, sfx)

    def fake_write_task(t, p):
        written_tasks.append((t, p))
        p.write_text("{}")

    monkeypatch.setattr(cli_score_mod, "_sibling", spy_sibling)
    monkeypatch.setattr(cli_score_mod, "_write_task", fake_write_task)
    assert cli_baseline._judged(rec_full, "be", task_path) is None
    assert seen_suffixes == [".detection.json", ".fuzzing.json"]
    assert len(written_tasks) == 1 and written_tasks[0][1] == task_path
    assert written_tasks[0][0].explanation == "be"
    assert cli_baseline._judged(rec_full, "be", task_path) is None
    assert len(written_tasks) == 1

    det_file = cli_score_mod._sibling(task_path, ".detection.json")
    fuz_file = cli_score_mod._sibling(task_path, ".fuzzing.json")
    det_file.write_text(DetectionAnswer(active=[1]).model_dump_json())
    assert cli_baseline._judged(rec_full, "be", task_path) is None

    det_only = cli_baseline._judged(rec_nofuz, "be", task_path)
    assert det_only == ([True], None, {"detection_answer": [1], "fuzzing_answer": None})

    fuz_file.write_text(FuzzingAnswer(correct=[1]).model_dump_json())
    both = cli_baseline._judged(rec_full, "be", task_path)
    assert both == ([True], [True], {"detection_answer": [1], "fuzzing_answer": [1]})

    det_file.write_text(DetectionAnswer(active=[99]).model_dump_json())
    with pytest.raises(ValueError, match=r"^detection answer "):
        cli_baseline._judged(rec_full, "be", task_path)
    det_file.write_text(DetectionAnswer(active=[1]).model_dump_json())
    fuz_file.write_text(FuzzingAnswer(correct=[99]).model_dump_json())
    with pytest.raises(ValueError, match=r"^fuzzing answer "):
        cli_baseline._judged(rec_full, "be", task_path)
    fuz_file.write_text(FuzzingAnswer(correct=[1]).model_dump_json())

    none_row, none_wait = cli_baseline.paired_row(
        rec_full, None, "rd", tmp_path, "external/glm-5.3-flash", dev=False
    )
    assert isinstance(none_row, BaselineRow) and none_wait is False
    assert none_row.baseline_explanation is None

    emb_calls, rescore_calls = [], []
    monkeypatch.setattr(
        h_es_mod,
        "embedding_similarities",
        lambda m, exp, txts: emb_calls.append((m, exp, txts)) or [0.9],
    )
    monkeypatch.setattr(
        base_mod,
        "rescored",
        lambda sc, exp, **kw: rescore_calls.append((sc, exp, kw)) or sc,
    )
    monkeypatch.setattr(cli_baseline, "_judged", lambda *_a: None)
    r_wait, is_wait = cli_baseline.paired_row(
        rec_full, "be", "rd", tmp_path, "external/glm-5.3-flash", dev=True
    )
    assert is_wait is True
    assert r_wait.baseline_explanation == "be"
    assert r_wait.baseline["detection"] == 0.8
    assert emb_calls == [("emb-m", "be", ["hello world"])]
    assert rescore_calls[0][0] is rec_full.verdict.explanation_scores
    assert rescore_calls[0][1] == "be"
    assert rescore_calls[0][2] == {
        "judge_model": None,
        "detection": None,
        "fuzzing": None,
        "similarities": [0.9],
    }

    rescore_calls.clear()
    seen_j_path = []

    def spy_judged(r, exp, tp):
        seen_j_path.append((r, exp, tp))
        return ([True], [True], {"detection_answer": [1], "fuzzing_answer": [1]})

    monkeypatch.setattr(cli_baseline, "_judged", spy_judged)
    r_done, is_wait2 = cli_baseline.paired_row(
        rec_full, "be", "rd", tmp_path, "external/glm-5.3-flash", dev=False
    )
    assert is_wait2 is False
    expected_tp = (
        tmp_path
        / "judge"
        / rec_full.submission.identifier.slug
        / f"exp-{rec_full.submission.identifier.neuron_idx}.task.json"
    )
    assert seen_j_path == [(rec_full, "be", expected_tp)]
    assert r_done.baseline_judge_model == "external/glm-5.3-flash"
    assert r_done.detection_answer == [1] and r_done.fuzzing_answer == [1]
    assert rescore_calls[0][2]["judge_model"] == "external/glm-5.3-flash"

    emb_calls.clear()
    rescore_calls.clear()
    seen_j_path.clear()
    _, is_wait3 = cli_baseline.paired_row(
        rec_emb_only_model, "be", "rd", tmp_path, "external/other", dev=False
    )
    assert is_wait3 is False and seen_j_path == [] and emb_calls == []
    assert rescore_calls[0][2]["similarities"] is None

    readout = PatchscopeReadout(
        prompts={"p": "p"},
        placeholder="x",
        max_new_tokens=8,
        control_seed=0,
        readings=[
            PatchscopeReading(
                prompt="p", layer=0, scale=1.0, text="fallback text", control_text="c"
            )
        ],
    )
    br_seen, be_seen = [], []
    monkeypatch.setattr(base_mod, "blind_reading", lambda ro: br_seen.append(ro) or None)
    monkeypatch.setattr(base_mod, "blind_explanation", lambda ro: be_seen.append(ro) or "blind exp")
    pr_calls = []
    monkeypatch.setattr(
        cli_baseline,
        "paired_row",
        lambda *a, **kw: pr_calls.append((a, kw)) or (r_done, False),
    )
    slug = rec_full.submission.identifier.slug
    monkeypatch.setattr(base_mod, "DEV_SLUGS", {slug})
    cli_baseline._baseline_row(rec_full, {slug: readout}, tmp_path, "external/j")
    assert br_seen == [readout] and be_seen == [readout]
    assert pr_calls[0] == (
        (rec_full, "blind exp", "fallback text", tmp_path, "external/j"),
        {"dev": True},
    )

    monkeypatch.undo()
    readout_dir = tmp_path / "readouts"
    ro_cached_id = rec_full.submission.identifier.model_copy(update={"neuron_idx": 1})
    ro_disk_id = rec_full.submission.identifier.model_copy(update={"neuron_idx": 2})
    ro_fresh_id = rec_full.submission.identifier.model_copy(
        update={"model_name": "other/m", "layer": 7, "neuron_idx": 3}
    )
    ro_fresh2_id = rec_full.submission.identifier.model_copy(
        update={"model_name": "other/m", "layer": 7, "neuron_idx": 4}
    )
    ro_fresh3_id = rec_full.submission.identifier.model_copy(update={"layer": 8, "neuron_idx": 5})

    r_sub_ps = rec_full.model_copy(
        update={
            "submission": rec_full.submission.model_copy(
                update={"identifier": ro_cached_id, "patchscope": readout}
            )
        }
    )
    r_disk = rec_full.model_copy(
        update={"submission": rec_full.submission.model_copy(update={"identifier": ro_disk_id})}
    )
    disk_file = readout_dir / f"{ro_disk_id.slug}.json"
    disk_file.parent.mkdir(parents=True)
    disk_file.write_text(readout.model_dump_json())

    r_f1 = rec_full.model_copy(
        update={"submission": rec_full.submission.model_copy(update={"identifier": ro_fresh_id})}
    )
    r_f2 = rec_full.model_copy(
        update={"submission": rec_full.submission.model_copy(update={"identifier": ro_fresh2_id})}
    )
    r_f3 = rec_full.model_copy(
        update={"submission": rec_full.submission.model_copy(update={"identifier": ro_fresh3_id})}
    )

    loaded_r, ps_calls, wd_calls, pe_calls = [], [], [], []

    def spy_pinned(r):
        assert r is not None
        pe_calls.append(r.submission.identifier.neuron_idx)
        rev = "rev2" if r.submission.identifier.neuron_idx == 5 else "rev1"
        return (rev, "float32")

    monkeypatch.setattr(reproduce_mod, "pinned_environment", spy_pinned)
    monkeypatch.setattr(
        cli_mod,
        "_load_unit_runner",
        lambda ident, dev, pin, rev: loaded_r.append((ident, dev, pin, rev)) or f"RUN:{rev}",
    )
    monkeypatch.setattr(h_units_mod, "submission_unit", lambda s: ("U", s.identifier.neuron_idx))
    monkeypatch.setattr(
        h_ps_mod, "write_direction", lambda r, u: wd_calls.append((r, u)) or ("D", r, u)
    )
    monkeypatch.setattr(
        h_ps_mod, "patchscope", lambda r, lyr, d: ps_calls.append((r, lyr, d)) or readout
    )
    ro_map = cli_baseline._readouts(
        [r_sub_ps, r_sub_ps, r_disk, r_f1, r_f2, r_f3], readout_dir, "cpu"
    )
    assert pe_calls == [3, 4, 5]
    assert loaded_r == [
        (ro_fresh_id, "cpu", "float32", "rev1"),
        (ro_fresh3_id, "cpu", "float32", "rev2"),
    ]
    assert wd_calls == [
        ("RUN:rev1", ("U", 3)),
        ("RUN:rev1", ("U", 4)),
        ("RUN:rev2", ("U", 5)),
    ]
    assert ps_calls == [
        ("RUN:rev1", 7, ("D", "RUN:rev1", ("U", 3))),
        ("RUN:rev1", 7, ("D", "RUN:rev1", ("U", 4))),
        ("RUN:rev2", 8, ("D", "RUN:rev2", ("U", 5))),
    ]
    assert ro_map == {
        ro_cached_id.slug: readout,
        ro_disk_id.slug: readout,
        ro_fresh_id.slug: readout,
        ro_fresh2_id.slug: readout,
        ro_fresh3_id.slug: readout,
    }
    assert (readout_dir / f"{ro_fresh_id.slug}.json").read_text() == readout.model_dump_json(
        indent=2
    )
    assert f"Reading {ro_fresh_id} through a Patchscope…\n" in capsys.readouterr().err

    out_base = tmp_path / "deep" / "rep" / "out"
    monkeypatch.setattr(base_mod, "report", lambda rs: f"TAB:{len(rs)}")
    cli_baseline._write_report([r_done, r_done], out_base, 2, tmp_path)
    assert out_base.with_suffix(".jsonl").read_text() == (
        r_done.model_dump_json() + "\n" + r_done.model_dump_json() + "\n"
    )
    assert out_base.with_suffix(".md").read_text() == "TAB:2"
    assert "out.md" in [p.name for p in out_base.parent.iterdir()]
    w_out = capsys.readouterr().out
    assert w_out == (
        "TAB:2\n"
        f"2 experiments await judge answers under {tmp_path / 'judge'}.\n"
        f"Wrote {out_base.with_suffix('.jsonl')} and {out_base.with_suffix('.md')}\n"
    )

    cli_baseline._write_report([r_done], out_base, 0, tmp_path, report=lambda _rs: "CUSTOM")
    w_out2 = capsys.readouterr().out
    assert w_out2 == (
        f"CUSTOM\nWrote {out_base.with_suffix('.jsonl')} and {out_base.with_suffix('.md')}\n"
    )

    head_rec = _make_scored_record(
        record, ident=HeadIdentifier(model_name="m", layer=0, head_idx=0)
    )
    monkeypatch.setattr(
        wiki_mod,
        "load_archive_paths",
        lambda _w: [(Path("a"), record), (Path("b"), head_rec), (Path("c"), rec_full)],
    )
    monkeypatch.setattr(cli_baseline, "_readouts", lambda recs, d, dev: {slug: readout})
    monkeypatch.setattr(cli_baseline, "_baseline_row", lambda *_a: (r_done, True))
    rep_calls = []
    monkeypatch.setattr(cli_baseline, "_write_report", lambda *a, **kw: rep_calls.append((a, kw)))
    cli_res = CliRunner().invoke(
        cli,
        [
            "patchscope-baseline",
            "--wiki-dir",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "wd"),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "1 experiments have explanation scores.\n" in cli_res.stderr
    assert rep_calls[0][0] == ([r_done], tmp_path / "out", 1, tmp_path / "wd")

    feat_id = FeatureIdentifier(model_name="m", dictionary="d", layer=1, feature_idx=5)
    feat_rec = _make_scored_record(record, ident=feat_id)
    monkeypatch.setattr(
        wiki_mod,
        "load_archive_paths",
        lambda _w: [(Path("a"), record), (Path("b"), rec_full), (Path("c"), feat_rec)],
    )
    monkeypatch.setattr(
        crossref_mod, "latent_url", lambda d, lyr, idx: f"https://np/{d}/{lyr}/{idx}"
    )
    monkeypatch.setattr(crossref_mod, "latent_explanations", lambda *_a: None)
    nb_err = CliRunner().invoke(cli, ["neuronpedia-baseline", "--wiki-dir", str(tmp_path)])
    assert nb_err.exit_code != 0
    assert "could not read https://np/d/1/5; try again later" in nb_err.output

    monkeypatch.setattr(crossref_mod, "latent_explanations", lambda *_a: ["x"])
    monkeypatch.setattr(
        crossref_mod,
        "machine_explanation",
        lambda _f: SimpleNamespace(description="np exp", explainer="gpt"),
    )
    monkeypatch.setattr(np_base_mod, "reading", lambda e: f"RD:{e}")
    monkeypatch.setattr(
        np_base_mod, "report", lambda rs, links: f"NP:{len(rs)}:{links[feat_id.slug]}"
    )
    nb_pr = []
    monkeypatch.setattr(
        cli_baseline,
        "paired_row",
        lambda *a, **kw: nb_pr.append((a, kw)) or (r_done, True),
    )
    rep_calls.clear()
    nb_ok = CliRunner().invoke(
        cli,
        [
            "neuronpedia-baseline",
            "--wiki-dir",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "nw"),
            "--out",
            str(tmp_path / "no"),
        ],
    )
    assert nb_ok.exit_code == 0, nb_ok.output
    assert "1 experiments on latents Neuronpedia hosts.\n" in nb_ok.stderr
    assert nb_pr[0] == (
        (feat_rec, "np exp", "RD:gpt", tmp_path / "nw", "external/glm-5.3-flash"),
        {"dev": False},
    )
    assert rep_calls[0][1]["report"]([r_done]) == "NP:1:https://np/d/1/5"
