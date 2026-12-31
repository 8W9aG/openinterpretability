"""Fast mutation-killing tests for top-level modules (part 4, zero-import modules)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

from openinterpretability.cli import cli, cli_build
from openinterpretability.cli.archive import cli_circuits
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.schemas import COMMITTED_SOURCES
from openinterpretability.crossmodel import circuit_sisters
from openinterpretability.crossmodel.sisters import DEFAULT_PATH as SISTERS_PATH


def test_cli_circuits_all_commands_and_options(tmp_path, monkeypatch):
    from openinterpretability import circuit_ids, circuit_review
    from openinterpretability import cli as cli_mod
    from openinterpretability.builder.archive import wiki as b_wiki
    from openinterpretability.builder.registry import circuits as b_circuits
    from openinterpretability.builder.registry import tree as b_tree
    from openinterpretability.checking import wiring_backfill
    from openinterpretability.core import errata as errata_mod
    from openinterpretability.core.records import circuit_records as cr
    from openinterpretability.crossmodel import hubs

    assert cli_circuits.circuits_group.name == "circuits"

    # Option metadata checks across all 4 subcommands.
    id_p = {p.name: p for p in cli_circuits.identify_command.params}
    assert id_p["wiki_dir"].default == DEFAULT_WIKI_DIR and id_p["wiki_dir"].type.file_okay is False
    assert id_p["wiki_dir"].type.type is Path
    assert id_p["out_dir"].default == Path("data/circuits") and id_p["out_dir"].show_default is True
    assert id_p["out_dir"].type.file_okay is False and id_p["out_dir"].type.type is Path
    assert (
        id_p["only"].default == "" and id_p["only"].help == "One model slug; default: every model."
    )

    hb_p = {p.name: p for p in cli_circuits.hubs_command.params}
    assert hb_p["wiki_dir"].default == DEFAULT_WIKI_DIR and hb_p["wiki_dir"].type.file_okay is False
    assert hb_p["out_dir"].default == Path("data/hubs") and hb_p["out_dir"].show_default is True
    assert hb_p["out_dir"].type.file_okay is False and hb_p["out_dir"].type.type is Path
    assert (
        hb_p["only"].default == "" and hb_p["only"].help == "One model slug; default: every model."
    )
    assert hb_p["device"].default == "cpu" and hb_p["device"].show_default is True

    pr_p = {p.name: p for p in cli_circuits.propose_command.params}
    assert pr_p["model"].required is True and "openai-community/gpt2" in pr_p["model"].help
    assert pr_p["circuit_id"].required is True and "data/circuits" in pr_p["circuit_id"].help
    assert pr_p["task_file"].required is True and pr_p["task_file"].type.exists is True
    assert pr_p["task_file"].type.type is Path and "CircuitTask JSON" in pr_p["task_file"].help
    assert (
        pr_p["explanation"].required is False  # or --explanation-file (#4488)
        and pr_p["explanation"].help == "What the members compute together."
    )
    assert pr_p["explanation_file"].required is False
    assert pr_p["explanation_file"].type.exists is True
    assert (
        pr_p["agent_model"].required is True
        and pr_p["agent_model"].help == "The model that wrote the hypothesis."
    )
    assert pr_p["size"].default == 100 and pr_p["size"].show_default is True
    assert pr_p["size"].help == "Members after growing by attribution."
    assert (
        pr_p["circuits_dir"].default == Path("data/circuits")
        and pr_p["circuits_dir"].show_default is True
    )
    assert pr_p["circuits_dir"].type.file_okay is False and pr_p["circuits_dir"].type.type is Path
    assert pr_p["device"].default == "auto" and pr_p["device"].show_default is True
    assert (
        pr_p["out"].required is True
        and pr_p["out"].type.dir_okay is False
        and pr_p["out"].type.type is Path
    )

    rv_p = {p.name: p for p in cli_circuits.review_command.params}
    assert rv_p["hypothesis_file"].required is True and rv_p["hypothesis_file"].type.exists is True
    assert rv_p["hypothesis_file"].type.type is Path
    assert rv_p["probes_file"].required is True and rv_p["probes_file"].type.exists is True
    assert (
        rv_p["probes_file"].type.type is Path and "CircuitProbes JSON" in rv_p["probes_file"].help
    )
    assert rv_p["wiki_dir"].default == DEFAULT_WIKI_DIR and rv_p["wiki_dir"].type.file_okay is False
    assert rv_p["device"].default == "auto" and rv_p["device"].show_default is True

    # _model_runner forwards float32 and revision.
    seen_lr = []
    monkeypatch.setattr(
        cli_mod,
        "_load_runner",
        lambda m, d, dt, r=None: seen_lr.append((m, d, dt, r)) or "RUNNER",
    )
    assert cli_circuits._model_runner("org/m", "cpu", "rev9") == "RUNNER"
    assert seen_lr == [("org/m", "cpu", "float32", "rev9")]

    # Deterministic UTC date spy.
    class _FakeDT:
        seen = []

        @classmethod
        def now(cls, tz=None):
            cls.seen.append(tz)
            return datetime(2026, 5, 6, 1, 2, 3, tzinfo=UTC)

    monkeypatch.setattr(cli_circuits, "datetime", _FakeDT)

    # identify: filters --model, appends events, prints sorted unique event kinds or 'no change'.
    runner = CliRunner()
    m1 = SimpleNamespace(slug="m--1")
    m2 = SimpleNamespace(slug="m--2")
    monkeypatch.setattr(b_wiki, "load_archive", lambda w: f"arch:{w}")
    monkeypatch.setattr(errata_mod, "load_errata", lambda w: f"err:{w}")
    monkeypatch.setattr(
        b_tree,
        "build_tree",
        lambda a, e: [m1, m2] if a.startswith("arch:") and e.startswith("err:") else [],
    )
    monkeypatch.setattr(wiring_backfill, "load_rows", lambda: {"r": 1})
    monkeypatch.setattr(circuit_ids, "load", lambda p: ({"C1": frozenset()}, {"C1"}))
    monkeypatch.setattr(
        circuit_ids, "clusters", lambda m, rows: [frozenset({"a"})] if rows == {"r": 1} else []
    )
    seen_upd, seen_app = [], []

    def fake_upd(old, cl, today, ever):
        seen_upd.append((old, cl, today, ever))
        if len(seen_upd) == 1:
            return SimpleNamespace(
                circuits={"C1": set(), "C2": set()},
                events=[{"event": "new"}, {"event": "grow"}, {"event": "new"}],
            )
        return SimpleNamespace(circuits={"C1": set()}, events=[])

    monkeypatch.setattr(circuit_ids, "update", fake_upd)
    monkeypatch.setattr(circuit_ids, "append", lambda p, evs: seen_app.append((p, evs)))

    out_dir = tmp_path / "circ"
    wiki = tmp_path / "wiki"
    res_id = runner.invoke(
        cli, ["circuits", "identify", "--wiki-dir", str(wiki), "--out-dir", str(out_dir)]
    )
    assert res_id.exit_code == 0, res_id.output
    assert _FakeDT.seen == [UTC]
    assert seen_upd[0][2] == "2026-05-06"
    assert res_id.output == "m--1: 2 circuits (grow, new)\nm--2: 1 circuits (no change)\n"
    assert [p for p, _ in seen_app] == [out_dir / "m--1.jsonl", out_dir / "m--2.jsonl"]

    # identify with --model skips m--1 (continue, not break!).
    seen_app.clear()
    res_only = runner.invoke(
        cli,
        [
            "circuits",
            "identify",
            "--wiki-dir",
            str(wiki),
            "--out-dir",
            str(out_dir),
            "--model",
            "m--2",
        ],
    )
    assert res_only.exit_code == 0 and [p for p, _ in seen_app] == [out_dir / "m--2.jsonl"]

    # hubs skips filtered or empty models and appends JSONL rows.
    seen_lr.clear()
    _FakeDT.seen.clear()
    hub_obj = SimpleNamespace(unit=SimpleNamespace(model="org/m2"))
    monkeypatch.setattr(
        b_circuits,
        "circuits_and_hubs",
        lambda m, rows: ([], [hub_obj] if m.slug == "m--2" else []),
    )
    monkeypatch.setattr(hubs, "identifier", lambda u: f"id:{u.model}")
    seen_nr = []
    monkeypatch.setattr(
        hubs,
        "norm_row",
        lambda r, i, today: (
            seen_nr.append((r, i, today)) or SimpleNamespace(model_dump_json=lambda: '{"hub":1}')
        ),
    )
    hubs_dir = tmp_path / "hubs_out"
    res_h1 = runner.invoke(
        cli,
        [
            "circuits",
            "hubs",
            "--wiki-dir",
            str(wiki),
            "--out-dir",
            str(hubs_dir),
            "--device",
            "mps",
        ],
    )
    assert res_h1.exit_code == 0, res_h1.output
    assert _FakeDT.seen == [UTC]
    assert seen_lr == [("org/m2", "mps", "float32", None)]
    assert seen_nr == [("RUNNER", "id:org/m2", "2026-05-06")]
    hpath = hubs_dir / "m--2.jsonl"
    assert res_h1.output == f"m--2: 1 hubs → {hpath}\n"
    assert hpath.read_text() == '{"hub":1}\n'
    # Second invocation with --model m--2 appends rather than overwriting.
    res_h2 = runner.invoke(
        cli,
        [
            "circuits",
            "hubs",
            "--wiki-dir",
            str(wiki),
            "--out-dir",
            str(hubs_dir),
            "--model",
            "m--2",
        ],
    )
    assert res_h2.exit_code == 0 and hpath.read_text() == '{"hub":1}\n{"hub":1}\n'

    # propose: missing circuit raises UsageError; present circuit writes indented JSON.
    task_file = tmp_path / "task.json"
    task_file.write_text('{"t":1}')
    out_hyp = tmp_path / "hyp.json"
    monkeypatch.setattr(
        circuit_ids,
        "load",
        lambda p: (
            ({"C4": frozenset({"L0/H1", "L0/H0"})}, {"C4"})
            if p == out_dir / "org--m.jsonl"
            else ({}, set())
        ),
    )
    res_miss = runner.invoke(
        cli,
        [
            "circuits",
            "propose",
            "--model",
            "org/m",
            "--circuit",
            "C9",
            "--task",
            str(task_file),
            "--explanation",
            "exp",
            "--agent-model",
            "ag",
            "--circuits-dir",
            str(out_dir),
            "--out",
            str(out_hyp),
        ],
    )
    assert res_miss.exit_code != 0 and "C9 is not a current circuit of org/m" in res_miss.output

    seen_lr.clear()
    seen_prop = []
    monkeypatch.setattr(
        cr.CircuitTask,
        "model_validate_json",
        classmethod(lambda cls, b: "TASK" if b == b'{"t":1}' else None),
    )

    def fake_propose(r, base, task, cluster, size):
        seen_prop.append((r, base, task, cluster, size))
        return SimpleNamespace(
            members=["m1", "m2"],
            model_dump_json=lambda indent=None: f'{{\n "i": {indent}\n}}',
        )

    monkeypatch.setattr(circuit_review, "propose", fake_propose)
    res_prop = runner.invoke(
        cli,
        [
            "circuits",
            "propose",
            "--model",
            "org/m",
            "--circuit",
            "C4",
            "--task",
            str(task_file),
            "--explanation",
            "exp text",
            "--agent-model",
            "ag-1",
            "--size",
            "50",
            "--circuits-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--out",
            str(out_hyp),
        ],
    )
    assert res_prop.exit_code == 0, res_prop.output
    assert seen_lr == [("org/m", "cpu", "float32", None)]
    assert seen_prop == [
        (
            "RUNNER",
            {
                "model_name": "org/m",
                "circuit_id": "C4",
                "explanation": "exp text",
                "submitting_agent_model": "ag-1",
            },
            "TASK",
            ["L0/H0", "L0/H1"],
            50,
        )
    ]
    assert out_hyp.read_text() == '{\n "i": 1\n}\n'
    assert res_prop.output == f"2 members → {out_hyp}\n"

    # review loads hypothesis and probes, writes the record, and prints gates.
    probes_file = tmp_path / "probes.json"
    probes_file.write_text('{"p":1}')
    fake_hyp = SimpleNamespace(model_name="org/m", model_revision="rev-abc")
    monkeypatch.setattr(
        cr.CircuitHypothesis,
        "model_validate_json",
        classmethod(lambda cls, b: fake_hyp if b == out_hyp.read_bytes() else None),
    )
    monkeypatch.setattr(
        cr.CircuitProbes,
        "model_validate_json",
        classmethod(lambda cls, b: "PROBES" if b == b'{"p":1}' else None),
    )
    seen_lr.clear()
    seen_rev = []
    fake_rec = SimpleNamespace(
        verdict=SimpleNamespace(status="VERIFIED", gates={"g_ok": True, "g_bad": False}),
        model_dump_json=lambda indent=None: f'{{\n "r": {indent}\n}}',
    )
    monkeypatch.setattr(
        circuit_review,
        "review",
        lambda r, h, p, pol: (
            seen_rev.append((r, h, p, isinstance(pol, cr.CircuitPolicy))) or fake_rec
        ),
    )
    rec_out = tmp_path / "nested" / "rec.json"
    monkeypatch.setattr(
        cr, "record_path", lambda w, rec: rec_out if w == wiki and rec is fake_rec else None
    )
    res_rev = runner.invoke(
        cli,
        [
            "circuits",
            "review",
            "--hypothesis",
            str(out_hyp),
            "--probes",
            str(probes_file),
            "--wiki-dir",
            str(wiki),
            "--device",
            "cpu",
        ],
    )
    assert res_rev.exit_code == 0, res_rev.output
    assert seen_lr == [("org/m", "cpu", "float32", "rev-abc")]
    assert seen_rev == [("RUNNER", fake_hyp, "PROBES", True)]
    assert rec_out.read_text() == '{\n "r": 1\n}\n'
    assert res_rev.output == f"VERIFIED (g_ok ✓, g_bad ✗) → {rec_out}\n"
    # Second review call exercises exist_ok=True.
    res_rev2 = runner.invoke(
        cli,
        [
            "circuits",
            "review",
            "--hypothesis",
            str(out_hyp),
            "--probes",
            str(probes_file),
            "--wiki-dir",
            str(wiki),
        ],
    )
    assert res_rev2.exit_code == 0


def test_cli_build_options_helpers_and_command(tmp_path, monkeypatch):
    from labinacan.site import parallel as site_parallel
    from labinacan.site import takedowns as site_takedowns

    from openinterpretability.builder import compiler
    from openinterpretability.builder.archive import build_archive
    from openinterpretability.builder.archive import wiki as b_wiki
    from openinterpretability.builder.figures import concept_map_view
    from openinterpretability.builder.pages import (
        explanation_pages,
        fix_pages,
        head_sister_view,
        model_facts,
        patch_views,
    )
    from openinterpretability.builder.registry import circuit_units, users
    from openinterpretability.builder.registry import coverage as b_coverage
    from openinterpretability.checking import wiring_backfill
    from openinterpretability.core import errata, project
    from openinterpretability.core.analysis import draws
    from openinterpretability.core.records import capability_records
    from openinterpretability.corpora import corpus
    from openinterpretability.crossmodel import concept_map, crossref, head_sisters, sisters
    from openinterpretability.planning import planner, planner_states

    # Option metadata checks on cli_build.build.
    assert cli_build.build.name == "build"
    params = {p.name: p for p in cli_build.build.params}
    assert params["wiki_dir"].type.exists is True
    assert params["wiki_dir"].help == "Experiment archive (wiki/experiments/**/<id>.json)."
    assert (
        params["output_dir"].default == Path("dist") and params["output_dir"].show_default is True
    )
    assert params["output_dir"].type.type is Path
    assert params["wiring_path"].default == Path("docs/analyses/wiring.jsonl")
    assert (
        params["wiring_path"].show_default is True and params["wiring_path"].type.dir_okay is False
    )
    assert "wiring-backfill" in params["wiring_path"].help
    assert list(params["source_paths"].default) == [Path(n) for n in COMMITTED_SOURCES]
    assert params["source_paths"].multiple is True and params["source_paths"].show_default is True
    assert (
        params["source_paths"].type.dir_okay is False
        and "Corpus sidecars" in params["source_paths"].help
    )
    assert params["alignment_path"].default == Path("docs/analyses/dictionary-alignment.jsonl")
    assert (
        params["alignment_path"].show_default is True
        and params["alignment_path"].type.dir_okay is False
    )
    assert "dictionary-alignment" in str(params["alignment_path"].default)
    assert "crossref" in params["alignment_path"].help
    assert (
        params["sisters_path"].default == SISTERS_PATH
        and params["sisters_path"].show_default is True
    )
    assert (
        params["sisters_path"].type.dir_okay is False and "sisters" in params["sisters_path"].help
    )
    assert params["head_sisters_path"].default == Path("docs/analyses/sister-heads.jsonl")
    assert params["head_sisters_path"].show_default is True
    assert params["head_sisters_path"].type.dir_okay is False
    assert "head-sisters" in params["head_sisters_path"].help
    assert params["coverage_path"].default == Path("docs/analyses/registry-coverage.jsonl")
    assert (
        params["coverage_path"].show_default is True
        and params["coverage_path"].type.dir_okay is False
    )
    assert "Registry coverage" in params["coverage_path"].help
    assert (
        params["papers_dir"].default == Path("papers") and params["papers_dir"].show_default is True
    )
    assert (
        params["papers_dir"].type.file_okay is False
        and "Research section" in params["papers_dir"].help
    )
    assert params["posts_dir"].default == Path("posts") and params["posts_dir"].show_default is True
    assert (
        params["posts_dir"].type.file_okay is False and "Posts section" in params["posts_dir"].help
    )
    assert params["paper_pdfs"].default is True and params["paper_pdfs"].show_default is True
    assert "headless Chrome" in params["paper_pdfs"].help
    assert params["jobs"].default is None and params["jobs"].type.min == 1
    assert "Worker processes" in params["jobs"].help

    # _wiki_inputs forwards every key and argument verbatim.
    wdir = tmp_path / "wiki"
    wdir.mkdir()
    monkeypatch.setattr(draws, "load_draws", lambda w: ("draws", w))
    monkeypatch.setattr(draws, "load_stops", lambda w: ("stops", w))
    monkeypatch.setattr(errata, "load_errata", lambda w: ("errata", w))
    monkeypatch.setattr(explanation_pages, "load_views", lambda w, st: ("exps", w, st))
    monkeypatch.setattr(fix_pages, "load_fixes", lambda w: ("fixes", w))
    monkeypatch.setattr(patch_views, "load_patches", lambda w: ("patches", w))
    monkeypatch.setattr(capability_records, "load_scores", lambda w: ("scores", w))
    monkeypatch.setattr(
        circuit_units,
        "load_circuit_data",
        lambda w, sisters_path: ("circs", w, sisters_path),
    )
    monkeypatch.setattr(concept_map_view, "load_maps", lambda d: ("maps", d))
    got_in = cli_build._wiki_inputs(wdir, {"s": 1})
    assert got_in == {
        "draws": ("draws", wdir),
        "stops": ("stops", wdir),
        "errata": ("errata", wdir),
        "explanations": ("exps", wdir, {"s": 1}),
        "fixes": ("fixes", wdir),
        "patches": ("patches", wdir),
        "scores": ("scores", wdir),
        "circuits": ("circs", wdir, circuit_sisters.DEFAULT_PATH),
        "concept_map": ("maps", concept_map.MAPS_DIR),
    }

    # _load constructs BuildArchive, passes keep=archive, calls states_of with its errata, facts.
    seen_load = []

    class _FakeSlim:
        def __init__(self, ers, units):
            self.errata, self.units, self.facts = ers, units, {"f": 1}

    monkeypatch.setattr(build_archive, "BuildArchive", _FakeSlim)
    monkeypatch.setattr(build_archive, "archived_units", lambda w: ("units", w))
    monkeypatch.setattr(
        b_wiki,
        "load_archive_paths",
        lambda w, keep=None: (
            seen_load.append((w, keep)) or [(Path("p1"), "R1"), (Path("p2"), "R2")]
        ),
    )
    monkeypatch.setattr(
        planner_states,
        "states_of",
        lambda pairs, ers, facts: {"pairs": pairs, "ers": ers, "facts": facts},
    )
    arch, recs, inps, seconds = cli_build._load(wdir)
    assert seconds >= 0
    assert isinstance(arch, _FakeSlim) and arch.errata == ("errata", wdir)
    assert arch.compact is True
    assert arch.units == ("units", wdir)
    assert seen_load == [(wdir, arch)]
    assert recs == ["R1", "R2"]
    assert inps["explanations"] == (
        "exps",
        wdir,
        {
            "pairs": [(Path("p1"), "R1"), (Path("p2"), "R2")],
            "ers": ("errata", wdir),
            "facts": {"f": 1},
        },  # the slim records' probe facts (#4805)
    )

    # Full build CLI checks activation order, job defaults, and compile_site kwargs.
    call_order, seen_compile = [], []
    monkeypatch.setattr(site_takedowns, "load_takedowns", lambda w: ("td", w))
    monkeypatch.setattr(site_takedowns, "activate", lambda td: call_order.append(("activate", td)))
    monkeypatch.setattr(
        cli_build,
        "_load",
        lambda w: (
            call_order.append(("load", w)) or ("ARCH", ["R1"], {"draws": "D", "stops": "S"}, 2.25)
        ),
    )
    monkeypatch.setattr(wiring_backfill, "packed_rows", lambda p: ("wr", p))
    monkeypatch.setattr(corpus, "load_sources", lambda ps: ("cs", list(ps)))
    monkeypatch.setattr(crossref, "load_rows", lambda p: ("al", p))
    monkeypatch.setattr(sisters, "load_rows", lambda p: ("si", p))
    monkeypatch.setattr(head_sisters, "load_rows", lambda p: ["hs", p])
    monkeypatch.setattr(head_sister_view, "by_source", lambda rows: ("by", *rows))
    monkeypatch.setattr(planner, "configured_models", lambda: ["m/1"])
    monkeypatch.setattr(model_facts, "load_model_facts", lambda ms: ("mf", ms))
    monkeypatch.setattr(site_parallel, "default_jobs", lambda: 4)
    monkeypatch.setattr(project, "project_links", lambda: {"repo_url": "https://repo"})
    monkeypatch.setattr(users, "load_users", lambda u, w: ("us", u, w))
    monkeypatch.setattr(b_coverage, "load_rows", lambda p: ("cov", p))
    monkeypatch.setattr(cli_build, "open_experiments", lambda: ["pend1"])

    def fake_compile(records, out_dir, **kw):
        seen_compile.append((records, out_dir, kw))
        return SimpleNamespace(
            experiments_published=3,
            pages=["p1", "p2"],
            parquet="reg.parquet",
            phase_table=lambda: "PHASES",
            notes=["NOTE"],
        )

    monkeypatch.setattr(compiler, "compile_site", fake_compile)

    out_dir = tmp_path / "out"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "build",
            "--wiki-dir",
            str(wdir),
            "--output-dir",
            str(out_dir),
            "--wiring",
            str(tmp_path / "w.jsonl"),
            "--corpus-sources",
            str(tmp_path / "c.json"),
            "--alignment",
            str(tmp_path / "a.jsonl"),
            "--sisters",
            str(tmp_path / "s.jsonl"),
            "--head-sisters",
            str(tmp_path / "h.jsonl"),
            "--coverage",
            str(tmp_path / "cov.jsonl"),
            "--papers",
            str(tmp_path / "papers"),
            "--posts",
            str(tmp_path / "posts"),
            "--no-paper-pdfs",
        ],
    )
    assert res.exit_code == 0, res.output
    assert call_order == [("activate", ("td", wdir)), ("load", wdir)]
    assert seen_compile[-1] == (
        ["R1"],
        out_dir,
        {
            "wiring_rows": ("wr", tmp_path / "w.jsonl"),
            "corpus_sources": ("cs", [tmp_path / "c.json"]),
            "alignment_rows": ("al", tmp_path / "a.jsonl"),
            "sister_rows": ("si", tmp_path / "s.jsonl"),
            "head_sister_rows": ("by", "hs", tmp_path / "h.jsonl"),
            "papers_dir": tmp_path / "papers",
            "posts_dir": tmp_path / "posts",
            "model_facts": ("mf", ["m/1"]),
            "jobs": 4,
            "users": ("us", "https://repo", wdir),
            "coverage_rows": ("cov", tmp_path / "cov.jsonl"),
            "paper_pdfs": False,
            "pending": ["pend1"],
            "archive": "ARCH",
            "draws": "D",
            "stops": "S",
            "full": False,
        },
    )
    assert res.output == (
        f"Published 3 experiments: 2 pages, reg.parquet → {out_dir}\n"
        "Loaded the records in 2.2s. Build steps, slowest first:\nPHASES\nNOTE\n"
    )

    # Explicit --jobs overrides default_jobs.
    res2 = runner.invoke(cli, ["build", "--wiki-dir", str(wdir), "--jobs", "2"])
    assert res2.exit_code == 0 and seen_compile[-1][2]["jobs"] == 2
