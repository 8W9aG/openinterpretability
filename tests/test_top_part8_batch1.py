"""Unit tests for sisters, corpus, and cli_evidence (Part 8 Batch 1)."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from types import SimpleNamespace

import click
import pyarrow as pa
import pytest

import openinterpretability.cli  # noqa: F401  (cli_evidence imports from it)
from openinterpretability.cli.auditing import cli_evidence
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.core.schemas import ExperimentProvenance
from openinterpretability.corpora import corpus
from openinterpretability.crossmodel import sisters


def test_sisters_verified_pinned_run_common_row_view_linked_and_format(
    tmp_path, record, monkeypatch
):
    import openinterpretability.harness.sister_passes as sp_mod

    # verified_poles: filters non-neuron and other-model records, counts revisions per pole.
    prov1 = ExperimentProvenance(
        corpus="c",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        model_revision="rev1",
        dtype="float32",
        harness_version="0.6.4",
    )
    prov2 = prov1.model_copy(update={"model_revision": "rev2"})

    def make_rec(model_name, neuron_idx, prov, *, status="VERIFIED", ts=None):
        ident = record.submission.identifier.model_copy(
            update={"model_name": model_name, "layer": 0, "neuron_idx": neuron_idx}
        )
        verdict = record.verdict.model_copy(
            update={"status": status, **({"timestamp": ts} if ts else {})}
        )
        return record.model_copy(
            update={
                "submission": record.submission.model_copy(
                    update={"identifier": ident, "provenance": prov}
                ),
                "verdict": verdict,
            }
        )

    r_head = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={"identifier": HeadIdentifier(model_name="m/a", layer=0, head_idx=0)}
            )
        }
    )
    r_other = make_rec("m/other", 1, prov1)
    r_a10_1 = make_rec("m/a", 10, prov1)
    r_a10_2 = make_rec("m/a", 10, prov1)
    r_a10_3 = make_rec("m/a", 10, prov2)
    r_a2 = make_rec("m/a", 2, None)
    vp = sisters.verified_poles([r_head, r_other, r_a10_1, r_a10_2, r_a10_3, r_a2], [], "m/a")
    s10, s2 = r_a10_1.submission.identifier.slug, r_a2.submission.identifier.slug
    assert set(vp) == {s10, s2}
    assert vp[s10][1]["rev1"] == 2 and vp[s10][1]["rev2"] == 1
    assert vp[s2][1][None] == 1

    # _pinned: ignores None, picks highest-count revision, returns None when only None exists.
    assert sisters._pinned(Counter({None: 10, "rev1": 2, "rev2": 1})) == "rev1"
    assert sisters._pinned(Counter({None: 5})) is None

    # _common: fallback revisions and 4-decimal coverage rounding with max(readable, 1).
    job_a = SimpleNamespace(
        other=("m/b", None),
        source=("m/a", "srev"),
        source_revision=None,
        other_revision="orev",
        tokens=1,
        readable=3,
        source_layers=4,
        other_layers=6,
    )
    c_a = sisters._common(job_a, "corp", "sha")
    assert c_a["model_revision"] == "srev" and c_a["other_revision"] == "orev"
    assert c_a["coverage"] == 0.3333

    job_b = SimpleNamespace(
        other=("m/b", "orev2"),
        source=("m/a", None),
        source_revision="srev2",
        other_revision=None,
        tokens=1,
        readable=1,
        source_layers=4,
        other_layers=6,
    )
    c_b = sisters._common(job_b, "corp", "sha")
    assert c_b["model_revision"] == "srev2" and c_b["other_revision"] == "orev2"
    assert c_b["coverage"] == 1.0

    # _row: exact 4-decimal rounding for pearson, back_pearson, and rotated.
    found_obj = SimpleNamespace(
        matches=[SimpleNamespace(layer=1, neuron_idx=2, pole="positive", pearson=0.12346)],
        back=[SimpleNamespace(layer=0, neuron_idx=10, pole="positive", pearson=0.56786)],
        rotated=0.23456,
        estimate=False,
    )
    row_obj = sisters._row(s10, "m--a", found_obj, c_a)
    assert row_obj.matches[0].pearson == 0.1235
    assert row_obj.matches[0].back_pearson == 0.5679
    assert row_obj.rotated == 0.2346

    # sisters(): skips empty pair first, pins revision, logs echo & progress, sorts rows by slug.
    echoed, search_calls = [], []

    def fake_search(jobs, load_runner, texts, k=None, progress=None, done=None):
        search_calls.append((jobs, k))
        if progress is not None:
            progress("scan", 42)
        for j in jobs:
            j.source_revision = "rev1"
            j.other_revision = "orev"
            j.tokens = 1
            j.readable = 1
            j.source_layers = 2
            j.other_layers = 2
            j.found = {u: found_obj for u in j.units}
            done(j)

    monkeypatch.setattr(sp_mod, "search", fake_search)
    out_file = tmp_path / "a" / "b" / "sisters.jsonl"
    wrote = sisters.sisters(
        [r_a10_1, r_a10_2, r_a10_3, r_a2],
        lambda _m, _r: None,
        out_file,
        ["hello"],
        [("empty/m", "m/b"), ("m/a", "m/b")],
        corpus="corp",
        corpus_sha256="sha",
        errata=[],
        echo=echoed.append,
    )
    assert wrote == {("empty/m", "m/b"): 0, ("m/a", "m/b"): 2}
    assert search_calls[0][1] == 5
    assert search_calls[0][0][0].source == ("m/a", "rev1")
    assert "2 VERIFIED poles of m/a against m/b" in echoed
    assert "scan: 42 positions" in echoed
    written_slugs = [
        sisters.SisterRow.model_validate_json(ln).slug for ln in out_file.read_text().splitlines()
    ]
    assert written_slugs == sorted([s10, s2])

    # sister_view: outgoing & incoming href, mutual, tested, sister match links.
    m_mut = sisters.SisterMatch(
        layer=0, neuron_idx=1, pole="positive", pearson=0.9, back_slug=s10, back_pearson=0.9
    )
    m_nonmut = sisters.SisterMatch(
        layer=0,
        neuron_idx=2,
        pole="positive",
        pearson=0.8,
        back_slug="m--a/L0/N99-positive",
        back_pearson=0.7,
    )
    row_out_sis = row_obj.model_copy(update={"matches": [m_mut], "rotated": 0.2})
    row_out_nos = row_obj.model_copy(update={"matches": [m_nonmut], "rotated": 0.95})

    m_in_target = sisters.SisterMatch(
        layer=0,
        neuron_idx=10,
        pole="positive",
        pearson=0.9,
        back_slug="m--b/L0/N1-positive",
        back_pearson=0.9,
    )
    m_in_other = sisters.SisterMatch(
        layer=0,
        neuron_idx=99,
        pole="positive",
        pearson=0.95,
        back_slug="m--b/L0/N2-positive",
        back_pearson=0.95,
    )
    row_in_mine = row_obj.model_copy(
        update={
            "slug": "m--b/L0/N1-positive",
            "other": "m/a",
            "matches": [m_in_target],
            "rotated": 0.2,
        }
    )
    row_in_none = row_in_mine.model_copy(update={"slug": "m--b/L0/N3-positive", "rotated": 0.99})
    row_in_diff = row_in_mine.model_copy(
        update={
            "slug": "m--b/L0/N2-positive",
            "matches": [m_in_other, m_in_target],
            "rotated": 0.2,
        }
    )

    neuron_obj = SimpleNamespace(is_neuron=True, layer=0, idx=10, sides={"positive": True})
    tests_map = {("m--b/L0/N1-positive", s10): "VERIFIED", (s10, "m--b/L0/N1-positive"): "REFUTED"}
    view = sisters.sister_view(
        "m--a",
        neuron_obj,
        {s10: [row_out_sis, row_out_nos]},
        {s10: [row_in_mine, row_in_none, row_in_diff]},
        studied=set(),
        tests=tests_map,
    )
    vp_pos = view[0]
    assert vp_pos["rows"][0]["matches"][0]["href"] is None
    assert vp_pos["rows"][0]["matches"][0]["mutual"] is True
    assert vp_pos["rows"][0]["matches"][0]["tested"] == "VERIFIED"
    assert vp_pos["rows"][0]["match"] is not None
    assert vp_pos["rows"][1]["matches"][0]["mutual"] is False
    assert vp_pos["rows"][1]["match"] is None
    assert vp_pos["named_by"][0]["href"] is None and vp_pos["named_by"][0]["match"] is not None
    assert vp_pos["named_by"][1]["match"] is False
    assert vp_pos["named_by"][2]["match"] is False

    # _linked & format_sisters: low-r sister kept, exact MIN_PROMPT_PEARSON kept, tie & ordering.
    m_low_sis = sisters.SisterMatch(
        layer=0, neuron_idx=3, pole="positive", pearson=0.2, back_slug=s10, back_pearson=0.2
    )
    m_exact = sisters.SisterMatch(
        layer=0,
        neuron_idx=4,
        pole="positive",
        pearson=sisters.MIN_PROMPT_PEARSON,
        back_slug="other/L0/N0-positive",
        back_pearson=0.1,
    )
    row_link_out = row_obj.model_copy(update={"matches": [m_low_sis, m_exact], "rotated": 0.1})
    m_in_low = sisters.SisterMatch(
        layer=0,
        neuron_idx=10,
        pole="positive",
        pearson=0.2,
        back_slug="m--c/L0/N1-positive",
        back_pearson=0.2,
    )
    m_in_exact = sisters.SisterMatch(
        layer=0,
        neuron_idx=10,
        pole="positive",
        pearson=sisters.MIN_PROMPT_PEARSON,
        back_slug="other/L0/N0-positive",
        back_pearson=0.1,
    )
    row_link_in1 = row_in_mine.model_copy(
        update={"slug": "m--c/L0/N1-positive", "matches": [m_in_low], "rotated": 0.1}
    )
    row_link_in2 = row_in_mine.model_copy(
        update={"slug": "m--c/L0/N2-positive", "matches": [m_in_exact], "rotated": 0.9}
    )
    linked = sisters._linked(
        s10,
        {s10: [row_link_out]},
        {s10: [row_link_in1, row_link_in2]},
    )
    assert ("m--b/L0/N3-positive", 0.2, True) in linked
    assert ("m--b/L0/N4-positive", sisters.MIN_PROMPT_PEARSON, False) in linked
    assert ("m--c/L0/N1-positive", 0.2, True) in linked
    assert ("m--c/L0/N2-positive", sisters.MIN_PROMPT_PEARSON, False) in linked

    # format_sisters: equal-r keeps first, higher r wins, output sorts by r descending.
    r_dup1 = row_obj.model_copy(
        update={
            "other": "a/m",
            "matches": [
                sisters.SisterMatch(
                    layer=0,
                    neuron_idx=1,
                    pole="positive",
                    pearson=0.8,
                    back_slug=s10,
                    back_pearson=0.8,
                )
            ],
            "rotated": 0.1,
        }
    )
    r_dup2 = row_obj.model_copy(
        update={
            "other": "a/m",
            "matches": [
                sisters.SisterMatch(
                    layer=0,
                    neuron_idx=1,
                    pole="positive",
                    pearson=0.8,
                    back_slug="x/L0/N0-positive",
                    back_pearson=0.8,
                )
            ],
            "rotated": 0.99,
        }
    )
    r_rep1 = row_obj.model_copy(
        update={
            "other": "z/m",
            "matches": [
                sisters.SisterMatch(
                    layer=0,
                    neuron_idx=1,
                    pole="positive",
                    pearson=0.7,
                    back_slug=s10,
                    back_pearson=0.7,
                )
            ],
            "rotated": 0.1,
        }
    )
    r_rep2 = row_obj.model_copy(
        update={
            "other": "z/m",
            "matches": [
                sisters.SisterMatch(
                    layer=0,
                    neuron_idx=1,
                    pole="positive",
                    pearson=0.9,
                    back_slug="x/L0/N0-positive",
                    back_pearson=0.9,
                )
            ],
            "rotated": 0.99,
        }
    )
    findings = {
        "a--m/L0/N1-positive": ("VERIFIED", "a-exp"),
        "z--m/L0/N1-positive": ("VERIFIED", "z-exp"),
    }
    formatted = sisters.format_sisters(
        s10, {s10: [r_dup1, r_dup2, r_rep1, r_rep2]}, findings, "proposer"
    )
    assert formatted.index("z--m/L0/N1-positive (r +0.90; VERIFIED)") < formatted.index(
        "a--m/L0/N1-positive (r +0.80, sister; VERIFIED)"
    )

    # sister_source_href: multi-slash ref splits from right.
    import openinterpretability.builder.hrefs as hrefs_mod

    href_calls = []
    orig_ehref = hrefs_mod.experiment_href
    monkeypatch.setattr(
        hrefs_mod,
        "experiment_href",
        lambda sl, ex: href_calls.append((sl, ex)) or orig_ehref(sl, ex),
    )
    href = sisters.sister_source_href("m--a/L0/N10-positive/20261001T120000Z")
    assert href_calls == [("m--a/L0/N10-positive", "20261001T120000Z")]
    assert "m--a/L0/N10-positive" in href and "20261001T120000Z" in href

    # sister_tests: equal timestamp keeps first status (strict >).
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    ref_str = "m--b/L0/N1-positive/exp0"
    e1 = SimpleNamespace(
        record=make_rec("m/a", 1, prov1, status="VERIFIED", ts=t1).model_copy(
            update={
                "submission": make_rec("m/a", 1, prov1).submission.model_copy(
                    update={"sister_of": ref_str}
                )
            }
        )
    )
    e2 = SimpleNamespace(
        record=make_rec("m/a", 1, prov1, status="REFUTED", ts=t1).model_copy(
            update={
                "submission": make_rec("m/a", 1, prov1).submission.model_copy(
                    update={"sister_of": ref_str}
                )
            }
        )
    )
    st = sisters.sister_tests([e1, e2])
    assert st[(e1.record.submission.identifier.slug, "m--b/L0/N1-positive")] == "VERIFIED"

    # pole_findings: skips non-neuron before neuron (kills continue -> break).
    import openinterpretability.builder.registry.tree as tree_mod

    orig_bt = tree_mod.build_tree
    fake_unit_n = SimpleNamespace(
        is_neuron=True,
        standings={"pos": SimpleNamespace(status="VERIFIED", lead=SimpleNamespace(record=r_a10_1))},
    )
    monkeypatch.setattr(
        tree_mod,
        "build_tree",
        lambda _r, _e: [
            SimpleNamespace(
                layers=[SimpleNamespace(units=[SimpleNamespace(is_neuron=False), fake_unit_n])]
            )
        ],
    )
    pf = sisters.pole_findings([r_head, r_a10_1], [])
    monkeypatch.setattr(tree_mod, "build_tree", orig_bt)
    assert s10 in pf and pf[s10][0] == "VERIFIED"

    # sister_context & _records_of: short-circuits before _linked on guard checks.
    wiki_sc = tmp_path / "wiki_sc"
    b_rec = make_rec("m/b", 1, prov1)
    b_slug = b_rec.submission.identifier.slug
    b_dir = wiki_sc / "experiments" / b_slug
    b_dir.mkdir(parents=True)
    (b_dir / "20260101T000000Z.json").write_text(b_rec.model_dump_json())
    row_sc = row_obj.model_copy(
        update={
            "other": "m/b",
            "matches": [
                sisters.SisterMatch(
                    layer=0,
                    neuron_idx=1,
                    pole="positive",
                    pearson=0.9,
                    back_slug=s10,
                    back_pearson=0.9,
                )
            ],
            "rotated": 0.1,
        }
    )
    sc_path = tmp_path / "sc_sisters.jsonl"
    sc_path.write_text(row_sc.model_dump_json() + "\n")
    linked_calls = []
    orig_linked = sisters._linked
    monkeypatch.setattr(
        sisters,
        "_linked",
        lambda sl, rs, nb: linked_calls.append(sl) or orig_linked(sl, rs, nb),
    )
    assert sisters.sister_context(r_head.submission.identifier, wiki_sc, "proposer", sc_path) == ""
    assert (
        sisters.sister_context(
            r_a10_1.submission.identifier, wiki_sc, "proposer", tmp_path / "none.jsonl"
        )
        == ""
    )
    assert (
        sisters.sister_context(
            r_a10_1.submission.identifier, tmp_path / "no_wiki", "proposer", sc_path
        )
        == ""
    )
    assert linked_calls == []
    ctx = sisters.sister_context(r_a10_1.submission.identifier, wiki_sc, "reviewer", sc_path)
    assert b_slug in ctx and sisters.ADVICE["reviewer"] in ctx
    assert (
        sisters.sister_context(
            r_a10_1.submission.identifier, wiki_sc, "reviewer", sc_path, exclude={b_slug}
        )
        == ""
    )
    monkeypatch.setattr(sisters, "_linked", orig_linked)

    # load_sister_source, sister_ref, sister_brief.
    src_p = tmp_path / "src_ver.json"
    src_p.write_text(b_rec.model_dump_json())
    assert (
        sisters.load_sister_source(src_p, r_a10_1.submission.identifier).verdict.status
        == "VERIFIED"
    )
    with pytest.raises(ValueError, match="not a VERIFIED experiment"):
        p_ref = tmp_path / "src_ref.json"
        p_ref.write_text(make_rec("m/b", 1, prov1, status="REJECTED").model_dump_json())
        sisters.load_sister_source(p_ref, r_a10_1.submission.identifier)
    with pytest.raises(ValueError, match=r"^sister studies are between neuron poles$"):
        sisters.load_sister_source(src_p, r_head.submission.identifier)
    with pytest.raises(ValueError, match=r"^sister studies are between neuron poles$"):
        monkeypatch.setattr(
            sisters.AuditRecord,
            "model_validate_json",
            classmethod(lambda _cls, _raw: r_head),
        )
        sisters.load_sister_source(src_p, r_a10_1.submission.identifier)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="a sister is in another model"):
        sisters.load_sister_source(src_p, b_rec.submission.identifier)

    ref_out = sisters.sister_ref(b_rec)
    assert ref_out.startswith(f"{b_slug}/")
    brief = sisters.sister_brief(b_rec)
    assert f"VERIFIED for {b_rec.submission.identifier}" in brief
    assert f"> {b_rec.submission.natural_language_explanation}" in brief


def test_corpus_sampling_hub_options_chat_globs_and_license(tmp_path, monkeypatch):
    import huggingface_hub as hf_mod

    # sample_documents: ThreadPoolExecutor(16), take calculation with 1 group vs 4 groups.
    pool_workers = []
    orig_pool = corpus.ThreadPoolExecutor

    def spy_pool(max_workers=None, *a, **kw):
        pool_workers.append(max_workers)
        return orig_pool(max_workers, *a, **kw)

    monkeypatch.setattr(corpus, "ThreadPoolExecutor", spy_pool)
    monkeypatch.setattr(corpus, "row_groups", lambda _fs, p: 1 if p == "one.parquet" else 2)
    monkeypatch.setattr(
        corpus,
        "read_row_group",
        lambda _fs, p, i, _cols: pa.table({"t": [f"{p}:{i}:{j}" for j in range(5)]}),
    )
    got_one = corpus.sample_documents(
        None,
        ["one.parquet"],
        text_column="t",
        documents=4,
        seed=0,
        max_chars=100,
        docs_per_row_group=1,
    )
    assert pool_workers[-1] == 16 and len(got_one) == 4

    got_four = corpus.sample_documents(
        None,
        ["a.parquet", "b.parquet"],
        text_column="t",
        documents=3,
        seed=0,
        max_chars=100,
        docs_per_row_group=1,
    )
    assert len(got_four) == 3
    assert len({x.rsplit(":", 1)[0] for x in got_four}) == 3

    # _read_groups: exact chat multi-column ValueError and empty row skipped by chat.
    with pytest.raises(ValueError, match=r"^a chat template writes one column of conversations$"):
        list(corpus._read_groups(None, [], "a,b", chat=lambda x: str(x)))

    chat_seen = []
    monkeypatch.setattr(
        corpus,
        "read_row_group",
        lambda _fs, _p, _i, _c: pa.table({"msgs": [None, ["hi"]]}),
    )
    rows_chat = list(
        corpus._read_groups(None, [("p", 0)], "msgs", chat=lambda r: chat_seen.append(r) or "OK")
    )
    assert rows_chat == [(["", "OK"], None)] and chat_seen == [["hi"]]

    # build_from_hub: checks defaults and forwarding of first, chat_template_revision, ascii.
    sh_calls, wc_calls = [], []
    monkeypatch.setattr(
        corpus,
        "_sample_hub",
        lambda ds, **kw: sh_calls.append((ds, kw)) or (["hi"], None, {"dataset": ds}),
    )
    monkeypatch.setattr(
        corpus,
        "write_corpus",
        lambda texts, out, **kw: wc_calls.append((texts, out, kw)) or "WROTE",
    )
    assert corpus.build_from_hub("ds/1", tmp_path / "c.jsonl", files="a.parquet") == "WROTE"
    assert sh_calls[-1][1]["documents"] == 500
    assert sh_calls[-1][1]["seed"] == 0
    assert sh_calls[-1][1]["max_chars"] == 3000
    assert sh_calls[-1][1]["first"] is False
    assert sh_calls[-1][1]["chat_template_revision"] is None
    assert wc_calls[-1][2]["ascii"] is False

    corpus.build_from_hub(
        "ds/1",
        tmp_path / "c2.jsonl",
        files="a.parquet",
        first=True,
        chat_template="t",
        chat_template_revision="crev",
        ascii=True,
    )
    assert sh_calls[-1][1]["first"] is True
    assert sh_calls[-1][1]["chat_template_revision"] == "crev"
    assert wc_calls[-1][2]["ascii"] is True
    monkeypatch.undo()

    # _sample_hub: defaults, _chat revision, _license list join, first flag, source keys.
    chat_args, lic_args, first_called, sample_called = [], [], [], []
    monkeypatch.setattr(
        corpus,
        "_chat",
        lambda ct, rev, lay: chat_args.append((ct, rev, lay)) or (None, rev),
    )
    monkeypatch.setattr(
        corpus,
        "_license",
        lambda api, ds, info, rev: lic_args.append((ds, rev)) or ["mit", "apache"],
    )
    monkeypatch.setattr(
        hf_mod,
        "HfApi",
        lambda: SimpleNamespace(dataset_info=lambda ds, revision=None: SimpleNamespace(sha="sha1")),
    )
    monkeypatch.setattr(
        hf_mod,
        "HfFileSystem",
        lambda: SimpleNamespace(glob=lambda pat: ["f1.parquet"]),
    )
    monkeypatch.setattr(
        corpus,
        "first_documents",
        lambda *a, **kw: first_called.append(True) or ["doc1"],
    )
    monkeypatch.setattr(
        corpus,
        "sample_documents",
        lambda *a, **kw: sample_called.append(True) or ["doc2"],
    )
    texts_s, labels_s, src_s = corpus._sample_hub(
        "ds/x",
        files="a.parquet",
        text_column="col_t",
        revision="r1",
        documents=2,
        seed=3,
        max_chars=50,
        docs_per_row_group=7,
        layout="l1",
        chat_template="ct",
        chat_template_revision="ctrev",
    )
    assert texts_s == ["doc2"] and labels_s is None and sample_called == [True]
    assert chat_args[-1] == ("ct", "ctrev", "l1")
    assert lic_args[-1] == ("ds/x", "r1")
    assert src_s["text_column"] == "col_t"
    assert src_s["docs_per_row_group"] == 7
    assert src_s["layout"] == "l1"
    assert src_s["first"] is False
    assert src_s["license"] == "mit, apache"

    texts_f, _, src_f = corpus._sample_hub(
        "ds/x",
        files="a.parquet",
        text_column="col_t",
        revision="r1",
        documents=2,
        seed=3,
        max_chars=50,
        docs_per_row_group=7,
        layout=None,
        first=True,
    )
    assert texts_f == ["doc1"] and first_called == [True] and src_f["first"] is True
    monkeypatch.undo()

    # _check_options: exact ValueError messages for all 3 conflict rules.
    with pytest.raises(
        ValueError,
        match=r"^a corpus's languages come from lang_pattern or detect_lang, not both$",
    ):
        corpus._check_options(None, "p", True, None, False)
    with pytest.raises(
        ValueError,
        match=(
            r"^a corpus's programming languages come from "
            r"code_language_column or detect_code, not both$"
        ),
    ):
        corpus._check_options(None, None, False, "col", True)
    with pytest.raises(
        ValueError,
        match=r"^a layout joins rows, so a column can't label its documents$",
    ):
        corpus._check_options("lay", None, False, "col", False)

    # _chat: exact layout error and revision forwarding to chat_formatter.
    with pytest.raises(ValueError, match=r"^a layout joins rows of text, not conversations$"):
        corpus._chat("tok", "rev1", "lay")
    cf_calls = []
    monkeypatch.setattr(
        corpus, "chat_formatter", lambda ct, rev: cf_calls.append((ct, rev)) or ("FMT", rev)
    )
    assert corpus._chat("tok", "rev1", None) == ("FMT", "rev1")
    assert cf_calls == [("tok", "rev1")]

    # _document_labels: returns empty dict when lang_pattern is None and detect_lang is False.
    assert corpus._document_labels(["a"], ["g"], None, False) == ({}, None)

    # _read_globs: exact origin count across two globs.
    fs_g = SimpleNamespace(glob=lambda pat: [pat])
    tx, orig = corpus._read_globs(
        fs_g,
        "r@1",
        "g1,g2",
        4,
        lambda paths, documents: [f"{paths[0]}:{i}" for i in range(documents)],
    )
    assert len(tx) == 4 and orig == ["g1", "g1", "g2", "g2"]

    # _license: passes dataset name to api.dataset_info when card_data is missing on a revision.
    di_calls = []
    api_lic = SimpleNamespace(
        dataset_info=lambda ds: (
            di_calls.append(ds)
            or SimpleNamespace(card_data=SimpleNamespace(to_dict=lambda: {"license": "bsd"}))
        )
    )
    assert (
        corpus._license(api_lic, "ds/z", SimpleNamespace(card_data=None), "refs/convert/parquet")
        == "bsd"
    )
    assert di_calls == ["ds/z"]


def test_cli_evidence_record_draw_and_check_dictionary(tmp_path, monkeypatch, capsys):
    import openinterpretability.builder.archive.wiki as wiki_mod
    import openinterpretability.cli as cli_mod
    import openinterpretability.core.analysis.draws as draws_mod
    import openinterpretability.harness.dictionaries as dict_mod

    # record_draw: both random_pick=True and False write to stderr (not stdout).
    monkeypatch.setattr(cli_mod, "_skip_wiki", lambda _w: False)
    monkeypatch.setattr(draws_mod, "write_draw", lambda _d, _w: "draw.json")
    monkeypatch.setattr(wiki_mod, "write_stop_page", lambda _d, _w: "stop.md")
    exc_u = SimpleNamespace(draw=SimpleNamespace(outcome="no_firing"))

    cli_evidence.record_draw(exc_u, True, tmp_path)
    cap1 = capsys.readouterr()
    assert cap1.out == "" and cap1.err == "Recorded the no-firing draw: draw.json\n"

    cli_evidence.record_draw(exc_u, False, tmp_path)
    cap2 = capsys.readouterr()
    assert cap2.out == "" and cap2.err == "Recorded the no-firing stop: stop.md\n"

    # check_dictionary: all error paths, exact messages, param_hint, and context_tokens boundaries.
    with pytest.raises(click.UsageError) as e_none:
        cli_evidence.check_dictionary(None, None, None)
    assert e_none.value.message == "--unit feature needs --dictionary."

    spec_calls = []

    def fake_spec(name):
        spec_calls.append(name)
        if name == "bad":
            raise ValueError("unknown dict")
        if name == "unlimited":
            return SimpleNamespace(model_name="org/m", context_tokens=None)
        return SimpleNamespace(model_name="org/m", context_tokens=128)

    monkeypatch.setattr(dict_mod, "dictionary_spec", fake_spec)
    with pytest.raises(click.BadParameter) as e_bad:
        cli_evidence.check_dictionary("bad", None, None)
    assert e_bad.value.message == "unknown dict" and e_bad.value.param_hint == "--dictionary"
    assert spec_calls[-1] == "bad"

    with pytest.raises(click.UsageError) as e_model:
        cli_evidence.check_dictionary("d1", "other/m", 64)
    assert e_model.value.message == "d1 is a dictionary for org/m."

    with pytest.raises(click.UsageError) as e_win_none:
        cli_evidence.check_dictionary("d1", "org/m", None)
    assert (
        e_win_none.value.message
        == "d1 only fits contexts of up to 128 tokens; scan with --window-tokens 128."
    )

    with pytest.raises(click.UsageError) as e_win_over:
        cli_evidence.check_dictionary("d1", "org/m", 129)
    assert (
        e_win_over.value.message
        == "d1 only fits contexts of up to 128 tokens; scan with --window-tokens 128."
    )

    assert cli_evidence.check_dictionary("d1", "org/m", 128) == "org/m"
    assert cli_evidence.check_dictionary("unlimited", None, None) == "org/m"
