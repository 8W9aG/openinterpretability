"""Fast mutation-killing tests for top-level modules (part 3, wave 1)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from openinterpretability.answers import inverse_claims
from openinterpretability.checking import errata_checks
from openinterpretability.cli.auditing import cli_evidence_store
from openinterpretability.corpora import corpus_layouts, names
from openinterpretability.corpora.names import (
    person_matches as real_person_matches,
)
from openinterpretability.corpora.names import (
    pos_matches as real_pos_matches,
)
from openinterpretability.explain import explain_corpus
from openinterpretability.loops import loop_bugs
from openinterpretability.planning import (
    planner,
    planner_circuits,
    planner_explanations,
    planner_sisters,
    planner_superpositions,
)


def test_explain_corpus_built_message(tmp_path, monkeypatch):
    from openinterpretability.corpora import corpus_rebuild

    seen_echo, seen_cached = [], []
    monkeypatch.setattr(
        corpus_rebuild,
        "cached",
        lambda src, msg: seen_cached.append((src, msg)) or tmp_path / "c.jsonl",
    )
    out = explain_corpus._built(explain_corpus.EXPLAIN_CORPUS, seen_echo.append)
    assert out == tmp_path / "c.jsonl"
    assert seen_cached == [
        (
            explain_corpus.EXPLAIN_CORPUS,
            "the explain corpus can't be built. Pass --corpus with a corpus file",
        )
    ]
    assert len(seen_echo) == 1


def test_cli_evidence_store_added_forwards_args(tmp_path, monkeypatch):
    from openinterpretability.checking import checks
    from openinterpretability.reproduction import reproduce_explanation

    seen = []
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    monkeypatch.setattr(checks, "changed_records", lambda w, b: seen.append((w, b)) or [p1, p2])
    monkeypatch.setattr(reproduce_explanation, "is_explanation", lambda p: p == p1)
    assert cli_evidence_store._added(tmp_path, "origin/main") == [p2]
    assert seen == [(tmp_path, "origin/main")]


def test_planner_superpositions_continue_pyproject_and_stopped(tmp_path, monkeypatch):
    from openinterpretability.core.analysis import draws

    # _stopped does not call load_stops when wiki_dir does not exist.
    called_stops = []
    monkeypatch.setattr(draws, "load_stops", lambda w: called_stops.append(w) or [])
    assert planner_superpositions._stopped(tmp_path / "no_wiki") == set()
    assert called_stops == []

    # superposition_candidates: exact pyproject.toml path, continue (not break!) on studied/claimed.
    defs_dir = tmp_path / planner_superpositions.DEFINITIONS_DIR
    defs_dir.mkdir(parents=True)
    d1 = {
        "model": "m/1",
        "layer": 0,
        "members": [{"neuron_idx": 1, "weight": 0.6}, {"neuron_idx": 11, "weight": 0.8}],
        "method": "pca",
        "source": "s",
    }
    d2 = {
        "model": "m/1",
        "layer": 0,
        "members": [{"neuron_idx": 2, "weight": 0.6}, {"neuron_idx": 12, "weight": 0.8}],
        "method": "pca",
        "source": "s",
    }
    d3 = {
        "model": "m/1",
        "layer": 0,
        "members": [{"neuron_idx": 3, "weight": 0.6}, {"neuron_idx": 13, "weight": 0.8}],
        "method": "pca",
        "source": "s",
    }
    (defs_dir / "m--1.jsonl").write_text("\n".join(json.dumps(d) for d in (d1, d2, d3)) + "\n")
    id1 = planner_superpositions.definition_identifier(d1)
    id2 = planner_superpositions.definition_identifier(d2)
    id3 = planner_superpositions.definition_identifier(d3)

    seen_pyp = []
    monkeypatch.setattr(
        planner_superpositions,
        "configured_windows",
        lambda p: seen_pyp.append(str(p)) or {},
    )
    cands = planner_superpositions.superposition_candidates(
        {id1.slug: "done"}, [planner.claim_key(id2.slug)], tmp_path
    )
    assert seen_pyp == [str(tmp_path / "pyproject.toml")]
    assert [c.slug for c in cands] == [id3.slug]


def test_corpus_layouts_book_passages_boundaries_and_chat_revision(monkeypatch):
    # Book with real front matter, 4 inner paragraphs (kills [2:-1] and [1:-2]), and back matter.
    front = "F" * 100
    back = "\n\n" + "B" * 60 + "\n\nEND"
    inner = "p0\n\np1\n\np2\n\np3"
    book = front + "\n\n" + inner + back
    # Verify back-matter cut drops the back paragraph (kills len(text) + int(...) vs - int(...)).
    out = corpus_layouts.book_passages([None, "", "short", book])
    assert len(out) == 1
    assert "p0" in out[0] and "p1" in out[0] and "p2" in out[0] and "B" * 60 not in out[0]

    # Exact 4 paragraphs inside body: paragraphs[1:-1] keeps p1 and p2 only.
    small = "X" * 20 + "p0\n\np1\n\np2\n\np3" + "Y" * 10
    assert corpus_layouts.book_passages([small]) == ["p1\n\np2"]

    # First paragraph alone longer than PASSAGE_CHARS must NOT emit a leading "" passage.
    huge = "A" * (corpus_layouts.PASSAGE_CHARS + 50)
    big_book = "X" * 400 + "\n\n" + huge + "\n\n" + "Y" * 400
    res_huge = corpus_layouts.book_passages([big_book])
    assert res_huge == [huge]

    # Two paragraphs whose joined length == PASSAGE_CHARS stay in ONE passage (kills >= vs >).
    half_a = "a" * (corpus_layouts.PASSAGE_CHARS // 2 - 1)
    half_b = "b" * (corpus_layouts.PASSAGE_CHARS - len(half_a) - 2)
    assert len(f"{half_a}\n\n{half_b}") == corpus_layouts.PASSAGE_CHARS
    exact_book = "X" * 400 + "\n\n" + half_a + "\n\n" + half_b + "\n\n" + "Y" * 400
    assert corpus_layouts.book_passages([exact_book]) == [f"{half_a}\n\n{half_b}"]

    # chat_formatter passes explicit revision to HfApi().model_info.
    import huggingface_hub
    import transformers

    seen_info, seen_tok = [], []

    class _FakeApi:
        def model_info(self, model, revision=None):
            seen_info.append((model, revision))
            return SimpleNamespace(sha="sha42")

    class _FakeTok:
        chat_template = "tpl"

        def apply_chat_template(self, msgs, tokenize=True):
            return f"tok={tokenize}:{len(msgs)}"

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, m, revision=None: seen_tok.append((m, revision)) or _FakeTok()),
    )
    render, rev = corpus_layouts.chat_formatter("org/m", revision="rev-1")
    assert rev == "sha42"
    assert seen_info == [("org/m", "rev-1")]
    assert seen_tok == [("org/m", "sha42")]
    assert render(None) == "tok=False:0"


def test_planner_circuits_candidate_commands_and_model_name(tmp_path, monkeypatch):
    # commands uses DEFAULT_EXCHANGE_DIR/key.
    cmds = planner_circuits.commands("org/m", "C1", "k1")
    assert cmds[0].startswith("open-interpretability circuits propose --model org/m --circuit C1")
    assert f"--task {planner_circuits.DEFAULT_EXCHANGE_DIR}/k1/task.json" in cmds[0]
    assert f"--out {planner_circuits.DEFAULT_EXCHANGE_DIR}/k1/hypothesis.json" in cmds[0]
    assert cmds[1] == (
        f"open-interpretability circuits review --hypothesis "
        f"{planner_circuits.DEFAULT_EXCHANGE_DIR}/k1/hypothesis.json "
        f"--probes {planner_circuits.DEFAULT_EXCHANGE_DIR}/k1/probes.json"
    )

    # _model_name checks exact root / "pyproject.toml".
    seen_pyp = []
    monkeypatch.setattr(
        planner, "configured_models", lambda p: seen_pyp.append(str(p)) or ["org/m"]
    )
    assert planner_circuits._model_name(tmp_path, "org--m") == "org/m"
    assert seen_pyp == [str(tmp_path / "pyproject.toml")]

    # _candidate with no newest record: exact rationale, skills, commands, slug.
    monkeypatch.setattr(planner_circuits, "newest_record", lambda *a: None)
    cand = planner_circuits._candidate(tmp_path, "org--m", "C1", frozenset({"L0/H0"}))
    expected_slug = "org--m/circuits/C1"
    assert cand == planner.Candidate(
        kind="circuit",
        model="org/m",
        weight=planner_circuits.CIRCUIT_WEIGHT,
        rationale="a circuit with no experiment",
        commands=planner_circuits.commands("org/m", "C1", planner.claim_key(expected_slug)),
        slug=expected_slug,
        skills=planner.SKILLS["circuit"],
        record=None,
    )


def test_names_download_model_path_cache_and_annotate(tmp_path, monkeypatch):
    cache_root = tmp_path / "deep" / "cache"
    monkeypatch.setattr(names, "_cache_dir", lambda: cache_root)

    # _download: exact .part suffix, exact read(1 << 20) chunk size, sha256 verification.
    payload = b"wheel-bytes"
    monkeypatch.setattr(names, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    seen_reads = []

    class _Resp:
        def __init__(self, data):
            self._bio = io.BytesIO(data)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            seen_reads.append(n)
            return self._bio.read(n)

    monkeypatch.setattr(names.urllib.request, "urlopen", lambda url: _Resp(payload))
    seen_part_names = []
    real_replace = Path.replace

    def spy_replace(self, target):
        seen_part_names.append(self.name)
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", spy_replace)
    wheel = tmp_path / "m.whl"
    names._download(wheel)
    assert wheel.read_bytes() == payload
    assert seen_reads == [1 << 20, 1 << 20]
    assert seen_part_names == ["m.part"]

    # model_path: creates missing parent AND works when parent exists; checks exact .whl &
    # .unpacking.
    seen_dl, seen_rm = [], []

    def fake_dl(w: Path):
        seen_dl.append(w.name)
        with zipfile.ZipFile(w, "w") as zf:
            zf.writestr(f"en_core_web_trf/{names.MODEL}/meta.json", "{}")

    real_rmtree = names.shutil.rmtree

    def spy_rmtree(p, ignore_errors=False):
        seen_rm.append((Path(p).name if p is not None else None, ignore_errors))
        if p is not None:
            real_rmtree(p, ignore_errors=ignore_errors)

    monkeypatch.setattr(names, "_download", fake_dl)
    monkeypatch.setattr(names.shutil, "rmtree", spy_rmtree)
    p1 = names.model_path()
    assert p1.exists()
    assert seen_dl == [Path(names.MODEL).with_suffix(".whl").name]
    assert seen_rm == [(Path(names.MODEL).with_suffix(".unpacking").name, True)]

    # Second call with existing parent dir (root deleted, parent exists) exercises exist_ok=True.
    real_rmtree(cache_root / names.MODEL)
    p2 = names.model_path()
    assert p2 == p1 and p2.exists()

    # _cached: exact sha256 key and MODEL_SHA256[:12] prefix.
    cpath = names._cached("names", "hello")
    expected_key = hashlib.sha256(b"hello").hexdigest()
    assert cpath == cache_root / "names" / names.MODEL_SHA256[:12] / f"{expected_key}.json"

    # _write: creates nested parent, uses .{pid}.part, overwrites existing file.
    seen_part_names.clear()
    target = tmp_path / "w" / "sub" / "item.json"
    names._write(target, [1, 2])
    assert json.loads(target.read_text()) == [1, 2]
    assert seen_part_names == [f"item.{os.getpid()}.part"]
    names._write(target, [3])
    assert json.loads(target.read_text()) == [3]

    # _annotate / pos_matches (person_matches is stubbed by conftest's autouse fixture).
    class _FakeDoc:
        ents = [
            SimpleNamespace(start_char=10, end_char=15, label_="PERSON"),
            SimpleNamespace(start_char=0, end_char=4, label_="PERSON"),
            SimpleNamespace(start_char=5, end_char=8, label_="ORG"),
        ]

        def __iter__(self):
            return iter(
                [
                    SimpleNamespace(idx=0, text="Ada", pos_="PROPN", is_space=False),
                    SimpleNamespace(idx=3, text=" ", pos_="SPACE", is_space=True),
                    SimpleNamespace(idx=4, text="", pos_="", is_space=False),
                ]
            )

    monkeypatch.setattr(names, "_model", lambda: lambda txt: _FakeDoc())
    seen_kinds = []
    real_cached = names._cached

    def spy_cached(kind: str, text: str) -> Path:
        seen_kinds.append(kind)
        return real_cached(kind, text)

    monkeypatch.setattr(names, "_cached", spy_cached)
    assert real_person_matches("Ada works") == ((0, 4, "person"), (10, 15, "person"))
    assert real_pos_matches("Ada works") == ((0, 3, "PROPN"),)
    assert seen_kinds == ["names", "names", "pos", "pos"]


def test_planner_explanations_all_paths(tmp_path, monkeypatch):
    from openinterpretability.builder.pages import explanation_pages

    # load_prompts: missing file -> []; present file with blank lines -> parsed.
    assert planner_explanations.load_prompts(tmp_path) == []
    pfile = tmp_path / planner_explanations.PROMPTS
    pfile.parent.mkdir(parents=True)
    pfile.write_text('{"prompt": "p1"}\n\n{"prompt": "p2"}\n')
    assert planner_explanations.load_prompts(tmp_path) == [{"prompt": "p1"}, {"prompt": "p2"}]

    # explanation_slug default position=-1 matches prompt_id(model, -1, prompt) exactly.
    from openinterpretability.core.records.explanation_records import prompt_id

    assert planner_explanations.explanation_slug("org/m", "hi") == (
        f"org--m/explanations/{prompt_id('org/m', -1, 'hi')}"
    )
    assert planner_explanations.explanation_slug("org/m", "hi", 0) == (
        f"org--m/explanations/{prompt_id('org/m', 0, 'hi')}"
    )

    # _explain quotes arguments and sets exact Candidate fields (including non-empty SKILLS).
    monkeypatch.setitem(planner.SKILLS, "explanation", ["exp-skill"])
    cand = planner_explanations._explain("org/m", "a 'b'", "why text")
    assert cand == planner.Candidate(
        kind="explanation",
        model="org/m",
        weight=planner_explanations.EXPLANATION_WEIGHT,
        rationale="why text",
        commands=["open-interpretability explain --model org/m -- 'a '\"'\"'b'\"'\"''"],
        slug=planner_explanations.explanation_slug("org/m", "a 'b'"),
        skills=["exp-skill"],
    )

    # unit_candidates: skips empty/studied/stopped/invalid/no-pole/duplicate; handles head & neuron.
    long_prompt = "P" * 70
    u_empty = SimpleNamespace(slug="", status="unstudied", share=0.1)
    u_studied = SimpleNamespace(slug="org--m/L0/N1-positive", status="unstudied", share=0.1)
    u_stopped = SimpleNamespace(slug="org--m/L0/N2-positive", status="stopped", share=0.1)
    u_bad_slug = SimpleNamespace(slug="not-a-unit", status="unstudied", share=0.1)
    u_no_pole = SimpleNamespace(slug="org--m/L1/N9", status="unstudied", share=0.1)
    u_neuron = SimpleNamespace(slug="org--m/L1/N34-negative", status="unstudied", share=0.25)
    u_dup = SimpleNamespace(slug="org--m/L1/N34-negative", status="unstudied", share=0.25)
    u_head = SimpleNamespace(slug="org--m/L2/H5", status="unstudied", share=0.15)
    view = SimpleNamespace(
        stale=True,
        changed=["c1", "c2"],
        record=SimpleNamespace(
            model_name="org/m",
            prompt=long_prompt,
            units=[
                u_empty,
                u_studied,
                u_stopped,
                u_bad_slug,
                u_no_pole,
                u_neuron,
                u_dup,
                u_head,
            ],
        ),
    )
    uc = planner_explanations.unit_candidates(
        [view], {"org--m/L0/N1-positive": "st"}, {"org/m": 64}
    )
    assert len(uc) == 2
    assert uc[0].kind == "explore" and uc[0].model == "org/m"
    assert uc[0].weight == planner_explanations.UNIT_WEIGHT
    assert uc[0].layer == 1 and uc[0].slug == "org--m/L1/N34-negative"
    assert uc[0].skills == planner.SKILLS["explore"]
    assert "--window-tokens 64" in uc[0].commands[0]
    assert uc[0].audit == planner._audit_options(uc[0].commands)
    assert (
        uc[0].rationale
        == f"unstudied, and the explanation of {'P' * 60!r} needs it (25.0% of the attribution)"
    )
    assert uc[1].layer == 2 and uc[1].slug == "org--m/L2/H5" and "--head 5" in uc[1].commands[0]

    # explanation_candidates: stale + fresh seeded + unit candidates + claims filter + exact
    # pyproject.toml.
    seen_pyp = []
    monkeypatch.setattr(explanation_pages, "load_views", lambda w, s: [view])
    monkeypatch.setattr(
        planner_explanations,
        "configured_windows",
        lambda p: seen_pyp.append(str(p)) or {"org/m": 64},
    )
    all_c = planner_explanations.explanation_candidates(
        {"org--m/L0/N1-positive": "st"},
        [planner.claim_key("org--m/L2/H5")],
        tmp_path,
        ["org/m"],
        seed=0,
    )
    assert seen_pyp == [str(tmp_path / "pyproject.toml")]
    slugs = [c.slug for c in all_c]
    assert "org--m/L2/H5" not in slugs
    assert "org--m/L1/N34-negative" in slugs
    stale_c = [c for c in all_c if "stale: 2 cited units" in c.rationale]
    assert len(stale_c) == 1 and long_prompt in stale_c[0].commands[0]
    assert any(c.rationale == "a prompt that no explanation covers yet" for c in all_c)


def test_planner_sisters_all_paths(tmp_path, monkeypatch):
    from openinterpretability.crossmodel import sisters as sisters_mod

    m_sister = SimpleNamespace(
        layer=1, neuron_idx=2, pole="positive", pearson=0.9, slug=lambda o: f"{o}/L1/N2+"
    )
    m_other = SimpleNamespace(
        layer=2, neuron_idx=3, pole="negative", pearson=-0.5, slug=lambda o: f"{o}/L2/N3-"
    )
    row = SimpleNamespace(other="m/2", sister=m_sister, matches=[m_sister, m_other])

    assert planner_sisters.link_affinity(row, m_sister) == 1.0
    assert planner_sisters.link_affinity(row, m_other) == pytest.approx(
        planner_sisters.LINK_WEIGHT * 0.01
    )
    m_pos = SimpleNamespace(pearson=0.4)
    assert planner_sisters.link_affinity(row, m_pos) == pytest.approx(
        planner_sisters.LINK_WEIGHT * 0.4
    )

    state = SimpleNamespace(
        slug="m--1/L0/N0+",
        record_path=Path("wiki/experiments/r.json"),
        record=SimpleNamespace(
            verdict=SimpleNamespace(status="VERIFIED"),
            submission=SimpleNamespace(
                identifier=SimpleNamespace(kind="mlp_neuron_pole", model_name="m/1")
            ),
        ),
    )
    state_head = SimpleNamespace(
        slug="m--1/L0/H0",
        record_path=Path("wiki/experiments/h.json"),
        record=SimpleNamespace(
            verdict=SimpleNamespace(status="VERIFIED"),
            submission=SimpleNamespace(
                identifier=SimpleNamespace(kind="attn_head", model_name="m/1")
            ),
        ),
    )
    state_rej = SimpleNamespace(
        slug="m--1/L0/N9+",
        record_path=Path("wiki/experiments/x.json"),
        record=SimpleNamespace(
            verdict=SimpleNamespace(status="REJECTED"),
            submission=SimpleNamespace(
                identifier=SimpleNamespace(kind="mlp_neuron_pole", model_name="m/1")
            ),
        ),
    )
    monkeypatch.setattr(planner_sisters, "_decay", lambda st, cl, now: (0.5, ["decayed"]))
    # _unmatched exact fields with and without window.
    u_cand = planner_sisters._unmatched(state, "m/2", 64, 7, [], "NOW")
    digest = hashlib.sha256(b"7 m--1/L0/N0+ m/2").digest()
    exp_seed = int.from_bytes(digest[:4])
    exp_audit = (
        f"--model m/2 --random --seed {exp_seed} "
        "--window-tokens 64 --sister-of wiki/experiments/r.json"
    )
    assert u_cand == planner.Candidate(
        kind="sister",
        model="m/2",
        weight=planner.BASE_WEIGHTS["sister"] * planner_sisters.UNMATCHED_WEIGHT * 0.5,
        rationale=(
            "a random pole of m/2, matched by no search, with m--1/L0/N0+'s explanation: "
            "the control for its matches; decayed"
        ),
        commands=[
            f"open-interpretability audit {exp_audit}",
            "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>",
        ],
        skills=planner.SKILLS["sister"],
        record="wiki/experiments/r.json",
        audit=exp_audit,
    )
    u_nw = planner_sisters._unmatched(state, "m/2", None, 7, [], "NOW")
    assert "--window-tokens" not in u_nw.audit

    # _sister: sister match vs correlated match + claimed 0.05 decay + window.
    s_cand = planner_sisters._sister(state, row, m_sister, 32, [], "NOW")
    exp_sa = (
        "--model m/2 --layer 1 --neuron 2 --pole positive "
        "--window-tokens 32 --sister-of wiki/experiments/r.json"
    )
    assert s_cand == planner.Candidate(
        kind="sister",
        model="m/2",
        weight=planner.BASE_WEIGHTS["sister"] * 1.0 * 0.5,
        rationale="sister of m--1/L0/N0+ (r +0.90): does its explanation carry over?; decayed",
        commands=[
            f"open-interpretability audit {exp_sa}",
            "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>",
        ],
        slug="m/2/L1/N2+",
        skills=planner.SKILLS["sister"],
        layer=1,
        record="wiki/experiments/r.json",
        audit=exp_sa,
    )
    s_claimed = planner_sisters._sister(
        state, row, m_other, None, [planner.claim_key("m/2/L2/N3-")], "NOW"
    )
    assert s_claimed.weight == pytest.approx(
        planner.BASE_WEIGHTS["sister"] * planner_sisters.LINK_WEIGHT * 0.01 * 0.5 * 0.05
    )
    assert s_claimed.rationale == (
        "correlated match (not a sister) of m--1/L0/N0+ (r -0.50): "
        "does its explanation carry over?; "
        "decayed; an open PR already claims the match"
    )
    assert "--window-tokens" not in s_claimed.audit

    # sister_candidates: exact pyproject.toml, default seed=0, skips head/rejected/studied/out-of-
    # pool.
    seen_pyp = []
    monkeypatch.setattr(sisters_mod, "load_rows", lambda p: {state.slug: [row]})
    monkeypatch.setattr(
        planner_sisters,
        "configured_windows",
        lambda p: seen_pyp.append(str(p)) or {"m/2": 64},
    )
    # Put skipped states BEFORE state to kill continue->break; verify seed=0 and window=64.
    cands = planner_sisters.sister_candidates(
        {state_head.slug: state_head, state_rej.slug: state_rej, state.slug: state},
        [],
        "NOW",
        ["m/1", "m/2"],
        tmp_path,
    )
    assert seen_pyp == [str(tmp_path / "pyproject.toml")]
    assert len(cands) == 3  # 2 matches on m/2 + 1 unmatched on m/2 (not m/1)
    unmatched = [c for c in cands if c.slug is None][0]
    seed0 = int.from_bytes(hashlib.sha256(b"0 m--1/L0/N0+ m/2").digest()[:4])
    assert f"--seed {seed0}" in unmatched.audit
    assert "--window-tokens 64" in unmatched.audit


def test_inverse_claims_all_gates_boundaries_and_helpers(monkeypatch):
    from openinterpretability.scans import evidence

    assert inverse_claims.probe_kind(True, False) == "positive_holdout"
    assert inverse_claims.probe_kind(False, False) == "hard_negative"
    assert inverse_claims.probe_kind(False, True) == "positive_holdout"
    assert inverse_claims.probe_kind(True, True) == "hard_negative"

    pol = SimpleNamespace(
        min_hard_negatives=3,
        min_holdouts=4,
        min_specificity=0.8,
        min_sensitivity=0.7,
        min_counterfactual_reproduction=0.6,
        require_independent_review=True,
        max_active_share=0.5,
    )
    neg_eq = SimpleNamespace(clusters=3, rate=0.8)
    hold_eq = SimpleNamespace(clusters=4, rate=0.7)
    g_det = inverse_claims.gates(pol, neg_eq, hold_eq, 0.6, True, True, True, 0.49)
    assert g_det == {
        "enough_hard_negatives": True,
        "enough_holdouts": True,
        "specificity": True,
        "sensitivity": True,
        "counterfactual_reproduction": True,
        "lookahead_consistent": True,
        "independent_review": True,
        "beats_confound_baseline": True,
        "not_default_on": True,
    }
    # Boundaries: just below thresholds, None rates/repro, active_share == max_active_share.
    neg_low = SimpleNamespace(clusters=2, rate=None)
    hold_low = SimpleNamespace(clusters=3, rate=None)
    pol_no_ind = SimpleNamespace(**{**pol.__dict__, "require_independent_review": False})
    g_low = inverse_claims.gates(pol_no_ind, neg_low, hold_low, None, False, False, False, 0.5)
    assert g_low == {
        "enough_hard_negatives": False,
        "enough_holdouts": False,
        "specificity": False,
        "sensitivity": False,
        "counterfactual_reproduction": False,
        "lookahead_consistent": False,
        "independent_review": True,
        "beats_confound_baseline": False,
        "not_default_on": False,
    }
    # active_share=None: not_default_on is True; is_default_on is False.
    assert (
        inverse_claims.gates(pol, neg_eq, hold_eq, 0.6, True, False, True, None)["not_default_on"]
        is True
    )
    assert (
        inverse_claims.gates(pol, neg_eq, hold_eq, 0.6, True, False, True, None)[
            "independent_review"
        ]
        is False
    )
    g_inv_none = inverse_claims.gates(
        pol, neg_eq, hold_eq, 0.6, True, True, True, None, inverse=True
    )
    assert g_inv_none["is_default_on"] is False and "not_default_on" not in g_inv_none
    assert (
        inverse_claims.gates(pol, neg_eq, hold_eq, 0.6, True, True, True, 0.5, inverse=True)[
            "is_default_on"
        ]
        is True
    )
    assert (
        inverse_claims.gates(pol, neg_eq, hold_eq, 0.6, True, True, True, 0.49, inverse=True)[
            "is_default_on"
        ]
        is False
    )
    # Zero threshold with None rate/repro -> (None or 0.0) >= 0.0 is True (kills or 1.0!).
    pol_zero = SimpleNamespace(
        **{
            **pol.__dict__,
            "min_specificity": 0.5,
            "min_sensitivity": 0.5,
            "min_counterfactual_reproduction": 0.5,
        }
    )
    g_none_rates = inverse_claims.gates(
        pol_zero,
        SimpleNamespace(clusters=3, rate=None),
        SimpleNamespace(clusters=4, rate=None),
        None,
        True,
        True,
        True,
        0.1,
    )
    assert (
        not g_none_rates["specificity"]
        and not g_none_rates["sensitivity"]
        and not g_none_rates["counterfactual_reproduction"]
    )

    # check_scan: detector delegates; inverse rejects non-neuron, accepts Unauditable, rejects non-
    # default-on.
    seen_cd = []
    monkeypatch.setattr(evidence, "check_default_on", lambda *a: seen_cd.append(a))
    ident_n = SimpleNamespace(kind="mlp_neuron_pole", __str__=lambda s: "N1")
    ident_h = SimpleNamespace(kind="attn_head", __str__=lambda s: "H1")
    inverse_claims.check_scan(ident_n, [1.0], 2.0, "prov", False)
    assert seen_cd == [(ident_n, [1.0], 2.0, "prov")]
    with pytest.raises(click.UsageError, match=r"^--inverse is for neuron poles only$"):
        inverse_claims.check_scan(ident_h, [1.0], 2.0, "prov", True)
    seen_cd.clear()
    with pytest.raises(
        click.UsageError,
        match=r"is not default-on, so audit it as a detector, without --inverse$",
    ):
        inverse_claims.check_scan(ident_n, [1.0], 2.0, "prov", True)
    assert seen_cd == [(ident_n, [1.0], 2.0, "prov")]
    monkeypatch.setattr(
        evidence,
        "check_default_on",
        lambda *a: (_ for _ in ()).throw(evidence.Unauditable("x", None)),
    )
    inverse_claims.check_scan(ident_n, [1.0], 2.0, "prov", True)

    # inverse_preamble, count_line, review_counts.
    assert inverse_claims.inverse_preamble(SimpleNamespace()) == ""
    assert inverse_claims.inverse_preamble(SimpleNamespace(claim="detector")) == ""
    assert (
        inverse_claims.inverse_preamble(SimpleNamespace(claim="inverse"))
        == inverse_claims.INVERSE_PROPOSAL
    )
    assert (
        inverse_claims.count_line(SimpleNamespace(claim="detector"), 10, 4, 6)
        == "Write 10 probes: 4 hard negatives and 6 positive holdouts."
    )
    assert inverse_claims.count_line(SimpleNamespace(claim="inverse"), 10, 4, 6) == (
        inverse_claims.INVERSE_REVIEW
        + "Write 10 probes: 4 hard negatives that keep the pole on (expected_active true) "
        "and 6 positive holdouts that silence it (expected_active false)."
    )


def test_loop_bugs_scrub_fingerprint_report_and_file(monkeypatch):
    # scrub: secrets (key=value and raw), email, /Users and /home.
    raw = (
        "ghp_12345678901234567890 API_KEY=secret123 user@example.com "
        "/Users/alice/proj /home/bob/work"
    )
    assert loop_bugs.scrub(raw) == "<redacted> API_KEY=<redacted> <redacted> ~/proj ~/work"

    # program strips wrappers and keeps 2 words.
    assert loop_bugs.program("uv run --quiet python3 -m openinterpretability check --foo") == (
        "openinterpretability check"
    )

    # fingerprint: ignores blank lines, normalizes paths/hex/numbers, 12-char sha256.
    fp = loop_bugs.fingerprint("uv run oi audit", "\nline1\n  /tmp/a.py deadbee 42  \n\n")
    expected = hashlib.sha256(b"oi audit\n<path> <hex> <n>").hexdigest()[:12]
    assert fp == expected
    assert loop_bugs.fingerprint("oi", "   \n  ") == hashlib.sha256(b"oi\n").hexdigest()[:12]

    # Report.body (defaults + 40-line tail, exact full string) and Report.comment.
    err_lines = "\n".join(f"err-{i}" for i in range(45))
    rep = loop_bugs.Report(
        title="Bug /Users/alice", command="oi check /Users/alice", error=f"\n{err_lines}\n"
    )
    tail40 = "\n".join(f"err-{i}" for i in range(5, 45))
    expected_mark = loop_bugs.fingerprint(rep.command, rep.error)
    assert rep.body() == "\n".join(
        [
            "**Loop bug** An experiment loop met this problem and could not solve it.",
            "",
            "- Branch: `unknown`",
            "- Record: `none`",
            "",
            "Command:",
            "```text",
            "oi check ~",
            "```",
            "",
            "Error (last lines):",
            "```text",
            tail40,
            "```",
            "",
            f"<!-- {loop_bugs.MARKER}: {expected_mark} -->",
        ]
    )
    assert rep.comment() == "**Loop bug** Met again, on branch `unknown`, record `none`."
    rep2 = loop_bugs.Report(title="t", command="c", error="e", branch="b/1", record="wiki/r.json")
    assert rep2.comment() == "**Loop bug** Met again, on branch `b/1`, record `wiki/r.json`."
    assert "- Branch: `b/1`" in rep2.body() and "- Record: `wiki/r.json`" in rep2.body()

    # _gh subprocess args/kwargs.
    seen_sub = []
    monkeypatch.setattr(
        loop_bugs.subprocess,
        "run",
        lambda cmd, **kw: seen_sub.append((cmd, kw)) or SimpleNamespace(stdout="ok"),
    )
    assert loop_bugs._gh("issue", "list") == "ok"
    assert seen_sub == [
        (["gh", "issue", "list"], {"capture_output": True, "text": True, "check": True})
    ]

    # open_duplicate: exact _gh args and body marker check.
    seen_gh = []
    monkeypatch.setattr(
        loop_bugs,
        "_gh",
        lambda *a: (
            seen_gh.append(a)
            or json.dumps(
                [
                    {"number": 1, "body": "unrelated"},
                    {"number": 42, "body": f"<!-- {loop_bugs.MARKER}: abc123 -->"},
                ]
            )
        ),
    )
    assert loop_bugs.open_duplicate("abc123") == 42
    assert seen_gh == [
        (
            "issue",
            "list",
            "--state",
            "open",
            "--label",
            "loop-bug",
            "--search",
            '"loop-bug-fingerprint: abc123" in:body',
            "--json",
            "number,body",
            "--limit",
            "20",
        )
    ]

    # file: dry_run, duplicate comment, new issue with all labels.
    mark = loop_bugs.fingerprint(rep.command, rep.error)
    assert (
        loop_bugs.file(rep, dry_run=True)
        == f"would post (fingerprint {mark}):\nBug ~\n\n{rep.body()}"
    )

    seen_gh.clear()
    monkeypatch.setattr(loop_bugs, "open_duplicate", lambda m: 99)
    monkeypatch.setattr(loop_bugs, "_gh", lambda *a: seen_gh.append(a) or "")
    assert loop_bugs.file(rep) == f"commented on #99, the same bug (fingerprint {mark})"
    assert seen_gh == [("issue", "comment", "99", "--body", rep.comment())]

    seen_gh.clear()
    monkeypatch.setattr(loop_bugs, "open_duplicate", lambda m: None)
    monkeypatch.setattr(loop_bugs, "_gh", lambda *a: seen_gh.append(a) or " https://gh/1 \n")
    assert loop_bugs.file(rep) == f"filed https://gh/1 (fingerprint {mark})"
    assert seen_gh == [
        (
            "issue",
            "create",
            "--title",
            "Bug ~",
            "--body",
            rep.body(),
            "--label",
            "loop-bug",
            "--label",
            "area: pipeline",
            "--label",
            "priority: medium",
            "--label",
            "proposed",
        )
    ]


def test_errata_checks_all_functions(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    exp = wiki / "experiments"
    exp.mkdir(parents=True)
    epath = errata_checks.errata_path(wiki)
    sig_path = errata_checks.signature_path(epath)

    problems = []
    report = SimpleNamespace(add=lambda p, m: problems.append((p, m)))

    # Deleted errata file + orphan signature when file missing.
    sig_path.write_text("sig")
    errata_checks.check_errata(wiki, report, "origin/main", [("D", epath)], tmp_path / "s")
    assert problems == [
        (epath, "the errata file is append-only and must not be deleted"),
        (sig_path, "signature of an errata file that does not exist"),
    ]

    # Invalid errata parse error.
    problems.clear()
    epath.write_text("bad json\n")
    errata_checks.check_errata(wiki, report, None, [], tmp_path / "s")
    assert len(problems) == 1 and problems[0][1].startswith("invalid erratum: ")

    # _check_entries: sorted duplicate ids (unique id 'c' NOT reported) + missing record files.
    problems.clear()
    (exp / "ok.json").write_text("{}")
    e1 = SimpleNamespace(id="b", records=["ok.json", "miss1.json"])
    e2 = SimpleNamespace(id="a", records=[])
    e3 = SimpleNamespace(id="b", records=[])
    e4 = SimpleNamespace(id="a", records=[])
    e5 = SimpleNamespace(id="c", records=[])
    errata_checks._check_entries([e1, e2, e3, e4, e5], exp, report, epath)
    assert problems == [
        (epath, "erratum id 'a' is used more than once"),
        (epath, "erratum id 'b' is used more than once"),
        (epath, f"erratum b: no record miss1.json in {exp}"),
    ]

    # changed_file: non-D change vs D change vs base_ref vs git status.
    assert errata_checks.changed_file(epath, "origin/main", [("M", epath)]) is True
    assert errata_checks.changed_file(epath, "origin/main", [("M", sig_path)]) is True
    assert errata_checks.changed_file(epath, "origin/main", [("D", epath)]) is False
    seen_run = []
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: (
            seen_run.append((cmd, kw)) or SimpleNamespace(returncode=0, stdout=" M x\n")
        ),
    )
    assert errata_checks.changed_file(epath, None, []) is True
    assert seen_run[-1][0][:4] == ["git", "status", "--porcelain", "--"]
    assert set(seen_run[-1][0][4:]) == {str(epath), str(sig_path)}
    assert seen_run[-1][1] == {"capture_output": True, "text": True}
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout=" M x\n"),
    )
    assert errata_checks.changed_file(epath, None, []) is False
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="   "),
    )
    assert errata_checks.changed_file(epath, None, []) is False

    # _load: invalid returns None, valid returns parsed AuditRecord.
    bad = exp / "bad.json"
    bad.write_text("not json")
    assert errata_checks._load(bad) is None
    good = exp / "good.json"
    good.write_text('{"x":1}')
    monkeypatch.setattr(
        errata_checks.AuditRecord,
        "model_validate_json",
        classmethod(
            lambda cls, b: "REC" if b == b'{"x":1}' else (_ for _ in ()).throw(ValueError("bad"))
        ),
    )
    assert errata_checks._load(good) == "REC"

    # _check_new_errata: uncovered, apply_errata breaks on first error, cat-file missing commit.
    problems.clear()
    (exp / "r1.json").write_text("1")
    (exp / "r2.json").write_text("2")
    monkeypatch.setattr(
        errata_checks,
        "_load",
        lambda p: p.stem if p.stem in ("r1", "r2") else None,
    )
    monkeypatch.setattr(errata_checks, "record_ref", lambda r: f"ref:{r}")
    apply_calls = []

    def fake_apply(rec, ers):
        apply_calls.append((rec, ers[0].id))
        if ers[0].id == "e_bad":
            raise ValueError("nope")

    monkeypatch.setattr(errata_checks, "apply_errata", fake_apply)
    seen_cat = []
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: (
            seen_cat.append((cmd, kw))
            or SimpleNamespace(returncode=1 if "missing" in cmd[-1] else 0)
        ),
    )
    er_none = SimpleNamespace(id="e_none", fixed_in="abc", covers=lambda r: False)
    er_bad = SimpleNamespace(id="e_bad", fixed_in="missing", covers=lambda r: True)
    errata_checks._check_new_errata([er_none, er_bad], exp, report, epath)
    assert apply_calls == [("r1", "e_bad")]  # broke after first failing record!
    assert seen_cat == [
        (["git", "cat-file", "-e", "abc^{commit}"], {"capture_output": True}),
        (["git", "cat-file", "-e", "missing^{commit}"], {"capture_output": True}),
    ]
    assert problems == [
        (epath, "erratum e_none covers no record"),
        (epath, "erratum e_bad on ref:r1: nope"),
        (epath, "erratum e_bad: no commit missing in this clone"),
    ]

    # check_signature: unsigned, changed=True (at=None), changed=False (at=landing_time),
    # untrusted.
    problems.clear()
    sig_path.unlink()
    errata_checks.check_signature(epath, report, "SIGNERS", True)
    assert problems == [
        (
            epath,
            f"the errata file is unsigned; a maintainer runs `open-interpretability sign {epath}`",
        )
    ]
    sig_path.write_text("sig")
    seen_ver = []
    monkeypatch.setattr(errata_checks, "landing_times", lambda: {epath.resolve(): "T0"})
    monkeypatch.setattr(
        errata_checks, "verify_record", lambda p, s, at: seen_ver.append((p, s, at))
    )
    errata_checks.check_signature(epath, report, "SIGNERS", True)
    errata_checks.check_signature(epath, report, "SIGNERS", False)
    assert seen_ver == [(epath, "SIGNERS", None), (epath, "SIGNERS", "T0")]
    problems.clear()
    monkeypatch.setattr(
        errata_checks,
        "verify_record",
        lambda p, s, at: (_ for _ in ()).throw(errata_checks.SignatureError("bad sig")),
    )
    errata_checks.check_signature(epath, report, "SIGNERS", True, what="custom")
    assert problems == [(sig_path, "the custom's signature is not trusted: bad sig")]

    # Full check_errata: exact forwarding to all helpers + append-only violation & non-trigger
    # paths.
    problems.clear()
    epath.write_text("new\n")
    seen_ce = {"entries": [], "changed": [], "new": [], "allow": [], "sig": [], "show": []}
    monkeypatch.setattr(errata_checks, "parse_errata", lambda t: ["E1"] if t == "new\n" else [])
    monkeypatch.setattr(
        errata_checks,
        "_check_entries",
        lambda ers, rt, rep, p: seen_ce["entries"].append((ers, rt, rep, p)),
    )
    monkeypatch.setattr(
        errata_checks,
        "changed_file",
        lambda p, br, ch: seen_ce["changed"].append((p, br, ch)) or True,
    )
    monkeypatch.setattr(
        errata_checks,
        "_check_new_errata",
        lambda ers, rt, rep, p: seen_ce["new"].append((ers, rt, rep, p)),
    )
    monkeypatch.setattr(
        errata_checks,
        "allowed_signers_text",
        lambda a, b: seen_ce["allow"].append((a, b)) or "SIGNERS_TXT",
    )
    monkeypatch.setattr(
        errata_checks,
        "check_signature",
        lambda p, rep, s, ch: seen_ce["sig"].append((p, rep, s, ch)),
    )
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: (
            seen_ce["show"].append((cmd, kw)) or SimpleNamespace(returncode=0, stdout="old\n")
        ),
    )
    signers_p = tmp_path / "s"
    errata_checks.check_errata(wiki, report, "origin/main", [("M", epath)], signers_p)
    assert seen_ce["entries"] == [(["E1"], exp, report, epath)]
    assert seen_ce["changed"] == [(epath, "origin/main", [("M", epath)])]
    assert seen_ce["new"] == [(["E1"], exp, report, epath)]
    assert seen_ce["allow"] == [(signers_p, "origin/main")]
    assert seen_ce["sig"] == [(epath, report, "SIGNERS_TXT", True)]
    assert seen_ce["show"] == [
        (["git", "show", f"origin/main:{epath.as_posix()}"], {"capture_output": True, "text": True})
    ]
    assert problems == [
        (epath, "the errata file is append-only: add lines at the end, change none")
    ]

    # Non-zero git show returncode does not flag append-only; base_ref=None or changed=False skips
    # show & _check_new_errata.
    problems.clear()
    seen_ce["show"].clear()
    seen_ce["new"].clear()
    monkeypatch.setattr(
        errata_checks.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="old\n"),
    )
    errata_checks.check_errata(wiki, report, "origin/main", [("A", epath)], signers_p)
    assert problems == [] and len(seen_ce["new"]) == 1

    seen_ce["new"].clear()
    monkeypatch.setattr(errata_checks, "changed_file", lambda p, br, ch: False)
    errata_checks.check_errata(wiki, report, "origin/main", [], signers_p)
    assert seen_ce["new"] == []

    monkeypatch.setattr(errata_checks, "changed_file", lambda p, br, ch: True)
    errata_checks.check_errata(wiki, report, None, [("M", epath)], signers_p)
    assert seen_ce["new"] == []
