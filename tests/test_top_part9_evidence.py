"""Unit tests for openinterpretability.evidence (Part 9 Batch 2)."""

from __future__ import annotations

import json
import secrets
from types import SimpleNamespace

import click
import pytest
import torch

from openinterpretability import evidence as ev
from openinterpretability.core.analysis.confounds import PII_DETECTOR, PROGRAMMING_LANGUAGE
from openinterpretability.core.corpora import CorpusSample, CorpusSource
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
)
from openinterpretability.core.schemas import ActivatingExample, ExperimentProvenance, ReviewPolicy


def _ex(peak: float) -> ActivatingExample:
    return ActivatingExample(
        text="hello world",
        tokens=["hello", " world"],
        activations=[peak, 0.0],
        max_activation=peak,
        max_token_index=0,
    )


def test_evidence_texts_pick_identifier_load_texts_and_run_scan(tmp_path, monkeypatch, capsys):
    import openinterpretability.core.costs as costs_mod
    import openinterpretability.corpus as corpus_mod
    import openinterpretability.harness.dictionaries as dict_mod
    import openinterpretability.harness.features as feat_mod
    import openinterpretability.harness.heads as heads_mod
    import openinterpretability.harness.runtime.memory as mem_mod
    import openinterpretability.harness.scanning.annotations as ann_mod
    import openinterpretability.harness.scanning.scan as scan_mod
    import openinterpretability.harness.superpositions as sup_mod
    import openinterpretability.syntax as syntax_mod

    # _Texts.taggers(): passes labels to DocumentLabels and languages to syntax_taggers.
    dl_calls, st_calls = [], []
    orig_dl = ann_mod.DocumentLabels
    monkeypatch.setattr(
        ann_mod,
        "DocumentLabels",
        lambda name, labels: dl_calls.append((name, labels)) or orig_dl(name, labels),
    )
    monkeypatch.setattr(
        syntax_mod,
        "syntax_taggers",
        lambda langs: st_calls.append(list(langs)) or [],
    )
    t_obj = ev._Texts(
        texts=["x = 1"],
        name="c",
        sha256="a" * 64,
        source=None,
        sample=None,
        stride=None,
        labels={PROGRAMMING_LANGUAGE: ["Python"]},
    )
    t_obj.taggers()
    assert dl_calls == [(PROGRAMMING_LANGUAGE, ["Python"])]
    assert st_calls == [["Python"]]
    monkeypatch.undo()

    # pick_unit(): head/feature index mapping, randbits(32), spec.layers, load_spec(device),
    # mlp_width(layer), and non-None index preserved during random_pick.
    rb_calls, ls_calls, mw_calls = [], [], []
    monkeypatch.setattr(secrets, "randbits", lambda n: rb_calls.append(n) or 42)
    monkeypatch.setattr(
        dict_mod,
        "load_spec",
        lambda sp, lyr, dev=None: ls_calls.append((sp, lyr, dev)) or SimpleNamespace(n_features=8),
    )
    runner = SimpleNamespace(
        n_layers=4,
        n_heads=3,
        device="cpu",
        mlp_width=lambda lyr: mw_calls.append(lyr) or 16,
    )
    sup_id_calls = []
    monkeypatch.setattr(
        sup_mod,
        "superposition_identifier",
        lambda m, lyr, sup: sup_id_calls.append((m, lyr, sup)) or "SUP_IDENT",
    )
    req_sup = ev.ScanRequest(model_name="m/a", unit="superposition", layer=2, superposition="SUP_P")
    id_sup, seed_sup = ev.pick_unit(runner, req_sup, None)
    assert id_sup == "SUP_IDENT" and seed_sup is None
    assert sup_id_calls == [("m/a", 2, "SUP_P")]

    req_h = ev.ScanRequest(model_name="m/a", unit="head", layer=1, head=2)
    id_h, _ = ev.pick_unit(runner, req_h, None)
    assert isinstance(id_h, HeadIdentifier) and id_h.head_idx == 2

    req_f = ev.ScanRequest(model_name="m/a", unit="feature", layer=1, feature=5, dictionary="d1")
    id_f, _ = ev.pick_unit(runner, req_f, None)
    assert isinstance(id_f, FeatureIdentifier) and id_f.feature_idx == 5

    spec_f = SimpleNamespace(layers=[2, 3])
    req_rf = ev.ScanRequest(
        model_name="m/a", unit="feature", dictionary="d1", random_pick=True, seed=None
    )
    id_rf, seed_rf = ev.pick_unit(runner, req_rf, spec_f)
    assert rb_calls == [32] and seed_rf == 42
    assert id_rf.layer in (2, 3) and ls_calls[-1] == (spec_f, id_rf.layer, "cpu")

    req_rn = ev.ScanRequest(
        model_name="m/a", unit="neuron", layer=1, neuron=7, random_pick=True, seed=0
    )
    id_rn, _ = ev.pick_unit(runner, req_rn, None)
    assert id_rn.neuron_idx == 7 and mw_calls[-1] == 1

    # identifier(): default pole="positive" when pole=None.
    id_def = ev.identifier(ev.ScanRequest(model_name="m/a", unit="neuron"), 0, 1, None)
    assert isinstance(id_def, NeuronIdentifier) and id_def.pole == "positive"
    monkeypatch.undo()

    # load_texts(): stderr warnings, read_labels, sampling, and default stride.
    c_file = tmp_path / "corp.jsonl"
    c_file.write_text(json.dumps({"text": "hello", "lang": "en"}) + "\n")
    r_tok = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(n_positions=1024)),
        tokenizer=SimpleNamespace(encode=lambda t: t.split()),
    )
    rl_seen, ds_seen = [], []
    orig_rl = ev.read_labels
    monkeypatch.setattr(ev, "read_labels", lambda p: rl_seen.append(p) or orig_rl(p))
    monkeypatch.setattr(
        corpus_mod,
        "sample_indices",
        lambda _tok, _tx, _mt, _sd: ([0], "1/1"),
    )
    monkeypatch.setattr(
        scan_mod,
        "default_stride",
        lambda wt: ds_seen.append(wt) or (wt // 2 if wt else None),
    )
    lt1 = ev.load_texts(
        r_tok,
        ev.ScanRequest(model_name="m/a", corpus=c_file, max_tokens=10, window_tokens=16),
    )
    cap1 = capsys.readouterr()
    assert cap1.out == ""
    assert (
        f"warning: {c_file} has no {corpus_mod.source_path(c_file).name} describing these bytes, "
        "so nobody can rebuild this scan's corpus. "
        "Build corpora with `open-interpretability corpus`; "
        "for the registry's corpus, see the README.\n" in cap1.err
    )
    assert "Sampled 1/1\n" in cap1.err
    assert rl_seen == [c_file] and ds_seen == [16]
    assert lt1.sha256 is not None and lt1.sample == "1/1" and lt1.stride == 8
    assert lt1.labels == {"language": ["en"]}

    # Explicit stride stays set; corpus_source or corpus=None suppresses warnings.
    src_p = corpus_mod.source_path(c_file)
    src_p.write_text(json.dumps({"dataset": "d", "revision": "r", "files": "f"}) + "\n")
    monkeypatch.setattr(
        ev, "read_corpus", lambda p: (["hello"], "c", "a" * 64, "SRC_OBJ" if p else None)
    )
    lt2 = ev.load_texts(
        r_tok,
        ev.ScanRequest(model_name="m/a", corpus=c_file, window_tokens=16, stride=4),
    )
    assert capsys.readouterr().err == "" and lt2.source == "SRC_OBJ" and lt2.stride == 4
    cc_calls = []
    monkeypatch.setattr(ev, "check_context", lambda r, tx: cc_calls.append((r, tx)))
    ev.load_texts(r_tok, ev.ScanRequest(model_name="m/a", corpus=None))
    assert capsys.readouterr().err == "" and cc_calls == [(r_tok, ["hello"])]
    monkeypatch.undo()

    # run_scan(): all four unit kinds, windows, costs stage, and cache banners.
    stages, calls = [], []

    class FakeStage:
        def __init__(self, name):
            stages.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

    monkeypatch.setattr(costs_mod, "stage", FakeStage)
    monkeypatch.setattr(
        heads_mod,
        "scan_head",
        lambda r, tx, ident, **kw: calls.append(("head", kw)) or "SCAN_H",
    )
    monkeypatch.setattr(
        feat_mod,
        "scan_feature",
        lambda r, tx, ident, sp, **kw: calls.append(("feature", r, tx, ident, sp, kw)) or "SCAN_F",
    )
    monkeypatch.setattr(
        sup_mod,
        "scan_superposition",
        lambda r, tx, ident, sup, **kw: calls.append(("sup", r, tx, ident, sup, kw)) or "SCAN_S",
    )
    monkeypatch.setattr(
        scan_mod,
        "scan_neuron",
        lambda r, tx, lyr, idx, pole, **kw: calls.append(("neuron", pole, kw)) or "SCAN_N",
    )
    monkeypatch.setattr(ev, "_scan_batch_tokens", lambda _r: 2048)

    corp_w = ev._Texts(["t1"], "c", "a" * 64, None, None, 8, {})
    ev.run_scan(
        runner,
        ev.ScanRequest(model_name="m/a", unit="head", top_k=7, window_tokens=16),
        id_h,
        None,
        corp_w,
        None,
    )
    err_h = capsys.readouterr().err
    assert f"Scanning 1 snippets as 16-token windows every 8 tokens for {id_h}…\n" == err_h
    assert stages[-1] == "scan"
    assert calls[-1] == (
        "head",
        {"k": 7, "taggers": corp_w.taggers(), "window_tokens": 16, "stride": 8},
    )

    ev.run_scan(
        runner,
        ev.ScanRequest(model_name="m/a", unit="feature", top_k=9, window_tokens=16),
        id_f,
        "SPEC",
        corp_w,
        None,
    )
    assert calls[-1][:5] == ("feature", runner, ["t1"], id_f, "SPEC")
    assert calls[-1][5]["k"] == 9 and calls[-1][5]["window_tokens"] == 16
    assert calls[-1][5]["taggers"] is not None

    ev.run_scan(
        runner,
        ev.ScanRequest(
            model_name="m/a", unit="superposition", top_k=11, window_tokens=16, superposition="SUP"
        ),
        id_h,
        None,
        corp_w,
        None,
    )
    assert calls[-1][:5] == ("sup", runner, ["t1"], id_h, "SUP")
    assert calls[-1][5]["k"] == 11 and calls[-1][5]["window_tokens"] == 16
    assert calls[-1][5]["taggers"] is not None

    cache_rep = SimpleNamespace(last="L0.npz", replayed=True)
    cache_new = SimpleNamespace(last="L0.npz", replayed=False)
    cache_empty = SimpleNamespace(last=None, replayed=False)
    capsys.readouterr()
    ev.run_scan(
        runner,
        ev.ScanRequest(model_name="m/a", unit="neuron", top_k=5, window_tokens=None),
        id_def,
        None,
        ev._Texts(["t1"], "c", "a" * 64, None, None, None, {}),
        cache_rep,
    )
    err_n1 = capsys.readouterr().err
    assert f"Scanning 1 snippets for {id_def}…\n" in err_n1
    assert "Replayed layer 0's scan: L0.npz\n" in err_n1
    assert calls[-1] == (
        "neuron",
        "positive",
        {
            "k": 5,
            "cache": cache_rep,
            "taggers": corp_w.taggers(),
            "batch_tokens": 2048,
            "window_tokens": None,
            "stride": None,
        },
    )
    ev.run_scan(
        runner,
        ev.ScanRequest(model_name="m/a", unit="neuron", top_k=5),
        id_def,
        None,
        corp_w,
        cache_new,
    )
    assert "Cached layer 0's scan: L0.npz\n" in capsys.readouterr().err
    ev.run_scan(
        runner,
        ev.ScanRequest(model_name="m/a", unit="neuron", top_k=5),
        id_def,
        None,
        corp_w,
        cache_empty,
    )
    assert "layer 0's scan" not in capsys.readouterr().err
    monkeypatch.undo()

    # _scan_batch_tokens(): passes parameter dtype (not None) to memory.stream_batch_tokens.
    sbt_calls = []
    monkeypatch.setattr(mem_mod, "is_streamed", lambda _m: True)
    monkeypatch.setattr(mem_mod, "available_bytes", lambda: 10**9)
    monkeypatch.setattr(
        mem_mod,
        "stream_batch_tokens",
        lambda cfg, dt, have, cap: sbt_calls.append((cfg, dt, have, cap)) or 1024,
    )
    fake_runner_bt = SimpleNamespace(
        device="cpu",
        model=SimpleNamespace(
            config="CFG",
            parameters=lambda: iter([torch.zeros(1, dtype=torch.float16)]),
        ),
    )
    assert ev._scan_batch_tokens(fake_runner_bt) == 1024
    assert sbt_calls[0][1] == torch.float16


def test_evidence_scan_evidence_provenance_opposite_draw_dead_ceiling_default_on_context(
    monkeypatch,
):
    import openinterpretability.evidence_lenses as lenses_mod
    import openinterpretability.harness.hooks as hooks_mod
    import openinterpretability.harness.readouts.dead as dead_mod
    import openinterpretability.harness.runtime.environment as env_mod
    import openinterpretability.inverse_claims as inv_mod

    sens_mod = ev.sensitive

    ident_n = NeuronIdentifier(model_name="m/a", layer=1, neuron_idx=2, pole="negative")
    prov = ExperimentProvenance(
        corpus="c",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        dtype="float32",
        harness_version="0.6.4",
    )

    # scan_provenance(): windowed vs non-windowed, random vs chosen, PII_DETECTOR, syntax detector.
    from openinterpretability.core.schemas import RunEnvironment

    sens_args = []
    env_obj = RunEnvironment(
        model_revision="rev9",
        device="cpu",
        dtype="float32",
        torch_version="2.0",
        transformers_version="5.0",
        openinterp_version="0.6.4",
    )
    monkeypatch.setattr(env_mod, "run_environment", lambda _r: env_obj)
    monkeypatch.setattr(ev, "_scan_environment", lambda _r: env_obj)
    monkeypatch.setattr(
        sens_mod,
        "detector",
        lambda p: sens_args.append(p) or f"PII:{p}",
    )
    sample_obj = CorpusSample(
        seed=0, max_tokens=100, documents=1, corpus_documents=2, tokens=10, sha256="b" * 64
    )
    source_obj = CorpusSource(
        dataset="ds/1",
        revision="r1",
        files="a.parquet",
        text_column="text",
        documents=1,
        seed=0,
        max_chars=100,
        sha256="a" * 64,
    )
    corp_code = ev._Texts(
        ["x"], "c", "a" * 64, source_obj, sample_obj, 8, {PROGRAMMING_LANGUAGE: ["Python"]}
    )
    corp_plain = ev._Texts(["x"], "c", "a" * 64, None, None, 8, {})
    req_win = ev.ScanRequest(
        model_name="m/a",
        dtype="float32",
        random_pick=True,
        pole="negative",
        window_tokens=16,
        selection=None,
    )
    p_win = ev.scan_provenance("R", req_win, 99, corp_code, 20)
    assert p_win.model_revision == "rev9" and p_win.corpus_sha256 == "a" * 64
    assert p_win.snippet_tokens == 16 and p_win.snippet_stride == 8
    assert p_win.seed == 99 and p_win.pole_forced is True and p_win.selection == "random"
    assert p_win.corpus_sample == sample_obj and p_win.corpus_source == source_obj
    assert p_win.environment == env_obj
    assert sens_args[-1] == PII_DETECTOR
    assert "tree-sitter" in p_win.label_detector

    req_nowin = ev.ScanRequest(
        model_name="m/a",
        dtype="float32",
        random_pick=False,
        window_tokens=None,
        selection="attribution",
    )
    p_nowin = ev.scan_provenance("R", req_nowin, 99, corp_plain, 20)
    assert p_nowin.snippet_tokens is None and p_nowin.snippet_stride is None
    assert p_nowin.seed is None and p_nowin.selection == "attribution"
    assert "tree-sitter" not in p_nowin.label_detector and "XXXX" not in p_nowin.label_detector
    monkeypatch.undo()

    # scan_evidence(): forwards spec, scan_cache, seed, examples[0], provenance, inverse, scan,
    # runner, corpus, and populates all ScanEvidence profile/lens/provenance fields.
    import openinterpretability.core.schemas as schemas_mod
    import openinterpretability.harness.dictionaries as dict_mod

    se_calls = []
    hist_obj = hooks_mod.activation_histogram([0.0, 1.0, 2.0])
    fake_scan = SimpleNamespace(
        examples=[_ex(2.0), _ex(0.0)],
        values=[0.0, 1.0, 2.0],
        first_token_floor=True,
        weak_examples=[_ex(0.5)],
        confounds=None,
        correlated=[],
        profile=None,
        opposite=SimpleNamespace(pole="positive", examples=[_ex(1.5), _ex(0.0)], values=[0.0, 1.5]),
    )
    monkeypatch.setattr(
        dict_mod,
        "dictionary_spec",
        lambda d: se_calls.append(("dict_spec", d)) or "SPEC_OBJ",
    )
    monkeypatch.setattr(
        ev,
        "pick_unit",
        lambda r, req, sp: se_calls.append(("pick", r, req, sp)) or (ident_n, 77),
    )
    monkeypatch.setattr(ev, "load_texts", lambda *_a: corp_plain)
    monkeypatch.setattr(
        ev,
        "run_scan",
        lambda r, req, id_, sp, corp, sc: se_calls.append(("run_scan", sp, sc)) or fake_scan,
    )
    monkeypatch.setattr(
        ev,
        "scan_provenance",
        lambda r, req, seed, corp, n: se_calls.append(("prov", seed)) or prov,
    )
    monkeypatch.setattr(
        ev,
        "check_ceiling",
        lambda r, id_, peak: se_calls.append(("ceil", r, id_, peak)),
    )
    monkeypatch.setattr(
        inv_mod,
        "check_scan",
        lambda id_, vals, peak, pr, inv: se_calls.append(("inv", id_, vals, peak, pr, inv)),
    )
    monkeypatch.setattr(
        lenses_mod,
        "read_lenses",
        lambda r, req, id_, sp, corp, sc: (
            se_calls.append(("lenses", r, id_, sp, corp, sc)) or (None, None)
        ),
    )
    monkeypatch.setattr(
        lenses_mod,
        "read_manifold",
        lambda r, id_, sc: se_calls.append(("manifold", r, id_, sc)) or None,
    )
    fake_runner = SimpleNamespace(n_heads=4)
    ev_det = ev.scan_evidence(
        fake_runner, ev.ScanRequest(model_name="m/a", inverse=False), scan_cache="CACHE_OBJ"
    )
    assert ("run_scan", None, "CACHE_OBJ") in se_calls
    assert ("prov", 77) in se_calls
    assert ("ceil", fake_runner, ident_n, 2.0) in se_calls
    assert ("inv", ident_n, fake_scan.values, 2.0, prov, False) in se_calls
    assert ("lenses", fake_runner, ident_n, None, corp_plain, fake_scan) in se_calls
    assert ("manifold", fake_runner, ident_n, fake_scan) in se_calls
    assert ev_det.activation_histogram is not None
    assert ev_det.first_token_floor is True
    assert ev_det.weak_band_examples == fake_scan.weak_examples
    assert ev_det.model_n_heads is None
    assert ev_det.opposite_pole is not None and ev_det.opposite_pole.pole == "positive"
    assert ev_det.claim == "detector"

    ev_inv = ev.scan_evidence(
        fake_runner, ev.ScanRequest(model_name="m/a", inverse=True), scan_cache="CACHE_OBJ"
    )
    assert ev_inv.claim == "inverse"
    assert ("inv", ident_n, fake_scan.values, 2.0, prov, True) in se_calls

    # Check ScanEvidence kwargs for neuron, feature, and superposition units.
    captured_se_kw = []
    monkeypatch.setattr(
        schemas_mod, "ScanEvidence", lambda **kw: captured_se_kw.append(kw) or "EV_OBJ"
    )
    fake_scan.confounds = "CONF"
    fake_scan.correlated = ["CORR"]
    fake_scan.profile = "PROF"
    monkeypatch.setattr(
        lenses_mod,
        "read_lenses",
        lambda r, req, id_, sp, corp, sc: (
            se_calls.append(("lenses_kw", r, id_, sp, corp, sc)) or ("LENS", "ATTR")
        ),
    )
    monkeypatch.setattr(lenses_mod, "read_manifold", lambda *_a: "MANIFOLD")
    ev.scan_evidence(fake_runner, ev.ScanRequest(model_name="m/a", unit="neuron"), scan_cache="C")
    assert captured_se_kw[-1]["provenance"] == prov
    assert captured_se_kw[-1]["confounds"] == "CONF"
    assert captured_se_kw[-1]["correlated_neurons"] == ["CORR"]
    assert captured_se_kw[-1]["vocabulary_lens"] == "LENS"
    assert captured_se_kw[-1]["input_attribution"] == "ATTR"
    assert captured_se_kw[-1]["head_profile"] is None
    assert captured_se_kw[-1]["dictionary_profile"] is None
    assert captured_se_kw[-1]["superposition_profile"] is None
    assert captured_se_kw[-1]["manifold"] == "MANIFOLD"
    assert captured_se_kw[-1]["activation_histogram"] == hist_obj

    se_calls.clear()
    req_feat = ev.ScanRequest(model_name="m/a", unit="feature", dictionary="DICT_1")
    ev.scan_evidence(fake_runner, req_feat, scan_cache="C")
    assert ("dict_spec", "DICT_1") in se_calls
    assert ("pick", fake_runner, req_feat, "SPEC_OBJ") in se_calls
    assert ("run_scan", "SPEC_OBJ", "C") in se_calls
    assert ("lenses_kw", fake_runner, ident_n, "SPEC_OBJ", corp_plain, fake_scan) in se_calls
    assert captured_se_kw[-1]["dictionary_profile"] == "PROF"
    assert captured_se_kw[-1]["head_profile"] is None
    assert captured_se_kw[-1]["superposition_profile"] is None

    se_calls.clear()
    req_sup_ev = ev.ScanRequest(model_name="m/a", unit="superposition")
    ev.scan_evidence(fake_runner, req_sup_ev, scan_cache="C")
    assert not any(c[0] == "dict_spec" for c in se_calls)
    assert captured_se_kw[-1]["superposition_profile"] == "PROF"
    assert captured_se_kw[-1]["dictionary_profile"] is None
    assert captured_se_kw[-1]["head_profile"] is None
    monkeypatch.undo()

    # opposite_pole(): None, empty examples, max_activation == 0, 0 < max_activation <= 1 (0.5).
    assert ev.opposite_pole(SimpleNamespace(opposite=None)) is None
    assert ev.opposite_pole(SimpleNamespace(opposite=SimpleNamespace(examples=[]))) is None
    assert ev.opposite_pole(SimpleNamespace(opposite=SimpleNamespace(examples=[_ex(0.0)]))) is None
    opp = ev.opposite_pole(
        SimpleNamespace(
            opposite=SimpleNamespace(
                pole="positive", examples=[_ex(0.5), _ex(0.0)], values=[0.0, 0.5]
            )
        )
    )
    assert opp is not None and opp.pole == "positive" and len(opp.top_examples) == 2
    assert opp.activation_histogram is not None

    # draw(): rounds active_share to exact 6 decimals (not 7/None).
    d_obj = ev.draw(ident_n, "default_on", 1 / 3, prov)
    assert d_obj.active_share == round(1 / 3, 6)

    # dead_unit(): sets dead_bound field on stop draw.
    monkeypatch.setattr(
        dead_mod,
        "prove_dead",
        lambda _r, _id: SimpleNamespace(proven=True, bound=-0.5, reason="bias"),
    )
    du = ev.dead_unit("R", ident_n, prov)
    assert du.draw.proven_dead is True and du.draw.dead_bound == -0.5

    # check_ceiling(): peak == ceiling allowed (kills > -> >=); peak > ceiling exact message.
    monkeypatch.setattr(dead_mod, "negative_pole_ceiling", lambda _r, _l: 0.2)
    ev.check_ceiling("R", ident_n, 0.2)
    with pytest.raises(ev.ScanCorrupt) as e_ceil:
        ev.check_ceiling("R", ident_n, 0.25)
    assert e_ceil.value.message.endswith("it ran on a GPU.")
    monkeypatch.undo()

    # check_default_on(): threshold * scale (scale=2.0), exact boundary share == max_active_share,
    # exact message, and draw(ident, "default_on", share, provenance).
    policy = ReviewPolicy()
    scale = 2.0
    thresh = policy.activation_threshold * scale
    vals_below = [thresh - 0.01] * 10
    ev.check_default_on(ident_n, vals_below, scale, prov)
    # Build values whose share >= max_active_share exactly (with scale=2.0 so * vs / differs).
    n_tot = 100
    n_hi = round(policy.max_active_share * n_tot)
    vals_eq = [thresh + 0.05] * n_hi + [0.0] * (n_tot - n_hi)
    with pytest.raises(ev.Unauditable) as e_do:
        ev.check_default_on(ident_n, vals_eq, scale, prov)
    assert (
        "hard negative can stay inactive and it can't be audited as a detector "
        "(docs/PROTOCOL.md §1)." in e_do.value.message
    )
    assert e_do.value.draw is not None
    assert e_do.value.draw.identifier == ident_n
    assert e_do.value.draw.outcome == "default_on"
    assert e_do.value.draw.active_share is not None
    assert e_do.value.draw.provenance == prov

    # check_context(): missing config, n_positions vs max_position_embeddings, None tokenizer,
    # empty texts, and odd limit // 2 (not / 2 or // 3).
    ev.check_context(SimpleNamespace(model=SimpleNamespace(), tokenizer=None), ["a"])
    ev.check_context(
        SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace()),
            tokenizer=SimpleNamespace(encode=lambda _t: [1, 2]),
        ),
        ["a"],
    )
    ev.check_context(
        SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(n_positions=5)), tokenizer=None
        ),
        ["a"],
    )
    ev.check_context(
        SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(n_positions=1)),
            tokenizer=SimpleNamespace(encode=lambda _t: [1, 2]),
        ),
        [],
    )
    r_np = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(n_positions=7)),
        tokenizer=SimpleNamespace(encode=lambda _t: list(range(8))),
    )
    with pytest.raises(click.UsageError) as e_ctx1:
        ev.check_context(r_np, ["long"])
    assert e_ctx1.value.message.endswith("scan windows instead, e.g. --window-tokens 3.")

    r_mpe = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=7)),
        tokenizer=SimpleNamespace(encode=lambda _t: list(range(8))),
    )
    with pytest.raises(click.UsageError) as e_ctx2:
        ev.check_context(r_mpe, ["long"])
    assert e_ctx2.value.message.endswith("scan windows instead, e.g. --window-tokens 3.")
