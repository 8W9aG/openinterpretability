"""Fast mutation-killing tests for top-level modules (part 3, wave 2)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import click
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from click.testing import CliRunner

from openinterpretability import circuit_ids
from openinterpretability.benchmarks import neuronpedia_review
from openinterpretability.cli import cli
from openinterpretability.cli.archive import cli_errata
from openinterpretability.corpora import corpus_cache
from openinterpretability.crossmodel import embedding_space
from openinterpretability.planning import verify_odds
from openinterpretability.scans import prior_art


def test_verify_odds_from_states_accumulates_multiple_units():
    states = {
        "m/L1/H2": SimpleNamespace(history=[("NEEDS_REVISION", 0.9)]),
        "m/L2/H3": SimpleNamespace(history=[("REJECTED", 0.2)]),
    }
    odds = verify_odds.VerifyOdds.from_states(states)
    assert odds.attempts[("head", "first")] == 2


def test_embedding_space_save_formatting_and_precision(tmp_path):
    space = {
        "mean": torch.tensor([[0.123456789, 1.23456789]]),
        "w": torch.tensor([[[0.987654321, 0.111111111]]]),
        "cloud": torch.tensor([[[0.12345, 0.67891, -0.55555]]]),
    }
    out = tmp_path / "nested" / "sp.json"
    embedding_space.save(space, out, "org/m", {"seed": 7})
    raw = out.read_text()
    assert raw.endswith("\n")
    # Compact separators=(",", ":") -> no ": " or ", ".
    assert ": " not in raw and ", " not in raw
    data = json.loads(raw)
    assert data == {
        "model": "org/m",
        "seed": 7,
        "layers": 1,
        "mean": [[0.123457, 1.23457]],
        "w": [[[0.987654, 0.111111]]],
        "cloud": [[[0.123, 0.679, -0.556]]],
    }
    # Second save to existing directory exercises exist_ok=True.
    embedding_space.save(space, out, "org/m", {"seed": 8})
    loaded = embedding_space.load(out)
    assert torch.allclose(loaded["mean"], torch.tensor([[0.123457, 1.23457]]))


def test_cli_errata_edit_rule_resolve_draft_and_command(tmp_path, monkeypatch):
    from openinterpretability.builder.archive import wiki as wiki_mod
    from openinterpretability.core import errata as errata_mod

    # _edit: partition on FIRST '=' only; bad parameter sets param_hint="--edit".
    assert cli_errata._edit("a.b=x=y") == {"path": "a.b", "value": "x=y"}
    assert cli_errata._edit("a.b=123") == {"path": "a.b", "value": 123}
    with pytest.raises(click.BadParameter) as exc_info:
        cli_errata._edit("noequals")
    assert exc_info.value.param_hint == "--edit"
    assert exc_info.value.message == "'noequals' is not PATH=VALUE"

    # _rule: tuples become lists, None and [] are dropped, empty -> None.
    assert cli_errata._rule(models=(), kinds=None) is None
    assert cli_errata._rule(models=("m1",), kinds=(), flag=None, since="2026") == {
        "models": ["m1"],
        "since": "2026",
    }

    # resolve_commit: exact git command and kwargs.
    seen_run = []
    monkeypatch.setattr(
        cli_errata.subprocess,
        "run",
        lambda cmd, **kw: (
            seen_run.append((cmd, kw)) or SimpleNamespace(returncode=0, stdout="deadbeef\n")
        ),
    )
    assert cli_errata.resolve_commit("HEAD") == "deadbeef"
    assert seen_run == [
        (
            ["git", "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            {"capture_output": True, "text": True},
        )
    ]
    monkeypatch.setattr(
        cli_errata.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout=""),
    )
    assert cli_errata.resolve_commit("badref") is None

    # draft_erratum: every error message checked verbatim.
    base_fields = {
        "id": "err-1",
        "date": "2026-01-01",
        "title": "T",
        "bug": "B",
        "fixed_in": "HEAD",
        "edits": [],
        "set_aside": True,
        "records": [],
        "rule": {"models": ["m"]},
    }
    with pytest.raises(click.ClickException, match=r"^--fixed-in HEAD is not a commit here$"):
        cli_errata.draft_erratum(tmp_path, base_fields, resolve=lambda r: None)

    monkeypatch.setattr(errata_mod, "load_errata", lambda w: [SimpleNamespace(id="dup")])
    monkeypatch.setattr(wiki_mod, "load_archive_paths", lambda w: [])
    monkeypatch.setattr(errata_mod, "record_ref", lambda r: r.ref)

    fake_erratum = SimpleNamespace(
        id="err-1",
        records=[],
        covers=lambda r: False,
        model_dump_json=lambda exclude_defaults=False: '{"id":"err-1"}',
    )
    monkeypatch.setattr(
        errata_mod.Erratum,
        "model_validate_json",
        classmethod(lambda cls, s: fake_erratum),
    )
    with pytest.raises(click.ClickException, match=r"^the erratum covers no record$"):
        cli_errata.draft_erratum(tmp_path, base_fields, resolve=lambda r: "a" * 40)

    # Duplicate erratum id and multiple missing listed records raise exact messages.
    dup_erratum = SimpleNamespace(id="dup", records=[], covers=lambda r: True)
    monkeypatch.setattr(
        errata_mod.Erratum,
        "model_validate_json",
        classmethod(lambda cls, s: dup_erratum),
    )
    with pytest.raises(
        click.ClickException, match=r"^erratum id 'dup' is already in the errata file$"
    ):
        cli_errata.draft_erratum(tmp_path, base_fields, resolve=lambda r: "a" * 40)

    miss_erratum = SimpleNamespace(
        id="err-2", records=["m1.json", "m2.json"], covers=lambda r: True
    )
    monkeypatch.setattr(
        errata_mod.Erratum,
        "model_validate_json",
        classmethod(lambda cls, s: miss_erratum),
    )
    with pytest.raises(
        click.ClickException, match=r"^listed records not in the archive: m1\.json, m2\.json$"
    ):
        cli_errata.draft_erratum(tmp_path, base_fields, resolve=lambda r: "a" * 40)

    monkeypatch.setattr(
        errata_mod.Erratum,
        "model_validate_json",
        classmethod(lambda cls, s: fake_erratum),
    )

    # apply_errata error propagates exact "{ref}: {exc}".
    rec = SimpleNamespace(
        ref="m/L0/N1/r1.json",
        verdict=SimpleNamespace(status="VERIFIED", timestamp=datetime(2026, 1, 2, tzinfo=UTC)),
    )
    monkeypatch.setattr(wiki_mod, "load_archive_paths", lambda w: [(Path("p"), rec)])
    fake_erratum.covers = lambda r: True
    monkeypatch.setattr(
        errata_mod,
        "apply_errata",
        lambda r, ers: (_ for _ in ()).throw(ValueError("bad edit")),
    )
    with pytest.raises(click.ClickException, match=r"^m/L0/N1/r1\.json: bad edit$"):
        cli_errata.draft_erratum(tmp_path, base_fields, resolve=lambda r: "a" * 40)

    # CLI draft with --write appends line and echoes guidance.
    monkeypatch.setattr(errata_mod, "apply_errata", lambda r, ers: r)
    monkeypatch.setattr(
        cli_errata,
        "draft_erratum",
        lambda w, f: (fake_erratum, [("m/L0/N1/r1.json", rec)]),
    )
    ep = errata_mod.errata_path(tmp_path)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text('{"id":"old"}\n')
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "erratum",
            "draft",
            "--wiki-dir",
            str(tmp_path),
            "--id",
            "err-1",
            "--title",
            "T",
            "--bug",
            "B",
            "--fixed-in",
            "HEAD",
            "--set-aside",
            "--write",
        ],
    )
    assert res.exit_code == 0, res.output
    assert ep.read_text() == '{"id":"old"}\n{"id":"err-1"}\n'
    assert f"Appended to {ep}. Read the list, then: open-interpretability sign {ep}" in res.output


def test_prior_art_enabled_entry_aligned_and_format(monkeypatch):
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError
    from openinterpretability.crossmodel import crossref
    from openinterpretability.harness import crossref as h_crossref
    from openinterpretability.harness import dictionaries as dict_mod

    # enabled: every falsy value (case-insensitive) and truthy default.
    monkeypatch.delenv(prior_art.ENV, raising=False)
    assert prior_art.enabled() is True
    for off in ("", "0", "off", "OFF", "false", "False"):
        monkeypatch.setenv(prior_art.ENV, off)
        assert prior_art.enabled() is False
    monkeypatch.setenv(prior_art.ENV, "1")
    assert prior_art.enabled() is True

    # _entry: url None -> None; fetch None/empty -> None; machine_explanation preferred; fallback to
    # first.
    monkeypatch.setattr(
        crossref, "latent_url", lambda d, la, fi: None if fi == 0 else f"https://u/{fi}"
    )
    assert prior_art._entry(lambda *a: [], "d", 1, 0, "self", None) is None
    assert prior_art._entry(lambda *a: None, "d", 1, 1, "self", None) is None
    ex_human = SimpleNamespace(description="human desc", explainer="human")
    ex_mach = SimpleNamespace(description="mach desc", explainer="gpt-4o")
    monkeypatch.setattr(
        crossref, "machine_explanation", lambda xs: ex_mach if ex_mach in xs else None
    )
    seen_fetch = []

    def spy_fetch(d, la, fi):
        seen_fetch.append((d, la, fi))
        return [ex_human, ex_mach]

    e1 = prior_art._entry(spy_fetch, "d", 1, 2, "writes", 0.75)
    assert seen_fetch == [("d", 1, 2)]
    assert e1.description == "mach desc" and e1.explainer == "gpt-4o" and e1.url == "https://u/2"
    e2 = prior_art._entry(lambda *a: [ex_human], "d", 1, 3, "self", None)
    assert e2.description == "human desc" and e2.explainer == "human"

    # _aligned: checks exact layer arg to neuronpedia_source, filters |cos| > chance (only 2 above +
    # 1 equal), top TOP.
    ident = SimpleNamespace(
        kind="mlp_neuron_pole",
        model_name="m/1",
        layer=2,
        neuron_idx=5,
        pole="positive",
        slug="m--1/L2/N5+",
    )
    monkeypatch.setattr(
        crossref, "dictionaries_for", lambda m, la: ["unhosted", "d_known", "d_live"]
    )
    seen_ns = []
    monkeypatch.setattr(
        dict_mod,
        "DICTIONARIES",
        {
            "unhosted": SimpleNamespace(neuronpedia_source=lambda la: seen_ns.append(la) or None),
            "d_known": SimpleNamespace(neuronpedia_source=lambda la: seen_ns.append(la) or "src1"),
            "d_live": SimpleNamespace(neuronpedia_source=lambda la: seen_ns.append(la) or "src2"),
        },
    )
    known_row = SimpleNamespace(
        dictionary="d_known",
        writes=SimpleNamespace(
            chance=0.2,
            matches=[
                SimpleNamespace(feature_idx=1, cosine=0.2),  # equal to chance -> excluded!
                SimpleNamespace(feature_idx=2, cosine=-0.9),
                SimpleNamespace(feature_idx=3, cosine=0.5),
            ],
        ),
        reads=None,
    )
    monkeypatch.setattr(
        prior_art,
        "_align",
        lambda r, name, idt: {"writes": ([(10, 0.4), (12, -0.7), (11, 0.6), (13, 0.8)], 0.1)},
    )
    aligned = list(prior_art._aligned(ident, "RUN", {"m--1/L2/N5+": [known_row]}))
    assert seen_ns == [2, 2, 2]
    assert aligned == [
        ("d_known", "writes", [(2, -0.9), (3, 0.5)]),
        ("d_live", "writes", [(13, 0.8), (12, -0.7), (11, 0.6)]),
    ]
    # rows=None loads rows through crossref.load_rows().
    monkeypatch.setattr(crossref, "load_rows", lambda: {"m--1/L2/N5+": [known_row]})
    assert len(list(prior_art._aligned(ident, "RUN", None))) == 2

    # _align: happy path (with & without reads) and exception handling.
    monkeypatch.undo()
    monkeypatch.setattr(dict_mod, "dictionary_spec", lambda name: f"spec:{name}")
    w_res = SimpleNamespace(matches=[SimpleNamespace(feature_idx=7, cosine=0.6)], chance=0.1)
    r_res = SimpleNamespace(matches=[SimpleNamespace(feature_idx=8, cosine=-0.4)], chance=0.1)
    monkeypatch.setattr(
        h_crossref,
        "align_layer",
        lambda r, spec, la, units: {(5, "positive"): (w_res, r_res)},
    )
    assert prior_art._align("RUN", "d1", ident) == {
        "writes": ([(7, 0.6)], 0.1),
        "reads": ([(8, -0.4)], 0.1),
    }
    monkeypatch.setattr(
        h_crossref,
        "align_layer",
        lambda *a: (_ for _ in ()).throw(ArchitectureNotSupportedError("no")),
    )
    assert prior_art._align("RUN", "d1", ident) == {}

    # find_prior_art: disabled -> None; head -> None; dict feature -> [entry]; neuron -> aligned
    # entries.
    sub_head = SimpleNamespace(identifier=SimpleNamespace(kind="attn_head"))
    assert prior_art.find_prior_art(sub_head, "RUN") is None
    sub_df = SimpleNamespace(
        identifier=SimpleNamespace(
            kind="dictionary_feature", dictionary="d", layer=1, feature_idx=2
        )
    )
    monkeypatch.setattr(prior_art, "_entry", lambda *a: e2)
    assert prior_art.find_prior_art(sub_df, "RUN", fetch=lambda *a: []) == [e2]
    monkeypatch.setattr(prior_art, "_entry", lambda *a: None)
    assert prior_art.find_prior_art(sub_df, "RUN", fetch=lambda *a: []) == []
    # Neuron pole forwards ident.layer to _entry.
    seen_ent = []
    monkeypatch.setattr(prior_art, "_aligned", lambda i, r, rows: [("d1", "writes", [(9, 0.8)])])
    monkeypatch.setattr(
        prior_art,
        "_entry",
        lambda f, d, la, fi, side, cos: seen_ent.append((d, la, fi, side, cos)) or e1,
    )
    assert prior_art.find_prior_art(
        SimpleNamespace(identifier=ident), "RUN", fetch=lambda *a: []
    ) == [e1]
    assert seen_ent == [("d1", 2, 9, "writes", 0.8)]

    # format_for_reviewer: empty -> ""; self + aligned exact formatted block.
    assert prior_art.format_for_reviewer(None) == ""
    assert prior_art.format_for_reviewer([]) == ""
    formatted = prior_art.format_for_reviewer([e2, e1])
    expected_lines = "\n".join(
        [
            f"- this latent itself: human desc [{e2.source}, human]",
            (
                f"- d latent 2, which writes along this pole (cosine +0.75): "
                f"mach desc [{e1.source}, gpt-4o]"
            ),
        ]
    )
    assert formatted == (
        "Prior art: published explanations of this unit or of latents aligned with it. They "
        "are other people's claims, not measurements, and the proposer did not see them. "
        "Where one disagrees with the hypothesis, write probes that tell them apart.\n"
        + prior_art.fence(expected_lines)
        + "\n"
    )


def test_corpus_cache_all_methods(tmp_path, monkeypatch):
    # __init__ reads SIZE_ENV default and multiplies by 1e9.
    monkeypatch.setenv(corpus_cache.SIZE_ENV, "2.5")
    c_env = corpus_cache.ParquetCache(tmp_path / "env")
    assert c_env.max_bytes == int(2.5 * 1e9)
    monkeypatch.delenv(corpus_cache.SIZE_ENV, raising=False)
    assert corpus_cache.ParquetCache(tmp_path / "def").max_bytes == int(
        corpus_cache.DEFAULT_GB * 1e9
    )

    # default(): None when cache_root returns None, ParquetCache(root) otherwise.
    seen_cr = []
    monkeypatch.setattr(
        corpus_cache, "cache_root", lambda env, sub: seen_cr.append((env, sub)) or None
    )
    assert corpus_cache.ParquetCache.default() is None
    assert seen_cr == [(corpus_cache.ENV, "corpora")]
    monkeypatch.setattr(corpus_cache, "cache_root", lambda env, sub: tmp_path / "cdir")
    c_def = corpus_cache.ParquetCache.default()
    assert c_def is not None and c_def.root == tmp_path / "cdir"

    # _key separates parts with NUL byte.
    assert corpus_cache._key("a", "b") == hashlib.sha256(b"a\0b").hexdigest()
    assert corpus_cache._key("a", "b") != corpus_cache._key("ab")

    # row_groups: miss calls _remote_row_groups + stores; hit returns cached + calls os.utime.
    cache = corpus_cache.ParquetCache(tmp_path / "cache", max_bytes=10_000)
    remote_calls = []
    monkeypatch.setattr(
        corpus_cache,
        "_remote_row_groups",
        lambda fs, p: remote_calls.append((fs, p)) or 7,
    )
    assert cache.row_groups("FS", "ds@a/f.parquet") == 7
    assert remote_calls == [("FS", "ds@a/f.parquet")]
    utime_calls = []
    real_utime = os.utime
    monkeypatch.setattr(
        os, "utime", lambda p, *a, **kw: utime_calls.append(p) or real_utime(p, *a, **kw)
    )
    assert cache.row_groups("FS", "ds@a/f.parquet") == 7
    assert len(remote_calls) == 1 and len(utime_calls) == 1
    # Corrupt .groups file (ValueError) falls back to _remote_row_groups.
    (cache.root / f"{corpus_cache._key('ds@a/corrupt.parquet')}.groups").write_text("not-an-int")
    assert cache.row_groups("FS", "ds@a/corrupt.parquet") == 7
    assert remote_calls[-1] == ("FS", "ds@a/corrupt.parquet")

    # read: distinct paths do not collide; writes zstd parquet + hit reads table + calls os.utime.
    tbl = pa.table({"text": ["hello", "world"]})
    tbl2 = pa.table({"text": ["other"]})
    monkeypatch.setattr(
        corpus_cache,
        "_remote_read",
        lambda fs, p, g, cols: tbl if p == "ds@a/f.parquet" else tbl2,
    )
    seen_write_kw = []
    real_wt = pq.write_table

    def spy_wt(t, where, **kw):
        seen_write_kw.append((Path(where).name, kw))
        return real_wt(t, where, **kw)

    monkeypatch.setattr(pq, "write_table", spy_wt)
    got1 = cache.read("FS", "ds@a/f.parquet", 0, ["text"])
    assert got1.equals(tbl)
    assert cache.read("FS", "ds@a/other.parquet", 0, ["text"]).equals(tbl2)
    assert seen_write_kw[0][0].endswith(".tmp") and seen_write_kw[0][1] == {"compression": "zstd"}
    utime_calls.clear()
    got2 = cache.read("FS", "ds@a/f.parquet", 0, ["text"])
    assert got2.equals(tbl) and len(utime_calls) == 1

    # entries & size suppress OSError when a file vanishes mid-loop.
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    f1, f2, f3, f4 = ev_dir / "f1", ev_dir / "f2", ev_dir / "f3", ev_dir / "f4"
    for f, ch in ((f1, b"a"), (f2, b"b"), (f3, b"c"), (f4, b"d")):
        f.write_bytes(ch * 10)
    real_utime(f1, (100, 100))
    real_utime(f2, (200, 200))
    real_utime(f3, (300, 300))
    real_utime(f4, (400, 400))
    ev_cache = corpus_cache.ParquetCache(ev_dir, max_bytes=20)
    assert ev_cache.entries() == [f1, f2, f3, f4]
    assert ev_cache.size() == 40
    assert ev_cache.size([f1, f2, ev_dir / "gone"]) == 20
    real_stat = Path.stat
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: (
            (_ for _ in ()).throw(OSError("vanished")) if self == f4 else real_stat(self, *a, **kw)
        ),
    )
    assert ev_cache.entries() == [f1, f2, f3]
    monkeypatch.setattr(Path, "stat", real_stat)

    # evict: 4 files (40 bytes, cap 20) with keep=f1 deletes f2 AND f3 (kills total = ... &
    # size(None)),
    # tolerates missing file (missing_ok=True), and passes explicit entries/[path] to self.size.
    seen_size_args = []
    real_size = corpus_cache.ParquetCache.size

    def spy_size(self, entries=None):
        seen_size_args.append(entries)
        return real_size(self, entries)

    monkeypatch.setattr(corpus_cache.ParquetCache, "size", spy_size)
    missing = ev_dir / "vanished"
    monkeypatch.setattr(ev_cache, "entries", lambda: [missing, f1, f2, f3, f4])
    ev_cache.evict(keep=f1)
    assert f1.exists() and not f2.exists() and not f3.exists() and f4.exists()
    assert seen_size_args[0] == [missing, f1, f2, f3, f4]
    assert [f2] in seen_size_args and [f3] in seen_size_args
    monkeypatch.setattr(corpus_cache.ParquetCache, "size", real_size)

    # clear tolerates missing files (missing_ok=True).
    monkeypatch.setattr(ev_cache, "entries", lambda: [missing, f1, f4])
    assert ev_cache.clear() == 3
    assert not f1.exists() and not f4.exists()

    # _store creates nested parents, passes 4 to token_hex, and calls evict(keep=entry).
    # It also cleans up the temporary file on write errors.
    nested_cache = corpus_cache.ParquetCache(tmp_path / "deep" / "sub" / "cache", max_bytes=100)
    seen_hex, seen_evict = [], []
    monkeypatch.setattr(
        corpus_cache.secrets, "token_hex", lambda n: seen_hex.append(n) or "abcd1234"
    )
    monkeypatch.setattr(nested_cache, "evict", lambda keep=None: seen_evict.append(keep))
    e_ok = nested_cache.root / "ok.groups"
    nested_cache._store(e_ok, lambda tmp: tmp.write_text("5"))
    assert e_ok.read_text() == "5"
    assert seen_hex == [4]
    assert seen_evict == [e_ok]

    entry = ev_dir / "broken.groups"
    ev_cache._store(
        entry, lambda tmp: (tmp.write_text("x"), (_ for _ in ()).throw(OSError("fail")))
    )
    assert list(ev_dir.glob("*.tmp")) == []

    # Module-level row_groups: pinned uses cache; unpinned forwards exact (fs, path) to
    # _remote_row_groups.
    pinned = f"datasets/org/ds@{'a' * 40}/data.parquet"
    monkeypatch.setattr(corpus_cache.ParquetCache, "default", classmethod(lambda cls: cache))
    seen_cg, seen_rg = [], []
    monkeypatch.setattr(cache, "row_groups", lambda fs, p: seen_cg.append((fs, p)) or 99)
    assert corpus_cache.row_groups("FS", pinned) == 99
    assert seen_cg == [("FS", pinned)]
    monkeypatch.setattr(
        corpus_cache,
        "_remote_row_groups",
        lambda fs, p: seen_rg.append((fs, p)) or 12,
    )
    assert corpus_cache.row_groups("FS", "datasets/org/ds/data.parquet") == 12
    assert seen_rg == [("FS", "datasets/org/ds/data.parquet")]


def test_circuit_ids_clusters_match_update_load_and_append(tmp_path, monkeypatch):
    from openinterpretability.builder.registry import circuits as b_circuits

    # jaccard: empty sets -> 1.0, partial overlap exact ratio.
    assert circuit_ids.jaccard(frozenset(), frozenset()) == 1.0
    assert circuit_ids.jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)

    # clusters: filters hubs, averages weights (with 1e-6 zero fallback), sums parallel edges,
    # filters < MIN_SIZE, sorts.
    def mk_edge(a, b, weights):
        return SimpleNamespace(
            source=SimpleNamespace(href=a),
            target=SimpleNamespace(href=b),
            readings=[SimpleNamespace(weight=w) for w in weights],
        )

    hub = SimpleNamespace(unit=SimpleNamespace(href="HUB"))
    edges = [
        mk_edge("HUB", "u1", [1.0]),
        mk_edge("u1", "HUB", [1.0]),
        mk_edge("u1", "u2", [0.0]),  # fallback 1e-6
        mk_edge("u1", "u2", [-0.4, 0.6]),  # avg 0.5 -> total 0.5 + 1e-6
        mk_edge("u2", "u3", [0.5]),
        mk_edge("u1", "u3", [0.5]),
        mk_edge("x1", "x2", [0.5]),  # size 2 < MIN_SIZE -> dropped
    ]
    monkeypatch.setattr(b_circuits, "circuit_edges", lambda m, r: edges)
    monkeypatch.setattr(b_circuits, "hubs", lambda m, es: [hub])
    seen_leiden = []

    def fake_leiden(g, weight=None, seed=None):
        seen_leiden.append((weight, seed, g["u1"]["u2"]["weight"], "HUB" in g))
        return [{"u3", "u1", "u2"}, {"a1", "a2", "a3"}, {"x1", "x2"}]

    monkeypatch.setattr(circuit_ids.nx.community, "leiden_communities", fake_leiden)
    cl = circuit_ids.clusters("m", {})
    assert cl == [frozenset({"a1", "a2", "a3"}), frozenset({"u1", "u2", "u3"})]
    assert seen_leiden == [("weight", 0, pytest.approx(0.5 + 1e-6), False)]

    # Empty non-hub graph returns [].
    monkeypatch.setattr(b_circuits, "circuit_edges", lambda m, r: [mk_edge("HUB", "u1", [1.0])])
    assert circuit_ids.clusters("m", {}) == []

    # match: exact MATCH=0.5 boundary + max-weight prefers higher overlap (kills weight=overlap
    # dropped).
    old = {"C1": frozenset({"a", "b"})}
    assert circuit_ids.match(old, [frozenset({"a", "b", "c", "d"})]) == {0: "C1"}  # 2/4 == 0.5
    assert circuit_ids.match(old, [frozenset({"a", "c", "d"})]) == {}  # 1/4 < 0.5
    old_w = {"C1": frozenset({"a", "b", "c"}), "C2": frozenset({"a", "b", "d"})}
    new_w = [frozenset({"a", "b", "d"}), frozenset({"a", "b", "c"})]
    # Both cross-pairs have overlap 2/4=0.5, exact matches have overlap 1.0 -> max-weight must pick
    # {0: C2, 1: C1}.
    seen_mwm_weights = []
    real_mwm = circuit_ids.nx.max_weight_matching

    def spy_mwm(g):
        seen_mwm_weights.append({(u, v): d.get("weight") for u, v, d in g.edges(data=True)})
        return real_mwm(g)

    monkeypatch.setattr(circuit_ids.nx, "max_weight_matching", spy_mwm)
    assert circuit_ids.match(old_w, new_w) == {0: "C2", 1: "C1"}
    assert all(w is not None for w in seen_mwm_weights[-1].values())
    monkeypatch.setattr(circuit_ids.nx, "max_weight_matching", real_mwm)

    # _next_id ignores non-digit ids and increments max.
    assert circuit_ids._next_id({"C1", "C5", "bad"}) == 6
    assert circuit_ids._next_id(set()) == 1

    # update: exact event dicts for grow, new, gone, pure 2-way split (cid not in out), pure 2-way
    # merge (cid not in old).
    old_map = {
        "C1": frozenset({"a", "b", "c", "d"}),
        "C2": frozenset({"x", "y", "z"}),
        "C3": frozenset({"p", "q", "r", "s"}),
    }
    new_list = [
        frozenset({"a", "b", "c"}),
        frozenset({"x", "y", "d", "w"}),
        frozenset({"d", "k1", "k2", "k3"}),
    ]
    upd = circuit_ids.update(old_map, new_list, "2026-01-01", ever={"C4"})
    assert set(upd.circuits) == {"C1", "C5", "C6"}
    assert {
        "date": "2026-01-01",
        "event": "grow",
        "id": "C1",
        "members": ["a", "b", "c"],
    } in upd.events
    assert {
        "date": "2026-01-01",
        "event": "new",
        "id": "C5",
        "members": ["d", "w", "x", "y"],
    } in upd.events
    assert {"date": "2026-01-01", "event": "gone", "id": "C2"} in upd.events
    assert {"date": "2026-01-01", "event": "gone", "id": "C3"} in upd.events

    # Pure 2-way split (C1 gone, split into 2 new clusters C2 & C3, each with overlap 2/4=0.5? Use
    # 2/5=0.4 < 0.5 & >= 0.2).
    old_split = {"C1": frozenset({"a", "b", "c", "d"})}
    new_split = [frozenset({"a", "b", "x"}), frozenset({"c", "d", "y"})]
    upd_s = circuit_ids.update(old_split, new_split, "2026-01-02")
    assert {
        "date": "2026-01-02",
        "event": "split",
        "id": "C1",
        "into": ["C2", "C3"],
    } in upd_s.events

    # Pure 2-way merge (C1 & C2 gone, merged into 1 new cluster C3, each overlap 2/5=0.4 < 0.5 & >=
    # 0.2).
    old_merge = {"C1": frozenset({"a", "b", "x"}), "C2": frozenset({"c", "d", "y"})}
    new_merge = [frozenset({"a", "b", "c", "d"})]
    upd_m = circuit_ids.update(old_merge, new_merge, "2026-01-03")
    assert {
        "date": "2026-01-03",
        "event": "merge",
        "id": "C3",
        "from": ["C1", "C2"],
    } in upd_m.events

    # Exact TOUCH=0.2 boundary (overlap 1/5 == 0.2) triggers split and merge (kills >= -> >).
    old_t = {"C1": frozenset({"a", "b", "c"}), "C2": frozenset({"e", "f", "g"})}
    new_t = [frozenset({"a", "b"}), frozenset({"c", "e", "f"})]
    upd_t = circuit_ids.update(old_t, new_t, "2026-01-04")
    assert {"date": "2026-01-04", "event": "split", "id": "C1", "into": ["C2"]} in upd_t.events
    assert {"date": "2026-01-04", "event": "merge", "id": "C2", "from": ["C1"]} in upd_t.events

    # path_for, load (missing & blank lines & gone), append (empty & non-empty sorted keys &
    # exist_ok).
    assert circuit_ids.path_for("m--1") == circuit_ids.CIRCUITS_DIR / "m--1.jsonl"
    f = tmp_path / "sub" / "m.jsonl"
    assert circuit_ids.load(f) == ({}, set())
    circuit_ids.append(f, [])
    assert not f.exists()
    circuit_ids.append(f, [{"id": "C1", "event": "new", "members": ["a"], "date": "d1"}])
    circuit_ids.append(f, [{"id": "C1", "event": "gone", "date": "d2"}])
    raw_lines = f.read_text().splitlines()
    assert raw_lines[0] == '{"date": "d1", "event": "new", "id": "C1", "members": ["a"]}'
    assert circuit_ids.load(f) == ({}, {"C1"})


def test_neuronpedia_review_report_helpers_and_edge_cases(monkeypatch):
    # probe_gates excludes NOT_PROBE_GATES; side computes probe_verified.
    gates_all = {
        "counterfactual_reproduction": False,
        "lookahead_consistent": False,
        "independent_review": False,
        "specificity": True,
        "sensitivity": True,
    }
    assert neuronpedia_review.probe_gates(gates_all) == {"specificity": True, "sensitivity": True}
    m = SimpleNamespace(balanced_accuracy=0.85, specificity=0.9, sensitivity=0.8, gates=gates_all)
    assert neuronpedia_review.side(m) == {
        "balanced_accuracy": 0.85,
        "specificity": 0.9,
        "sensitivity": 0.8,
        "gates": {"specificity": True, "sensitivity": True},
        "probe_verified": True,
    }

    # _cell escapes whitespace, pipe, and <.
    assert neuronpedia_review._cell("a\n  b|c<d>") == "a b\\|c&lt;d>"

    # _verdict passes vs sorted failed gates.
    assert neuronpedia_review._verdict({"probe_verified": True, "gates": {}}) == "passes"
    assert (
        neuronpedia_review._verdict(
            {"probe_verified": False, "gates": {"z_gate": False, "a_gate": False, "ok": True}}
        )
        == "fails a_gate, z_gate"
    )

    # Full report with 2 reviewed rows (one failing multiple gates) + 1 unreviewed row + unsorted
    # slugs.
    r_b = neuronpedia_review.ReviewRow(
        slug="L2/F2",
        experiment_id="e2",
        url="https://np/2",
        agent_status="VERIFIED",
        agent_explanation="ag",
        neuronpedia_explanation="np|2<x>\nline",
        explainer="gpt-4o",
        reviewer_model="rev",
        agent={
            "balanced_accuracy": 0.9,
            "specificity": 0.8,
            "sensitivity": None,
            "gates": {"g1": True, "g2": True},
            "probe_verified": True,
        },
        neuronpedia={
            "balanced_accuracy": 0.5,
            "specificity": 0.4,
            "sensitivity": 0.3,
            "gates": {"g2": False, "g1": False},
            "probe_verified": False,
        },
    )
    r_a = neuronpedia_review.ReviewRow(
        slug="L1/F1",
        experiment_id="e1",
        url=None,
        agent_status="VERIFIED",
        agent_explanation="ag1",
        neuronpedia_explanation="np1",
        explainer="gpt-4o",
        reviewer_model="rev",
        agent={
            "balanced_accuracy": 0.7,
            "specificity": 0.6,
            "sensitivity": None,
            "gates": {"g1": True, "g2": True},
            "probe_verified": True,
        },
        neuronpedia={
            "balanced_accuracy": 0.6,
            "specificity": 0.5,
            "sensitivity": 0.2,
            "gates": {"g2": False, "g1": True},
            "probe_verified": False,
        },
    )
    r_pending = neuronpedia_review.ReviewRow(
        slug="L0/F0",
        experiment_id="e0",
        url=None,
        agent_status="VERIFIED",
        agent_explanation="ag0",
        neuronpedia_explanation="np0",
        explainer="gpt-4o",
        agent={
            "balanced_accuracy": 0.8,
            "specificity": 0.8,
            "sensitivity": 0.8,
            "gates": {"g1": True},
            "probe_verified": True,
        },
        neuronpedia=None,
    )

    seen_st = []
    monkeypatch.setattr(
        neuronpedia_review,
        "sign_test",
        lambda diffs: (
            seen_st.append([round(x, 4) for x in diffs]) or (0.12 if len(seen_st) == 1 else None)
        ),
    )
    md = neuronpedia_review.report([r_b, r_a, r_pending])
    assert seen_st == [[-0.4, -0.1], [-0.4, -0.1]]
    assert md == "\n".join(
        [
            "# Neuronpedia explanations through the adversarial review",
            "",
            "Generated by `open-interpretability neuronpedia-review`. Do not edit. Method: "
            "`openinterpretability/benchmarks/neuronpedia_review.py` and docs/PROTOCOL.md §4.",
            "",
            "Explanations from [Neuronpedia](https://www.neuronpedia.org), credited to the model "
            "that wrote them. Each latent's newest submission was copied with Neuronpedia's "
            "explanation as the hypothesis and no claimed tokens. A reviewer wrote probes "
            "for that copy alone. Neuronpedia makes no counterfactual predictions, so both "
            "sides are judged on the gates that the probes decide: every gate except "
            "counterfactual_reproduction, independent_review, lookahead_consistent. These reviews "
            "are not registry records. Reviewed: 2 of 3 latents.",
            "",
            "Two things favour the agent. Its side is the unit's newest experiment, which is "
            "often a revision written after earlier reviews. And its probes came from that "
            "experiment's own reviewer, which can be another model than the one here.",
            "",
            "| | Agent | Neuronpedia |",
            "| --- | --- | --- |",
            "| Passes every probe gate | 2 of 2 | 0 of 2 |",
            "| Balanced accuracy (mean, n = 2) | 0.80 | 0.55 (sign test p = 0.12) |",
            "| Specificity (mean, n = 2) | 0.70 | 0.45 |",
            "",
            "Probe gates that Neuronpedia's explanations failed: g2 ×2, g1 ×1.",
            "",
            "| Unit | Agent | Neuronpedia's explanation | Neuronpedia | Balanced accuracy |",
            "| --- | --- | --- | --- | --- |",
            "| L0/F0 | passes | np0 | not reviewed yet | — |",
            "| L1/F1 | passes | np1 | fails g2 | 0.70 → 0.60 |",
            "| [L2/F2](https://np/2) | passes | np\\|2&lt;x> line | fails g1, g2 | 0.90 → 0.50 |",
            "",
        ]
    )
