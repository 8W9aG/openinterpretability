"""Unit tests for openinterpretability.cli.auditing.cli_scan."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import click
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.auditing import cli_scan
from openinterpretability.core.schemas import ACTIVATION_THRESHOLD
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS


def test_cli_scan_options_and_tsv():
    params = {p.name: p for p in cli_scan.activations.params}
    assert params["model_name"].required is True
    assert params["model_name"].help == "Hugging Face repo."
    assert params["layer"].required is True and params["layer"].type is click.INT
    assert params["neuron"].required is True and params["neuron"].type is click.INT
    assert list(params["pole"].type.choices) == ["positive", "negative"]
    assert params["pole"].default == "positive"
    assert params["corpus"].type.exists is True and params["corpus"].type.type is Path
    assert "cached scan" in params["corpus"].help
    assert params["max_tokens"].default == DEFAULT_SAMPLE_TOKENS
    assert params["max_tokens"].show_default is True and params["max_tokens"].type is click.INT
    assert params["sample_seed"].default == DEFAULT_SAMPLE_SEED
    assert params["sample_seed"].show_default is True and params["sample_seed"].type is click.INT
    assert params["window_tokens"].type.min == 2
    assert params["stride"].type.min == 1
    assert params["top"].default == 50 and params["top"].show_default is True
    assert params["top"].type.min == 0 and "strongest N tokens" in params["top"].help
    assert params["tokens"].multiple is True and "exact text" in params["tokens"].help
    assert params["min_strength"].type is click.FLOAT
    assert "at least this strong" in params["min_strength"].help
    assert params["context"].default == 12 and params["context"].show_default is True
    assert "left context" in params["context"].help
    assert list(params["fmt"].type.choices) == ["tsv", "jsonl"]
    assert params["fmt"].default == "tsv"
    assert params["out"].type.dir_okay is False and params["out"].type.type is Path
    assert params["out"].help == "Default: stdout."

    sc_params = {p.name: p for p in cli_scan.scan_cache.params}
    assert sc_params["clear"].is_flag is True
    assert sc_params["clear"].help == "Delete every cached layer scan."

    assert cli_scan._tsv("a\\b\tc\nd\re") == "a\\\\b\\tc\\nd\\re"
    assert cli_scan._tsv(42) == "42"


def test_cli_scan_neuron_strengths_select_and_format(monkeypatch, capsys):
    import openinterpretability.harness.scan as scan_mod

    seen_calls = []

    def fake_chunks(runner, pieces, layer, cache=None):
        seen_calls.append((runner, pieces, layer, cache))
        yield SimpleNamespace(
            ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            acts=torch.tensor([[0.0, -2.5], [0.0, 1.0], [0.0, -0.5]], dtype=torch.float16),
            counted=torch.tensor([True, True, True]),
            lengths=[2, 1],
        )
        yield SimpleNamespace(
            ids=torch.tensor([4], dtype=torch.int32),
            acts=torch.tensor([[0.0, -1.5]], dtype=torch.float16),
            counted=torch.tensor([False]),
            lengths=[1],
        )

    monkeypatch.setattr(scan_mod, "scan_chunks", fake_chunks)
    cache_replayed = SimpleNamespace(last=Path("c1"), replayed=True)
    res = cli_scan._neuron_strengths("R", ["P0", "P1", "P2"], 2, 1, "negative", cache_replayed)
    assert seen_calls == [("R", ["P0", "P1", "P2"], 2, cache_replayed)]
    assert res.ids.tolist() == [1, 2, 3, 4]
    assert res.values.dtype == torch.float32
    assert torch.allclose(res.values, torch.tensor([2.5, 0.0, 0.5, 1.5]))
    assert res.counted.tolist() == [True, True, True, False]
    assert res.piece_of == [0, 0, 1, 2]
    assert res.index == [0, 1, 0, 0]
    assert capsys.readouterr().err == "Replayed layer 2's scan: c1\n"

    cache_saved = SimpleNamespace(last=Path("c2"), replayed=False)
    pos_res = cli_scan._neuron_strengths("R", ["P0", "P1", "P2"], 2, 1, "positive", cache_saved)
    assert torch.allclose(pos_res.values, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert capsys.readouterr().err == "Cached layer 2's scan: c2\n"

    cli_scan._neuron_strengths(
        "R", ["P0", "P1", "P2"], 2, 1, "negative", SimpleNamespace(last=None, replayed=False)
    )
    assert capsys.readouterr().err == ""

    cli_scan._neuron_strengths("R", ["P0", "P1", "P2"], 2, 1, "negative", None)
    assert capsys.readouterr().err == ""

    vocab = {1: "a", 2: "b", 3: "é\t", 4: "c"}

    def strict_decode(ids):
        assert ids
        return "".join(vocab[i] for i in ids)

    tok = SimpleNamespace(decode=strict_decode)

    empty_scan = cli_scan._Strengths(
        ids=torch.tensor([1, 2]),
        values=torch.tensor([5.0, 6.0]),
        counted=torch.tensor([False, False]),
        piece_of=[0, 0],
        index=[0, 1],
    )
    assert cli_scan._select(empty_scan, tok, None, (), 0).tolist() == []
    assert capsys.readouterr().err == (
        f"0 tokens; max 0; 0 at or above {ACTIVATION_THRESHOLD:g} × max "
        "(the protocol's active threshold)\n"
    )

    zero_scan = cli_scan._Strengths(
        ids=torch.tensor([1]),
        values=torch.tensor([0.0]),
        counted=torch.tensor([True]),
        piece_of=[0],
        index=[0],
    )
    assert cli_scan._select(zero_scan, tok, None, (), 0).tolist() == [0]
    assert capsys.readouterr().err == (
        f"1 tokens; max 0; 0 at or above {ACTIVATION_THRESHOLD:g} × max "
        "(the protocol's active threshold)\n"
    )

    sub_one = cli_scan._Strengths(
        ids=torch.tensor([1, 2, 3]),
        values=torch.tensor([0.05, 0.3, 0.5]),
        counted=torch.tensor([True, True, True]),
        piece_of=[0, 0, 0],
        index=[0, 1, 2],
    )
    cli_scan._select(sub_one, tok, None, (), 0)
    assert capsys.readouterr().err == (
        f"3 tokens; max 0.5; 2 at or above {ACTIVATION_THRESHOLD:g} × max "
        "(the protocol's active threshold)\n"
    )

    orig_counted = torch.tensor([True, True, True, True, False])
    s = cli_scan._Strengths(
        ids=torch.tensor([1, 2, 3, 2, 2], dtype=torch.int32),
        values=torch.tensor([0.123456, 2.0, 2.0, 2.0 * ACTIVATION_THRESHOLD, 9.0]),
        counted=orig_counted.clone(),
        piece_of=[0, 0, 0, 1, 1],
        index=[0, 1, 2, 0, 1],
    )
    rows_all = cli_scan._select(s, tok, None, (), 0)
    assert rows_all.tolist() == [0, 1, 2, 3]
    assert s.counted.tolist() == orig_counted.tolist()
    assert capsys.readouterr().err == (
        f"4 tokens; max 2; 3 at or above {ACTIVATION_THRESHOLD:g} × max "
        "(the protocol's active threshold)\n"
    )

    rows_top = cli_scan._select(s, tok, 2.0 * ACTIVATION_THRESHOLD, (), 2)
    assert rows_top.tolist() == [1, 2]
    capsys.readouterr()

    rows_tok = cli_scan._select(s, tok, 2.0 * ACTIVATION_THRESHOLD, ("b",), 0)
    assert rows_tok.tolist() == [1, 3]
    assert s.counted.tolist() == orig_counted.tolist()
    capsys.readouterr()

    tie_n = 32
    tie_vals = torch.tensor([float(i % 4) for i in range(tie_n)])
    tie_scan = cli_scan._Strengths(
        ids=torch.ones(tie_n, dtype=torch.int32),
        values=tie_vals,
        counted=torch.ones(tie_n, dtype=torch.bool),
        piece_of=[0] * tie_n,
        index=list(range(tie_n)),
    )
    expected_tie = tie_vals.argsort(descending=True, stable=True).tolist()
    assert cli_scan._select(tie_scan, tok, None, (), tie_n).tolist() == expected_tie
    capsys.readouterr()

    pieces = [SimpleNamespace(doc=7, start=10), SimpleNamespace(doc=8, start=20)]
    orig_dumps = json.dumps
    dumps_kwargs = []

    def spy_dumps(obj, **kw):
        dumps_kwargs.append(kw)
        return orig_dumps(obj, **kw)

    monkeypatch.setattr(cli_scan.json, "dumps", spy_dumps)
    fmt_jsonl = cli_scan._format(s, pieces, 2, tok, 1, True, "jsonl")
    assert dumps_kwargs == [{"ensure_ascii": False}]
    assert '"é\\t"' in fmt_jsonl
    assert json.loads(fmt_jsonl) == {
        "doc": 7,
        "window_start": 10,
        "index": 2,
        "token_id": 3,
        "token": "é\t",
        "strength": 2.0,
        "context": "b",
    }

    fmt_clamp = cli_scan._format(s, pieces, 2, tok, 10, False, "jsonl")
    assert json.loads(fmt_clamp) == {
        "doc": 7,
        "window_start": 0,
        "index": 2,
        "token_id": 3,
        "token": "é\t",
        "strength": 2.0,
        "context": "ab",
    }

    fmt_no_ctx = cli_scan._format(s, pieces, 0, tok, 0, False, "tsv")
    assert fmt_no_ctx == "7\t0\t0\t1\ta\t0.12346\t"

    fmt_tsv_esc = cli_scan._format(s, pieces, 2, tok, 1, True, "tsv")
    assert fmt_tsv_esc == "7\t10\t2\t3\té\\t\t2.0\tb"


def test_cli_scan_activations_and_scan_cache_commands(tmp_path, monkeypatch):
    import openinterpretability.cli as cli_mod
    import openinterpretability.corpora.corpus as corpus_mod
    import openinterpretability.harness.layer_cache as lc_mod
    import openinterpretability.harness.scan as scan_mod

    runner = CliRunner()
    bad1 = runner.invoke(
        cli, ["activations", "--model", "m", "--layer", "0", "--neuron", "0", "--stride", "2"]
    )
    assert bad1.exit_code != 0
    assert "--stride needs --window-tokens, and can't exceed it." in bad1.output

    bad2 = runner.invoke(
        cli,
        [
            "activations",
            "--model",
            "m",
            "--layer",
            "0",
            "--neuron",
            "0",
            "--window-tokens",
            "4",
            "--stride",
            "5",
        ],
    )
    assert bad2.exit_code != 0
    assert "--stride needs --window-tokens, and can't exceed it." in bad2.output

    vocab = {1: "x", 2: "y"}
    fake_tok = SimpleNamespace(decode=lambda ids: "".join(vocab[i] for i in ids))
    seen_load, seen_corpus, seen_sample, seen_cut, seen_cache, seen_str = [], [], [], [], [], []
    monkeypatch.setattr(
        cli_mod,
        "_load_runner",
        lambda m, d, dt: seen_load.append((m, d, dt)) or SimpleNamespace(tokenizer=fake_tok),
    )
    monkeypatch.setattr(
        cli_scan, "read_corpus", lambda c: seen_corpus.append(c) or (["t1", "t2"], "src")
    )
    monkeypatch.setattr(
        corpus_mod,
        "sample_tokens",
        lambda tok, texts, mt, seed: seen_sample.append((tok, texts, mt, seed)) or (["t1"], 1),
    )
    monkeypatch.setattr(
        scan_mod,
        "cut_pieces",
        lambda tok, texts, wt, st: (
            seen_cut.append((tok, texts, wt, st)) or [SimpleNamespace(doc=0, start=4)]
        ),
    )
    monkeypatch.setattr(
        cli_scan,
        "open_scan_cache",
        lambda enabled: seen_cache.append(enabled) or ("CACHE" if enabled else None),
    )
    fake_scan = cli_scan._Strengths(
        ids=torch.tensor([1, 2]),
        values=torch.tensor([1.0, 2.0]),
        counted=torch.tensor([True, True]),
        piece_of=[0, 0],
        index=[0, 1],
    )
    monkeypatch.setattr(
        cli_scan,
        "_neuron_strengths",
        lambda r, ps, lyr, n, pol, c: seen_str.append((lyr, n, pol, c)) or fake_scan,
    )

    res_tsv = runner.invoke(
        cli,
        [
            "activations",
            "--model",
            "m",
            "--layer",
            "1",
            "--neuron",
            "3",
            "--pole",
            "negative",
            "--max-tokens",
            "100",
            "--sample-seed",
            "7",
            "--window-tokens",
            "4",
            "--stride",
            "4",
            "--top",
            "0",
        ],
    )
    assert res_tsv.exit_code == 0, res_tsv.output
    assert seen_load == [("m", "auto", "float32")]
    assert seen_corpus == [None]
    assert seen_sample == [(fake_tok, ["t1", "t2"], 100, 7)]
    assert seen_cut == [(fake_tok, ["t1"], 4, 4)]
    assert seen_cache == [True]
    assert seen_str == [(1, 3, "negative", "CACHE")]
    assert res_tsv.stdout == (
        "doc\twindow_start\tindex\ttoken_id\ttoken\tstrength\tcontext\n"
        "0\t4\t0\t1\tx\t1.0\t\n"
        "0\t4\t1\t2\ty\t2.0\tx\n"
    )

    seen_sample.clear()
    seen_cache.clear()
    out_file = tmp_path / "sub" / "acts.jsonl"
    res_out = runner.invoke(
        cli,
        [
            "activations",
            "--model",
            "m",
            "--layer",
            "1",
            "--neuron",
            "3",
            "--max-tokens",
            "0",
            "--no-scan-cache",
            "--format",
            "jsonl",
            "--out",
            str(out_file),
        ],
    )
    assert res_out.exit_code == 0, res_out.output
    assert seen_sample == []
    assert seen_cache == [False]
    lines = out_file.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["token"] == "y"
    assert f"Wrote 2 tokens to {out_file}\n" in res_out.stderr

    monkeypatch.setattr(lc_mod.LayerCache, "default", classmethod(lambda _cls: None))
    r_off = runner.invoke(cli, ["scan-cache"])
    assert r_off.exit_code == 0
    assert r_off.output == "The scan cache is off ($OPENINTERPRETABILITY_SCAN_CACHE).\n"

    entries = [
        SimpleNamespace(
            size=500_000_000,
            path=Path("/cache/old.bin"),
            meta={
                "rows": 1200,
                "fields": {
                    "model": "m1",
                    "layer": 0,
                    "dtype": "fp16",
                    "device": "cpu",
                    "pieces_sha256": "0123456789abcdef",
                },
            },
        ),
        SimpleNamespace(
            size=1_500_000_000,
            path=Path("/cache/new.bin"),
            meta={
                "rows": 3400,
                "fields": {
                    "model": "m2",
                    "layer": 5,
                    "dtype": "bf16",
                    "device": "mps",
                    "pieces_sha256": "fedcba9876543210",
                },
            },
        ),
    ]
    fake_lc = SimpleNamespace(
        root=Path("/cache"),
        max_bytes=40_000_000_000,
        entries=lambda: entries,
        clear=lambda: 2,
    )
    monkeypatch.setattr(lc_mod.LayerCache, "default", classmethod(lambda _cls: fake_lc))
    r_clear = runner.invoke(cli, ["scan-cache", "--clear"])
    assert r_clear.exit_code == 0
    assert r_clear.output == "Deleted 2 cached scans from /cache\n"

    r_list = runner.invoke(cli, ["scan-cache"])
    assert r_list.exit_code == 0
    assert r_list.output == (
        "/cache: 2 scans, 2.0 of 40 GB\n"
        "  m2 L5  3,400 tokens  1.50 GB  bf16 on mps  pieces fedcba987654  new.bin\n"
        "  m1 L0  1,200 tokens  0.50 GB  fp16 on cpu  pieces 0123456789ab  old.bin\n"
    )
