"""Tests for explanation-derived coverage programs and nulls (#15129)."""

from __future__ import annotations

import pytest
import torch

import openinterpretability.coverage_programs as cp
from openinterpretability.coverage_programs import (
    assemble_layer,
    match_token_set,
    program_scores,
    random_token_set_layer,
    run_program,
    shuffle_within_windows,
)


def test_run_program_prefix_only_and_clamps_scores():
    source = """
def predict(tokens):
    if tokens[-1] == " cat" and len(tokens) > 1 and tokens[-2] == "The":
        return 1.5
    if tokens[-1] == " dog":
        return -0.2
    return tokens[-1] == "The"
"""
    got = run_program(source, [["The", " cat", " dog"], [" cat", "The", " cat"]])
    assert got.dtype == torch.float32
    assert got.tolist() == [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]


def test_run_program_allows_safe_stdlib_imports():
    source = """
import re
def predict(tokens):
    return 0.5 if re.search(r"\\d+", tokens[-1]) else 0.0
"""
    got = run_program(source, [["x", "42", "y"]])
    assert got.tolist() == [[0.0, 0.5, 0.0]]


@pytest.mark.parametrize(
    "source, match",
    [
        ("import socket\ndef predict(tokens): return 1.0", "import blocked: socket"),
        ("import os\ndef predict(tokens): return 1.0", "import blocked: os"),
        ("import re.sub\ndef predict(tokens): return 1.0", "import blocked: re.sub"),
        ("from os import path\ndef predict(tokens): return 1.0", "import blocked: os"),
        ("from . import foo\ndef predict(tokens): return 1.0", r"import blocked: \."),
        ("from .re import search\ndef predict(tokens): return 1.0", "import blocked: re"),
        ("def predict(tokens): return ().__class__", "attribute blocked: __class__"),
        ("def predict(tokens): return __builtins__", "name blocked: __builtins__"),
        ("def predict(tokens): return (", "program failed:"),
        ("import re\ndef predict(tokens): return re.sys", "program failed"),
        ("def predict(tokens): return open('/etc/passwd')", "program failed"),
        ("x = 1", "callable predict"),
        ("def predict(tokens): return float('nan')", "bool or finite float"),
        ("def predict(tokens): return float('inf')", "bool or finite float"),
        ("def predict(tokens): return 'yes'", "bool or finite float"),
    ],
)
def test_run_program_blocks_unsafe_or_invalid_programs(source, match):
    with pytest.raises(ValueError, match=match):
        run_program(source, [["a"]])


def test_validate_source_blocks_disallowed_from_import_before_running():
    with pytest.raises(ValueError, match="import blocked: os"):
        cp._validate_source("from os import path")
    with pytest.raises(ValueError, match="import blocked: re"):
        cp._validate_source("from .re import search")


def test_run_program_uses_empty_env_and_temp_cwd(monkeypatch):
    seen = {}

    class FakeProc:
        returncode = 0
        stderr = ""
        stdout = "[[0.0]]"

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return FakeProc()

    monkeypatch.setattr(cp.subprocess, "run", fake_run)
    assert run_program("from re import search\ndef predict(t): return 0.0", [["a"]]).tolist() == [
        [0.0]
    ]
    assert seen["env"] == {}
    assert seen["cwd"] and seen["cwd"] != str(cp.Path.cwd())


def test_run_program_enforces_timeout():
    source = "def predict(tokens):\n    while True:\n        pass\n"
    with pytest.raises(TimeoutError, match="timed out after 0.5s"):
        run_program(source, [["a"]], timeout=0.5)


def test_sandbox_command_fallback_and_min_cpu_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "SANDBOX_EXEC", tmp_path / "missing")
    cmd = cp._sandbox_command(2.0)
    assert cmd[1:3] == ["-I", "-c"]
    assert cmd[4] == "2"
    assert cp._sandbox_command(0.2)[4] == "1"
    fake_sb = tmp_path / "sandbox-exec"
    fake_sb.write_text("")
    monkeypatch.setattr(cp, "SANDBOX_EXEC", fake_sb)
    sb_cmd = cp._sandbox_command(3.0)
    assert sb_cmd[:3] == [str(fake_sb), "-p", cp.SANDBOX_PROFILE]
    assert sb_cmd[7] == "3"


def test_run_program_empty_stderr_and_multiline_stderr(monkeypatch):
    class FakeProc:
        returncode = 9
        stderr = ""
        stdout = ""

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeProc())
    with pytest.raises(ValueError, match="exit code 9"):
        run_program("def predict(tokens): return 0.0", [["a"]])

    class MultiProc:
        returncode = 1
        stderr = "Traceback line\nKeyError: boom\n"
        stdout = ""

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: MultiProc())
    with pytest.raises(ValueError, match="^program failed: KeyError: boom$"):
        run_program("def predict(tokens): return 0.0", [["a"]])


def test_program_scores_reads_layer_files_and_validates(tmp_path):
    import json

    (tmp_path / "L1-N0-positive.json").write_text(
        json.dumps({"source": "def predict(t): return 0.5 if t[-1] == 'a' else 0"})
    )
    (tmp_path / "L1-N0-negative.json").write_text(
        json.dumps({"source": "def predict(t): return 0.25 if t[-1] == 'a' else 1.0"})
    )
    exps = {
        (0, 5, "positive"): ("other layer", 3),
        (1, 0, "positive"): ("fires on a", 2),
        (1, 0, "negative"): ("fires on b", 4),
    }
    got = program_scores(tmp_path, 1, exps, [["a", "b"]], timeout=5.0)
    assert set(got) == {(0, "positive"), (0, "negative")}
    assert got[(0, "positive")][0].tolist() == [[0.5, 0.0]]
    assert isinstance(got[(0, "positive")][1], float) and got[(0, "positive")][1] == 2.0
    assert got[(0, "negative")][0].tolist() == [[0.25, 1.0]]
    assert isinstance(got[(0, "negative")][1], float) and got[(0, "negative")][1] == 4.0

    assembled = assemble_layer(got, (1, 2, 2))
    assert assembled.dtype == torch.float32
    assert assembled.tolist() == [[[0.0, 0.0], [-4.0, 0.0]]]

    (tmp_path / "L2-N0-positive.json").write_text(
        json.dumps({"source": "def predict(t):\n while True: pass"})
    )
    with pytest.raises(TimeoutError, match="timed out after 0.3s"):
        program_scores(tmp_path, 2, {(2, 0, "positive"): ("loop", 1.0)}, [["a"]], timeout=0.3)

    with pytest.raises(ValueError, match="no max_activation"):
        program_scores(tmp_path, 1, {(1, 0, "positive"): ("x", None)}, [["a"]])
    with pytest.raises(ValueError, match="no program"):
        program_scores(tmp_path, 0, exps, [["a"]])


def test_shuffle_within_windows_preserves_window_sums_and_order_independence():
    s0 = (torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]]), 2.0)
    s1 = (torch.tensor([[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), 3.0)
    scores = {(0, "positive"): s0, (1, "negative"): s1}
    reversed_scores = {(1, "negative"): s1, (0, "positive"): s0}
    a = shuffle_within_windows(scores, (2, 4, 2), seed=0)
    a_rev = shuffle_within_windows(reversed_scores, (2, 4, 2), seed=0)
    b = shuffle_within_windows(scores, (2, 4, 2), seed=1)
    assert a.shape == (2, 4, 2)
    assert torch.equal(a, a_rev)
    assert torch.allclose(a.sum(dim=1), torch.tensor([[2.0, -3.0], [2.0, -3.0]]))
    assert not torch.equal(a, b)


def test_match_token_set_and_random_token_set_layer():
    assert match_token_set({1: 5}, total=5, rate=0.0, seed=0) == set()
    assert match_token_set({1: 5}, total=5, rate=-0.1, seed=0) == set()
    assert match_token_set({1: 5}, total=0, rate=0.5, seed=0) == set()
    assert match_token_set({1: 5}, total=-1, rate=0.5, seed=0) == set()
    assert match_token_set({1: 4}, total=10, rate=0.2, seed=0) == set()
    counts = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2}
    rev_counts = {5: 2, 4: 2, 3: 2, 2: 2, 1: 2}
    chosen = match_token_set(counts, total=10, rate=0.4, seed=0)
    assert chosen == match_token_set(rev_counts, total=10, rate=0.4, seed=0)
    assert sum(counts[t] for t in chosen) == 4
    assert chosen != match_token_set(counts, total=10, rate=0.4, seed=7)

    s0 = (torch.tensor([[0.8, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]]), 2.0)
    s1 = (torch.tensor([[0.0] * 8]), 3.0)
    s2 = (torch.tensor([[0.8, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]]), 2.0)
    scores = {(0, "positive"): s0, (1, "negative"): s1, (2, "positive"): s2}
    rev_scores = {(2, "positive"): s2, (1, "negative"): s1, (0, "positive"): s0}
    fit = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=torch.int32)
    test = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.int32)
    null = random_token_set_layer(scores, fit, test, width=3, seed=10)
    null_rev = random_token_set_layer(rev_scores, fit, test, width=3, seed=10)
    assert null.shape == (1, 8, 3)
    assert torch.equal(null, null_rev)
    assert float(null[0, :, 0].sum()) == pytest.approx(2.4, abs=1e-5)
    assert float(null[0, :, 1].abs().sum()) == 0.0
    assert float(null[0, :, 2].sum()) == pytest.approx(2.4, abs=1e-5)
    assert not torch.equal(null[0, :, 0], null[0, :, 2])
    solo = random_token_set_layer({(0, "positive"): s2}, fit, test, width=1, seed=12)
    assert torch.equal(null[0, :, 2], solo[0, :, 0])
