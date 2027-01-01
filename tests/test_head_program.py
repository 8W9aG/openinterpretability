"""Tests for executable attention-head programs, attention patching and CLI (#3249)."""

from __future__ import annotations

import json
import math

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli_head_program import _format_summary
from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.head_program import (
    HeadProgramReport,
    HeadProgramTextScore,
    _extract_head_values,
    _perplexity,
    _ppl_change_pct,
    evaluate_head_program,
    patch_attention_pattern,
)
from openinterpretability.harness.patching.scrubbing import downstream_kl
from openinterpretability.head_program import (
    BUILTINS,
    ProgramError,
    attention_iou,
    normalize_attention,
    parse_program,
    run_program,
)
from openinterpretability.head_program_ast import Evaluator


class _DummyTokenizer:
    """Minimal word-level tokenizer for fast unit tests on ``tiny_gpt2``."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self._id_to_tok: dict[int, str] = {}

    def __call__(self, texts, return_tensors="pt", padding=True):  # noqa: ARG002
        rows = []
        for text in texts:
            words = text.split()
            ids = []
            for w in words:
                tid = (sum(ord(c) for c in w) % (self.vocab_size - 1)) + 1
                self._id_to_tok[tid] = w
                ids.append(tid)
            rows.append(ids)
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}

    def decode(self, ids):
        return self._id_to_tok.get(int(ids[0]), f"t{ids[0]}")


@pytest.fixture
def runner(tiny_gpt2):
    tiny_gpt2.config._attn_implementation = "eager"
    return NeuronHookRunner(tiny_gpt2, _DummyTokenizer(tiny_gpt2.config.vocab_size))


# -- AST interpreter & canonical built-ins -----------------------------------


def test_builtin_programs_produce_expected_causal_matrices():
    toks = ["a", "b", "a", "c"]
    assert run_program(BUILTINS["first_token"], toks) == [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    assert run_program(BUILTINS["previous_token"], toks) == [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    assert run_program(BUILTINS["self_token"], toks) == [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    assert run_program(BUILTINS["duplicate_token"], toks) == [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    # Duplicate at position 3 matching position 1:
    dup2 = run_program(BUILTINS["duplicate_token"], ["x", "b", "c", "b"])
    assert dup2[3] == [0.0, 1.0, 0.0, 0.0]

    # Induction: "a b c a" -> at pos 3 ("a"), attends to pos 1 ("b")
    ind = run_program(BUILTINS["induction"], ["a", "b", "c", "a"])
    assert ind[3] == [0.0, 1.0, 0.0, 0.0]
    assert ind[2] == [1.0, 0.0, 0.0, 0.0]

    unif = run_program(BUILTINS["uniform"], ["a", "b", "c"])
    assert unif[0] == [1.0, 0.0, 0.0]
    assert unif[1] == pytest.approx([0.5, 0.5, 0.0])
    assert unif[2] == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_interpreter_supports_full_whitelisted_subset():
    source = """
def predict_attention(tokens):
    n = len(tokens)
    w = [[0.0] * n for _ in range(n)]
    seen = {}
    labels = [t.strip().lower() for t in tokens if len(t) > 0]
    filtered = [t for t in tokens if t == "cat"]
    if len(filtered) != 1:
        return []
    for idx, tok in enumerate(labels):
        prev = seen.get(tok, -1)
        if prev >= 0 and prev < idx and (tok in labels) and ("zzz" not in labels):
            w[idx][prev] += 2.0
            w[idx][prev] -= 0.5
            w[idx][prev] *= 2.0
            w[idx][prev] /= 3.0
        elif idx == 0 or not (idx > 0):
            w[idx][0] = +1.0
        else:
            pass
            pair = (idx, -1)
            a, b = pair
            step = (a // 1) % 2
            slice_len = len(labels[:1]) + len(labels[1:]) + len(labels[::2])
            short_or = True or (1 / 0)
            items = []
            if short_or:
                items.append(slice_len + step)
            if 0 <= idx - 1 < n and items[0] != 0:
                w[idx][idx - 1] = max(1.0, float(min(2, abs(-1))))
        seen[tok] = idx
    for k in range(n):
        if k == 0:
            continue
        if k >= 1:
            break
    unused = {"k": 1}
    unused.get("k", 0)
    return w
"""
    mat = run_program(source, ["The", "cat", "the"])
    assert len(mat) == 3
    assert mat[0] == [1.0, 0.0, 0.0]
    assert mat[1] == [1.0, 0.0, 0.0]
    # Position 2 ("the") matched position 0 ("The") after lower():
    assert mat[2] == [1.0, 0.0, 0.0]

    # Exact slice semantics for lower, upper and step:
    slice_src = """
def predict_attention(tokens):
    if tokens[:2] != ["a", "b"]:
        return []
    if tokens[1:] != ["b", "c", "d"]:
        return []
    if tokens[1:3] != ["b", "c"]:
        return []
    if tokens[::2] != ["a", "c"]:
        return []
    return [[1.0 if j == 0 else 0.0 for j in range(len(tokens))] for _ in range(len(tokens))]
"""
    assert len(run_program(slice_src, ["a", "b", "c", "d"])) == 4


def test_interpreter_rejects_unsafe_or_invalid_programs():
    with pytest.raises(ProgramError, match="syntax error"):
        parse_program("def predict_attention(tokens:\n")
    with pytest.raises(ProgramError, match="only `def predict_attention"):
        parse_program("import os\ndef predict_attention(tokens):\n    return []\n")
    with pytest.raises(ProgramError, match="function signature"):
        parse_program("def other(tokens):\n    return []\n")
    with pytest.raises(ProgramError, match="function signature"):
        parse_program("def predict_attention(tokens, extra):\n    return []\n")
    with pytest.raises(ProgramError, match="function signature"):
        parse_program("def predict_attention(*tokens):\n    return []\n")
    with pytest.raises(ProgramError, match="function signature"):
        parse_program("def predict_attention(tokens, **kw):\n    return []\n")
    with pytest.raises(ProgramError, match="function signature"):
        parse_program("def predict_attention(tokens, *, x=1):\n    return []\n")
    with pytest.raises(ProgramError, match="step limit"):
        run_program(
            "def predict_attention(tokens):\n"
            "    for i in range(100):\n"
            "        x = i\n"
            "    return [[1.0]]\n",
            ["a"],
            max_steps=10,
        )
    # Step counter starts at 0 and increments once per statement.
    ev = Evaluator({}, max_steps=1)
    assert ev.steps == 0
    ev.exec_stmt(parse_program("def predict_attention(tokens):\n    pass\n").body[0])
    assert ev.steps == 1

    with pytest.raises(ProgramError, match="function not allowed"):
        run_program("def predict_attention(tokens):\n    return eval('1')\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported expression: Attribute"):
        run_program("def predict_attention(tokens):\n    return tokens.__class__\n", ["a"])
    with pytest.raises(ProgramError, match="method not allowed: list.pop"):
        run_program("def predict_attention(tokens):\n    return tokens.pop()\n", ["a"])
    with pytest.raises(ProgramError, match="method not allowed: int.bit_length"):
        run_program("def predict_attention(tokens):\n    return (1).bit_length()\n", ["a"])
    with pytest.raises(ProgramError, match="keyword arguments"):
        run_program("def predict_attention(tokens):\n    return int('1', base=10)\n", ["a"])
    with pytest.raises(ProgramError, match="only named functions"):
        run_program("def predict_attention(tokens):\n    return ([len][0])(tokens)\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported statement: While"):
        run_program("def predict_attention(tokens):\n    while False:\n        pass\n", ["a"])
    with pytest.raises(ProgramError, match="chained assignment"):
        run_program("def predict_attention(tokens):\n    a = b = 1\n    return [[1.0]]\n", ["a"])
    with pytest.raises(ProgramError, match="for-else"):
        run_program(
            "def predict_attention(tokens):\n"
            "    for i in range(1):\n"
            "        pass\n"
            "    else:\n"
            "        pass\n",
            ["a"],
        )
    with pytest.raises(ProgramError, match="tuple unpacking"):
        run_program("def predict_attention(tokens):\n    a, b = [1]\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported assignment target"):
        run_program("def predict_attention(tokens):\n    tokens.x = 1\n", ["a"])
    with pytest.raises(ProgramError, match="unknown name"):
        run_program("def predict_attention(tokens):\n    return missing\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported binary operator"):
        run_program("def predict_attention(tokens):\n    return 2 ** 3\n", ["a"])
    with pytest.raises(ProgramError, match="division by zero"):
        run_program("def predict_attention(tokens):\n    return 1 / 0\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported unary operator: Invert"):
        run_program("def predict_attention(tokens):\n    return ~1\n", ["a"])
    with pytest.raises(ProgramError, match="unsupported comparison"):
        run_program("def predict_attention(tokens):\n    return 1 is 1\n", ["a"])
    with pytest.raises(ProgramError, match="multi-generator"):
        run_program(
            "def predict_attention(tokens):\n    return [i for i in range(2) for j in range(2)]\n",
            ["a"],
        )
    with pytest.raises(ProgramError, match="unsupported expression"):
        run_program("def predict_attention(tokens):\n    return {1, 2}\n", ["a"])
    # Bare return or missing return -> None fails normalization
    with pytest.raises(ProgramError, match="expected 1 rows"):
        run_program("def predict_attention(tokens):\n    return\n", ["a"])
    with pytest.raises(ProgramError, match="expected 1 rows"):
        run_program("def predict_attention(tokens):\n    pass\n", ["a"])


def test_normalize_attention_and_iou_edge_cases():
    # Upper-triangle zeroed, negatives clamped, zero row falls back to uniform.
    norm = normalize_attention([[-1.0, 99.0], [0.0, 0.0]], 2)
    assert norm == [[1.0, 0.0], [0.5, 0.5]]
    assert normalize_attention([[-1.0, 0.0], [-0.5, 1.0]], 2) == [[1.0, 0.0], [0.0, 1.0]]

    with pytest.raises(ProgramError, match="expected 2 rows, got str"):
        normalize_attention("ab", 2)
    with pytest.raises(ProgramError, match="row 0 must have length 2"):
        normalize_attention([[1.0], [1.0, 0.0]], 2)
    with pytest.raises(ProgramError, match="row 0 must have length 2"):
        normalize_attention(["ab", [1.0, 0.0]], 2)
    with pytest.raises(ProgramError, match="non-finite"):
        normalize_attention([[math.nan]], 1)
    with pytest.raises(ProgramError, match="non-finite"):
        normalize_attention([[math.inf]], 1)

    assert attention_iou([], []) == 1.0
    assert attention_iou([[1.0, 0.0], [0.5, 0.5]], [[1.0, 0.0], [0.5, 0.5]]) == 1.0
    assert attention_iou([[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(
        1.0 / 3.0
    )
    with pytest.raises(ValueError, match="same length"):
        attention_iou([[1.0]], [[1.0, 0.0], [0.5, 0.5]])
    with pytest.raises(ValueError, match="same length"):
        attention_iou([[1.0, 0.0]], [[1.0]])


# -- Harness patching & evaluation -------------------------------------------


def test_extract_head_values_supports_gqa_and_fused_slices():
    # 4 query heads, 2 kv heads, head_dim 3 -> width 6; query head 3 maps to kv_head 1.
    v = torch.arange(2 * 6, dtype=torch.float32).reshape(1, 2, 6)
    sliced = _extract_head_values(v, None, head=3, n_heads=4, head_dim=3)
    torch.testing.assert_close(sliced, v.reshape(1, 2, 2, 3)[:, :, 1, :])

    # Fused QKV: part selects the last 6 channels.
    fused = torch.cat([torch.zeros(1, 2, 12), v], dim=-1)
    sliced_fused = _extract_head_values(fused, slice(12, 18), head=0, n_heads=4, head_dim=3)
    torch.testing.assert_close(sliced_fused, v.reshape(1, 2, 2, 3)[:, :, 0, :])


@torch.no_grad()
def test_patching_real_attention_pattern_reproduces_unpatched_logits(runner):
    enc = runner.encode("the quick brown fox jumps")
    clean = runner.forward(enc)
    real = runner.attention_patterns(enc, 0)[0, 1]
    # Double-precision pattern is cast to value dtype; reproduces clean logits.
    with patch_attention_pattern(runner, 0, 1, real.double()):
        patched = runner.forward(enc)
    torch.testing.assert_close(patched, clean, atol=1e-5, rtol=1e-5)
    assert downstream_kl(patched[0], clean[0], 0) < 1e-6

    # 3D batched pattern with a different distribution changes logits:
    alt = torch.tensor(run_program(BUILTINS["first_token"], ["a"] * enc["input_ids"].shape[1]))
    with patch_attention_pattern(runner, 0, 1, alt.unsqueeze(0)):
        changed = runner.forward(enc)
    assert downstream_kl(changed[0], clean[0], 0) > 0.0


def test_patch_attention_pattern_errors(runner, monkeypatch):
    pat = torch.eye(3)
    with (
        pytest.raises(IndexError, match="out of range"),
        patch_attention_pattern(runner, 0, 99, pat),
    ):
        pass
    monkeypatch.setattr(
        "openinterpretability.harness.patching.head_program._qkv_modules", lambda _b, _n: None
    )
    with (
        pytest.raises(ArchitectureNotSupportedError, match="QKV projections"),
        patch_attention_pattern(runner, 0, 0, pat),
    ):
        pass


def test_evaluate_head_program_on_tiny_gpt2(runner):
    report = evaluate_head_program(
        runner,
        layer=0,
        head=1,
        source=BUILTINS["previous_token"],
        texts=["x", "the quick brown fox", "alice gave bob a book"],
        model_name="tiny-gpt2",
        program_name="previous_token",
    )
    assert report.model_name == "tiny-gpt2"
    assert (report.layer, report.head_idx) == (0, 1)
    assert report.texts_evaluated == 2
    assert len(report.per_text) == 2
    assert 0.0 <= report.mean_iou <= 1.0
    assert 0.0 <= report.mean_uniform_iou <= 1.0
    assert 0.0 <= report.mean_first_token_iou <= 1.0
    assert report.mean_kl_program >= 0.0
    assert report.mean_kl_zero_ablation > 0.0
    assert report.kl_recovery == pytest.approx(
        1.0 - report.mean_kl_program / report.mean_kl_zero_ablation, abs=1e-5
    )

    # Error paths: no tokenizer, no multi-token texts
    no_tok = NeuronHookRunner(runner.model, tokenizer=None)
    with pytest.raises(ValueError, match="requires a tokenizer"):
        evaluate_head_program(no_tok, 0, 0, BUILTINS["uniform"], ["a b"])
    with pytest.raises(ValueError, match="at least 2 tokens"):
        evaluate_head_program(runner, 0, 0, BUILTINS["uniform"], ["one"])


def test_evaluate_head_program_aggregation_rounding_and_zero_kl(runner, monkeypatch):
    rows = [
        HeadProgramTextScore(
            tokens=4,
            iou=0.25,
            uniform_iou=0.1,
            first_token_iou=0.2,
            kl_program=0.1234561,
            kl_zero_ablation=0.2345671,
            kl_uniform=0.3456781,
            ppl_change_pct_program=1.23451,
            ppl_change_pct_zero_ablation=2.34561,
        ),
        HeadProgramTextScore(
            tokens=4,
            iou=0.75,
            uniform_iou=0.3,
            first_token_iou=0.4,
            kl_program=0.1234562,
            kl_zero_ablation=0.2345672,
            kl_uniform=0.3456782,
            ppl_change_pct_program=1.23452,
            ppl_change_pct_zero_ablation=2.34562,
        ),
    ]
    it = iter(rows)
    monkeypatch.setattr(
        "openinterpretability.harness.patching.head_program._score_one_text",
        lambda *_a, **_kw: next(it),
    )
    report = evaluate_head_program(runner, 0, 0, BUILTINS["uniform"], ["a b", "c d"])
    assert report.program_name == "custom"
    assert report.mean_kl_program == 0.123456
    assert report.mean_kl_zero_ablation == 0.234567
    assert report.mean_kl_uniform == 0.345678
    assert report.mean_ppl_change_pct_program == 1.2345
    assert report.mean_ppl_change_pct_zero_ablation == 2.3456

    zero_report = HeadProgramReport(
        model_name="m",
        layer=0,
        head_idx=0,
        program_name="p",
        texts_evaluated=1,
        mean_iou=1.0,
        mean_uniform_iou=0.5,
        mean_first_token_iou=0.5,
        mean_kl_program=0.0,
        mean_kl_zero_ablation=0.0,
        mean_kl_uniform=0.0,
        kl_recovery=None,
        mean_ppl_change_pct_program=0.0,
        mean_ppl_change_pct_zero_ablation=0.0,
        per_text=[rows[0]],
    )
    assert "recovery n/a" in _format_summary(zero_report)


def test_perplexity_helpers():
    logits = torch.zeros(1, 3, 4)
    ids = torch.tensor([[0, 1, 2]])
    assert _perplexity(logits, ids) == pytest.approx(4.0, rel=1e-5)
    assert _ppl_change_pct(10.0, 12.5) == pytest.approx(25.0)


# -- CLI tests ---------------------------------------------------------------


def test_cli_head_program_builtin_and_program_file(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "openinterpretability.cli_head_program._load_runner",
        lambda *_a, **_kw: runner,
    )
    out_path = tmp_path / "out" / "report.json"
    cli_runner = CliRunner()
    res = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "tiny-gpt2",
            "--layer",
            "0",
            "--head",
            "0",
            "--builtin",
            "previous_token",
            "--text",
            "the cat sat on the mat",
            "--out",
            str(out_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "tiny-gpt2 L0/H0 — previous_token (1 texts)" in res.output
    assert "IoU:" in res.output and "KL:" in res.output and "PPL:" in res.output
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["program_name"] == "previous_token"
    assert saved["texts_evaluated"] == 1

    prog_file = tmp_path / "prog.py"
    prog_file.write_text(BUILTINS["first_token"], encoding="utf-8")
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("\nhello world today\n\nfoo bar baz\n", encoding="utf-8")
    res2 = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "tiny-gpt2",
            "--layer",
            "1",
            "--head",
            "0",
            "--program",
            str(prog_file),
            "--corpus",
            str(corpus_file),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "prog.py (2 texts)" in res2.output

    # Default texts path
    res3 = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "tiny-gpt2",
            "--layer",
            "0",
            "--head",
            "0",
            "--builtin",
            "uniform",
        ],
    )
    assert res3.exit_code == 0, res3.output
    assert "(4 texts)" in res3.output


def test_cli_head_program_usage_errors(tmp_path):
    cli_runner = CliRunner()
    # Neither --program nor --builtin
    r1 = cli_runner.invoke(cli, ["head-program", "--model", "m", "--layer", "0", "--head", "0"])
    assert r1.exit_code != 0 and "exactly one of --program or --builtin" in r1.output

    # Both --program and --builtin
    prog = tmp_path / "p.py"
    prog.write_text(BUILTINS["uniform"], encoding="utf-8")
    r2 = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "m",
            "--layer",
            "0",
            "--head",
            "0",
            "--program",
            str(prog),
            "--builtin",
            "uniform",
        ],
    )
    assert r2.exit_code != 0 and "exactly one of --program or --builtin" in r2.output

    # Both --text and --corpus
    empty = tmp_path / "empty.txt"
    empty.write_text("\n   \n", encoding="utf-8")
    r3 = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "m",
            "--layer",
            "0",
            "--head",
            "0",
            "--builtin",
            "uniform",
            "--text",
            "a b",
            "--corpus",
            str(empty),
        ],
    )
    assert r3.exit_code != 0
    assert "Error: pass either --text or --corpus, not both\n" in r3.output

    # Empty corpus
    r4 = cli_runner.invoke(
        cli,
        [
            "head-program",
            "--model",
            "m",
            "--layer",
            "0",
            "--head",
            "0",
            "--builtin",
            "uniform",
            "--corpus",
            str(empty),
        ],
    )
    assert r4.exit_code != 0 and "no non-empty lines" in r4.output
