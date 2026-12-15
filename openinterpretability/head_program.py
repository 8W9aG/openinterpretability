"""Executable attention-head programs, causal normalization and IoU (#3249).

Hayes, Li and Andreas (2026, arXiv:2606.19317) represent an attention head's behaviour as
a Python function mapping tokens to an attention matrix. This module runs such programs
through :class:`~openinterpretability.head_program_ast.Evaluator` and normalizes each
causal row. It also computes matrix IoU and provides six canonical head baselines.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence

from openinterpretability.head_program_ast import Evaluator, ProgramError

DEFAULT_MAX_STEPS = 200_000
ENTRY_NAME = "predict_attention"


def parse_program(source: str) -> ast.FunctionDef:
    """Parse ``source`` and return its sole ``predict_attention(tokens)`` function.

    Args:
        source: Python source code defining ``def predict_attention(tokens): ...``.

    Returns:
        The validated AST ``FunctionDef`` node.

    Raises:
        ProgramError: Syntax is invalid or ``source`` does not define exactly one
            ``predict_attention(tokens)`` function.

    Examples:
        >>> parse_program("def predict_attention(tokens):\\n    return []\\n").name
        'predict_attention'
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ProgramError(f"syntax error: {exc.msg}") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ProgramError(f"program must contain only `def {ENTRY_NAME}(tokens):`")
    fn = tree.body[0]
    args = fn.args
    if (
        fn.name != ENTRY_NAME
        or len(args.args) != 1
        or args.vararg is not None
        or args.kwarg is not None
        or args.kwonlyargs
    ):
        raise ProgramError(f"function signature must be `def {ENTRY_NAME}(tokens):`")
    return fn


def normalize_attention(matrix: Sequence[Sequence[float]], n: int) -> list[list[float]]:
    """Apply causal masking and row-stochastic normalization to an ``n × n`` matrix.

    Upper-triangular entries (``j > i``) are zeroed and negative entries are clamped to 0.
    If a row's causal entries sum to 0, it falls back to uniform attention over ``0..i``.

    Args:
        matrix: Predicted attention weights as a nested sequence of numbers.
        n: Expected sequence length (number of tokens).

    Returns:
        An ``n × n`` list of lists whose rows are causal probability distributions.

    Raises:
        ProgramError: The matrix shape is not ``n × n`` or contains non-finite values.

    Examples:
        >>> normalize_attention([[1.0, 5.0], [1.0, 1.0]], 2)
        [[1.0, 0.0], [0.5, 0.5]]
    """
    if not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes)) or len(matrix) != n:
        raise ProgramError(f"expected {n} rows, got {type(matrix).__name__}")
    out: list[list[float]] = []
    for i, row in enumerate(matrix):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != n:
            raise ProgramError(f"row {i} must have length {n}")
        causal: list[float] = []
        for j in range(i + 1):
            val = float(row[j])
            if not math.isfinite(val):
                raise ProgramError(f"non-finite weight at ({i}, {j})")
            causal.append(max(0.0, val))
        total = sum(causal)
        norm = [v / total for v in causal] if total > 0.0 else [1.0 / (i + 1)] * (i + 1)
        out.append(norm + [0.0] * (n - i - 1))
    return out


def run_program(
    source: str, tokens: Sequence[str], *, max_steps: int = DEFAULT_MAX_STEPS
) -> list[list[float]]:
    """Run an executable head program on ``tokens`` and return a causal attention matrix.

    Args:
        source: Python source defining ``def predict_attention(tokens): ...``.
        tokens: Decoded token strings for one sequence.
        max_steps: Step budget for the bounded AST interpreter.

    Returns:
        An ``n × n`` causal row-stochastic attention matrix.

    Examples:
        >>> run_program(BUILTINS["first_token"], ["a", "b"])
        [[1.0, 0.0], [1.0, 0.0]]
    """
    fn = parse_program(source)
    param = fn.args.args[0].arg
    evaluator = Evaluator({param: list(tokens)}, max_steps=max_steps)
    result = evaluator.run_body(fn.body)
    return normalize_attention(result, len(tokens))


def attention_iou(real: Sequence[Sequence[float]], predicted: Sequence[Sequence[float]]) -> float:
    """Matrix Intersection-over-Union (Hayes, Li & Andreas, 2026, Eq. 2).

    Args:
        real: Ground-truth attention matrix ``[n, n]``.
        predicted: Program-predicted attention matrix ``[n, n]``.

    Returns:
        Scalar IoU in ``[0, 1]`` (``1.0`` when both matrices are empty).

    Raises:
        ValueError: Matrix dimensions do not match.

    Examples:
        >>> attention_iou([[1.0, 0.0], [0.5, 0.5]], [[1.0, 0.0], [0.5, 0.5]])
        1.0
    """
    if len(real) != len(predicted):
        raise ValueError("attention matrices must have the same length")
    num = 0.0
    den = 0.0
    for r_row, p_row in zip(real, predicted, strict=True):
        if len(r_row) != len(p_row):
            raise ValueError("attention matrix rows must have the same length")
        for r_val, p_val in zip(r_row, p_row, strict=True):
            num += min(r_val, p_val)
            den += max(r_val, p_val)
    return 1.0 if den == 0.0 else num / den


BUILTINS: dict[str, str] = {
    "first_token": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    w = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        w[i][0] = 1.0\n"
        "    return w\n"
    ),
    "previous_token": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    w = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        w[i][i - 1 if i > 0 else 0] = 1.0\n"
        "    return w\n"
    ),
    "self_token": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    w = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        w[i][i] = 1.0\n"
        "    return w\n"
    ),
    "duplicate_token": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    w = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        found = False\n"
        "        for j in range(i):\n"
        "            if tokens[j] == tokens[i]:\n"
        "                w[i][j] = 1.0\n"
        "                found = True\n"
        "        if not found:\n"
        "            w[i][0] = 1.0\n"
        "    return w\n"
    ),
    "induction": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    w = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        found = False\n"
        "        for j in range(i - 1):\n"
        "            if tokens[j] == tokens[i]:\n"
        "                w[i][j + 1] = 1.0\n"
        "                found = True\n"
        "        if not found:\n"
        "            w[i][0] = 1.0\n"
        "    return w\n"
    ),
    "uniform": (
        "def predict_attention(tokens):\n"
        "    n = len(tokens)\n"
        "    return [[1.0 if j <= i else 0.0 for j in range(n)] for i in range(n)]\n"
    ),
}
