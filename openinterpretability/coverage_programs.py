"""Run explanation-derived Python programs as coverage simulators (#15129).

Each VERIFIED pole gets a prefix-only ``predict(tokens: list[str]) -> float | bool``
function written from its explanation alone. Every program runs in an isolated child
process with restricted imports, no network access and a time limit.

Two nulls from Ivanitskiy, Hu and Sharkey (2026) test whether predicted token
positions matter:

1. Within-window shuffle: permute each pole's predicted scores inside each window.
2. Rate-matched random token set: fire on a random vocabulary subset whose fit-set
   frequency matches the program's firing rate.
"""

from __future__ import annotations

import ast
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch

from openinterpretability.coverage_simulation import pole_name

ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "functools",
        "itertools",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "unicodedata",
    }
)
DEFAULT_TIMEOUT = 10.0
SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
SANDBOX_PROFILE = "(version 1)(allow default)(deny network*)(deny file-write*)"

_WORKER_SOURCE = """
import json
import math
import sys
import types

try:
    import resource

    limit = max(1, int(sys.argv[1]))
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass

ALLOWED = frozenset(json.loads(sys.argv[2]))
PROXIES = {}
for _mod_name in sorted(ALLOWED):
    _mod = __import__(_mod_name)
    PROXIES[_mod_name] = types.SimpleNamespace(
        **{
            k: v
            for k, v in vars(_mod).items()
            if not k.startswith("_") and not isinstance(v, types.ModuleType)
        }
    )


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in PROXIES:
        raise ImportError(f"import blocked: {name}")
    return PROXIES[name]


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def _to_score(value):
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and not math.isnan(value) and not math.isinf(value):
        return min(1.0, max(0.0, float(value)))
    raise ValueError(f"predict must return bool or finite float, got {value!r}")


payload = json.loads(sys.stdin.read())
code = compile(payload["source"], "<pole_program>", "exec")
_exec_pending = True


def _audit(event, args):
    global _exec_pending
    if _exec_pending and event == "exec" and args == (code,):
        _exec_pending = False
        return
    raise PermissionError(f"operation blocked: {event}")


sys.addaudithook(_audit)
ns = {"__builtins__": SAFE_BUILTINS}
exec(code, ns)
predict = ns.get("predict")
if not callable(predict):
    raise ValueError("program must define a callable predict(tokens)")

rows = []
for window in payload["windows"]:
    row = []
    for idx in range(len(window)):
        row.append(_to_score(predict(window[: idx + 1])))
    rows.append(row)
sys.stdout.write(json.dumps(rows))
"""


def _validate_source(source: str) -> None:
    """Reject disallowed imports and dunder access before executing ``source``.

    Args:
        source: Python source text for one pole program.

    Raises:
        ValueError: When ``source`` has invalid syntax, blocked imports or dunder access.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        raise ValueError(f"program failed: {err}") from err
    # Walk every node so disallowed imports and dunder lookups fail before running.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise ValueError(f"import blocked: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS:
                raise ValueError(f"import blocked: {node.module or '.'}")
        elif isinstance(node, ast.Attribute) and "__" in node.attr:
            raise ValueError(f"attribute blocked: {node.attr}")
        elif isinstance(node, ast.Name) and "__" in node.id:
            raise ValueError(f"name blocked: {node.id}")


def _sandbox_command(timeout: float) -> list[str]:
    """Build the isolated subprocess command with network denial when available.

    Args:
        timeout: Wall-clock and CPU timeout in seconds.

    Returns:
        Command argv list for :func:`subprocess.run`.
    """
    cpu_limit = str(max(1, int(timeout)))
    allowed = json.dumps(sorted(ALLOWED_IMPORTS))
    cmd = [sys.executable, "-I", "-c", _WORKER_SOURCE, cpu_limit, allowed]
    if SANDBOX_EXEC.is_file():
        return [str(SANDBOX_EXEC), "-p", SANDBOX_PROFILE, *cmd]
    return cmd


def run_program(
    source: str,
    windows: Sequence[Sequence[str]],
    timeout: float = DEFAULT_TIMEOUT,
) -> torch.Tensor:
    """Run one prefix-only pole program in a sandbox over token windows.

    Args:
        source: Python source defining ``predict(tokens: list[str]) -> float | bool``.
        windows: Decoded token strings for each window.
        timeout: Maximum wall-clock runtime in seconds.

    Returns:
        A ``[windows, tokens]`` float32 tensor with scores clamped to ``[0.0, 1.0]``.

    Raises:
        TimeoutError: The program exceeded ``timeout`` seconds.
        ValueError: The program failed, used a blocked import or returned a bad value.

    >>> run_program("def predict(tokens): return tokens[-1] == 'a'", [["a", "b"]]).tolist()
    [[1.0, 0.0]]
    """
    _validate_source(source)
    # Run the worker with an empty environment and temporary directory.
    payload = json.dumps({"source": source, "windows": [list(w) for w in windows]})
    try:
        with tempfile.TemporaryDirectory() as workdir:
            proc = subprocess.run(
                _sandbox_command(timeout),
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=workdir,
                env={},
            )
    except subprocess.TimeoutExpired as err:
        raise TimeoutError(f"program timed out after {timeout}s") from err
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines()
        msg = detail[-1] if detail else f"exit code {proc.returncode}"
        raise ValueError(f"program failed: {msg}")
    return torch.tensor(json.loads(proc.stdout))


def program_scores(
    folder: Path,
    layer: int,
    explanations: dict,
    windows: Sequence[Sequence[str]],
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[tuple[int, str], tuple[torch.Tensor, float]]:
    """Run every VERIFIED pole program in ``layer`` and return its scores and peak.

    Args:
        folder: Directory containing ``L<layer>-N<idx>-<pole>.json`` program files.
        layer: Zero-based MLP layer index.
        explanations: Mapping from :func:`verified_explanations`.
        windows: Decoded token strings for each test window.
        timeout: Maximum wall-clock runtime per program in seconds.

    Returns:
        Mapping ``{(neuron_idx, pole): (scores, max_activation)}``.

    Raises:
        ValueError: A pole lacks ``max_activation``, its file is missing or it fails.
    """
    out: dict[tuple[int, str], tuple[torch.Tensor, float]] = {}
    for (lay, idx, pole), (_, peak) in sorted(explanations.items()):
        if lay != layer:
            continue
        name = pole_name(lay, idx, pole)
        if peak is None:
            raise ValueError(f"{name}: the record has no max_activation")
        path = folder / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"{path}: no program")
        source = json.loads(path.read_text())["source"]
        out[(idx, pole)] = (run_program(source, windows, timeout=timeout), float(peak))
    return out


def assemble_layer(
    pole_scores: dict[tuple[int, str], tuple[torch.Tensor, float]],
    shape: tuple[int, int, int],
) -> torch.Tensor:
    """Scale and sign per-pole scores into a ``[windows, tokens, width]`` tensor.

    Args:
        pole_scores: Mapping ``{(neuron_idx, pole): (scores, max_activation)}``.
        shape: Target ``(windows, tokens, width)`` tensor shape.

    Returns:
        A float32 tensor with positive poles added and negative poles subtracted.

    >>> scores = {(0, "positive"): (torch.tensor([[0.5, 0.0]]), 4.0)}
    >>> assemble_layer(scores, (1, 2, 2)).tolist()
    [[[2.0, 0.0], [0.0, 0.0]]]
    """
    out = torch.zeros(shape)
    for (idx, pole), (scores, peak) in sorted(pole_scores.items()):
        scaled = scores * peak
        out[..., idx] += scaled if pole == "positive" else -scaled
    return out


def shuffle_within_windows(
    pole_scores: dict[tuple[int, str], tuple[torch.Tensor, float]],
    shape: tuple[int, int, int],
    seed: int,
) -> torch.Tensor:
    """Permute each pole's predicted scores independently inside every window.

    Args:
        pole_scores: Mapping ``{(neuron_idx, pole): (scores, max_activation)}``.
        shape: Target ``(windows, tokens, width)`` tensor shape.
        seed: Random seed for within-window permutations.

    Returns:
        A float32 ``[windows, tokens, width]`` tensor with shuffled token alignment.

    >>> scores = {(0, "positive"): (torch.tensor([[1.0, 0.0, 0.0]]), 2.0)}
    >>> float(shuffle_within_windows(scores, (1, 3, 1), seed=0).sum())
    2.0
    """
    n_windows, n_tokens, _ = shape
    gen = torch.Generator().manual_seed(seed)
    shuffled: dict[tuple[int, str], tuple[torch.Tensor, float]] = {}
    for key, (scores, peak) in sorted(pole_scores.items()):
        rows = [scores[w, torch.randperm(n_tokens, generator=gen)] for w in range(n_windows)]
        shuffled[key] = (torch.stack(rows), peak)
    return assemble_layer(shuffled, shape)


def match_token_set(counts: dict[int, int], total: int, rate: float, seed: int) -> set[int]:
    """Draw a random token subset whose empirical frequency best matches ``rate``.

    Args:
        counts: Mapping from token ID to its frequency in the fit windows.
        total: Total token count in the fit windows.
        rate: Target firing rate in ``[0.0, 1.0]``.
        seed: Random seed for ordering candidate token IDs.

    Returns:
        Selected token IDs.

    >>> match_token_set({1: 5, 2: 5}, total=10, rate=0.5, seed=0) in ({1}, {2})
    True
    """
    if rate <= 0.0 or total <= 0:
        return set()
    items = sorted(counts.items())
    random.Random(seed).shuffle(items)
    chosen: set[int] = set()
    acc = 0
    for tok_id, count in items:
        if abs((acc + count) / total - rate) < abs(acc / total - rate):
            chosen.add(tok_id)
            acc += count
    return chosen


def random_token_set_layer(
    pole_scores: dict[tuple[int, str], tuple[torch.Tensor, float]],
    fit_ids: torch.Tensor,
    test_ids: torch.Tensor,
    width: int,
    seed: int,
) -> torch.Tensor:
    """Build a rate-matched random-token-set null layer from fit-window frequencies.

    Args:
        pole_scores: Mapping ``{(neuron_idx, pole): (scores, max_activation)}``.
        fit_ids: Fit-window token IDs of shape ``[fit_windows, tokens]``.
        test_ids: Test-window token IDs of shape ``[test_windows, tokens]``.
        width: Number of MLP neurons in the layer.
        seed: Base random seed for drawing each pole's token subset.

    Returns:
        A float32 ``[test_windows, tokens, width]`` null activation tensor.

    Examples:
        >>> s = {(0, "positive"): (torch.tensor([[1.0, 0.0]]), 2.0)}
        >>> fit = torch.tensor([[10, 20]])
        >>> float(random_token_set_layer(s, fit, fit, width=1, seed=0).sum())
        2.0
    """
    counts = dict(Counter(fit_ids.reshape(-1).tolist()))
    total = int(fit_ids.numel())
    null_scores: dict[tuple[int, str], tuple[torch.Tensor, float]] = {}
    for offset, (key, (scores, peak)) in enumerate(sorted(pole_scores.items())):
        fired = scores > 0
        rate = float(fired.float().mean().item())
        if rate == 0.0:
            null_scores[key] = (torch.zeros_like(scores), peak)
            continue
        amp = float(scores[fired].mean().item())
        chosen = match_token_set(counts, total, rate, seed + offset)
        mask = torch.isin(test_ids, torch.tensor(sorted(chosen)))
        null_scores[key] = (mask.float() * amp, peak)
    return assemble_layer(null_scores, (*test_ids.shape, width))
