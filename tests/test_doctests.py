"""Every public function and method has a doctest, or is listed (#5356).

A public function is one whose name has no leading underscore, in a module outside a
private (``_``) path. Its docstring must hold a ``>>>`` example, which pytest runs
(``--doctest-modules``). pytest finds no example on a Click command, which is an object and
not a function, so a test here runs those. Two lists in ``scripts/`` hold the rest:

- ``doctests_baseline.txt``: module files that still have public functions with no doctest.
  It only shrinks. A listed file that now passes fails, so delete its line.
- ``doctests_exempt.txt``: single functions that can't run offline, each with a reason. Those
  of ``harness/`` are in ``doctests_exempt_harness.txt``.
"""

import ast
import doctest
import importlib
from pathlib import Path

import click
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (ROOT / "openinterpretability",)  # labinacan's doctests run in its own repo (#7003)
# mutmut runs the tests from its copy, mutants/, whose modules hold its generated functions.
pytestmark = pytest.mark.skipif(ROOT.name == "mutants", reason="mutmut's copy of the package")
BASELINE = ROOT / "scripts" / "doctests_baseline.txt"
EXEMPT = sorted((ROOT / "scripts").glob("doctests_exempt*.txt"))


def _lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [line.split()[0] for line in text.splitlines() if line.strip() and line[0] != "#"]


def _exempt() -> list[str]:
    return [line for path in EXEMPT for line in _lines(path)]


def missing(path: Path, source: str) -> list[str]:
    """``path::Qualified.name`` of each public function in ``source`` with no doctest."""
    found = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(child) or ""
                if not child.name.startswith("_") and ">>>" not in doc:
                    found.append(f"{path}::{prefix}{child.name}")
            elif isinstance(child, ast.ClassDef) and not child.name.startswith("_"):
                visit(child, f"{prefix}{child.name}.")

    visit(ast.parse(source), "")
    return found


def every_missing() -> dict[str, list[str]]:
    """Each public module file's functions with no doctest, by file."""
    out = {}
    for path in sorted(p for package in PACKAGES for p in package.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part.startswith("_") and part != "__init__.py" for part in rel.parts):
            continue
        found = missing(rel, path.read_text(encoding="utf-8"))
        if found:
            out[str(rel)] = found
    return out


def test_every_public_function_has_a_doctest_or_is_listed():
    exempt, listed = set(_exempt()), set(_lines(BASELINE))
    gaps = {f: [n for n in names if n not in exempt] for f, names in every_missing().items()}
    gaps = {f: names for f, names in gaps.items() if names}
    new = sorted(n for f, names in gaps.items() if f not in listed for n in names)
    stale = sorted(listed - set(gaps))
    assert not new, f"write a doctest (see the commenting skill): {new[:10]}"
    assert not stale, f"these files have every doctest now; delete their lines: {stale}"


def test_a_new_undocumented_function_is_found():
    shown = 'def shown():\n    """Shown.\n\n    >>> 1\n    1\n    """\n'
    plain = 'def plain():\n    """No."""\n'
    box = "class Box:\n    def open(self):\n        pass\n\n    def _hidden(self):\n        pass\n"
    source = "\n".join((shown, plain, box))
    assert missing(Path("m.py"), source) == ["m.py::plain", "m.py::Box.open"]


def test_every_exemption_names_a_real_function():
    names = {n for found in every_missing().values() for n in found}
    for line in _exempt():
        assert line in names, f"{line} has a doctest now or no longer exists"


def command_examples() -> list:
    """Each Click command of the package whose docstring has an example, with its module."""
    found = []
    for path in sorted((ROOT / "openinterpretability").glob("cli*.py")):
        module = importlib.import_module(f"openinterpretability.{path.stem}")
        for name, value in vars(module).items():
            run = value.callback if isinstance(value, click.Command) else None
            # A module also holds the commands it imports: run each one in its own module only.
            if run and run.__module__ == module.__name__ and ">>>" in (run.__doc__ or ""):
                found.append(pytest.param(module, run, id=f"{path.stem}.{name}"))
    return found


def failures(function, names: dict) -> str:
    """The doctest report of ``function``'s examples, empty when each one passes."""
    flags = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS  # as doctest_optionflags
    test = doctest.DocTestParser().get_doctest(function.__doc__, names, function.__name__, None, 0)
    report = []
    doctest.DocTestRunner(optionflags=flags).run(test, out=report.append)
    return "".join(report)


@pytest.mark.parametrize(("module", "run"), command_examples())
def test_a_commands_examples_pass(module, run, request):
    report = failures(run, {**vars(module), "getfixture": request.getfixturevalue})
    assert not report, report


def test_a_wrong_example_is_reported():
    def wrong():
        """Wrong.

        >>> 1 + 1
        3
        """

    assert "Expected:\n    3\nGot:\n    2" in failures(wrong, {})
