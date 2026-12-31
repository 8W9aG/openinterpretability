"""No new sibling-module import cycle enters the package, past the ratchet baseline (#16384)."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import_cycles = importlib.import_module("check_import_cycles")


def _write_pkg(root: Path, files: dict[str, str]) -> list[str]:
    """Write ``files`` under ``root`` and return their sorted relative paths."""
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return sorted(files)


def test_the_repository_matches_its_baseline():
    graphs = import_cycles.sibling_graphs(ROOT, import_cycles.tracked_python(ROOT))
    now = import_cycles.find_cycles(graphs)
    problems = import_cycles.compare(now, import_cycles.read_baseline())
    assert not problems, f"{problems}; see python3 scripts/check_import_cycles.py --update"


def test_acyclic_and_ancestor_descendant_imports_have_no_cycles(tmp_path):
    paths = _write_pkg(
        tmp_path,
        {
            "p/__init__.py": "from .a import x\n",
            "p/a.py": "import os\nimport p\nfrom p.b import y\nx = y\n",
            "p/b.py": "from p import b\ny = 1\n",
        },
    )
    graphs = import_cycles.sibling_graphs(tmp_path, paths)
    assert import_cycles.find_cycles(graphs) == {}


def test_direct_indirect_lazy_and_type_checking_cycles_are_detected(tmp_path):
    paths = _write_pkg(
        tmp_path,
        {
            "p/__init__.py": "",
            "p/a.py": "def f():\n    import p.b\n",
            "p/b.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from . import c\n",
            "p/c.py": "from .a import f\n",
            "p/d.py": "from .e import *\n",
            "p/e.py": "from .d import something\n",
        },
    )
    graphs = import_cycles.sibling_graphs(tmp_path, paths)
    assert import_cycles.find_cycles(graphs) == {
        "p": [frozenset({"a", "b", "c"}), frozenset({"d", "e"})]
    }


def test_cross_subpackage_imports_lift_to_common_parent(tmp_path):
    paths = _write_pkg(
        tmp_path,
        {
            "p/__init__.py": "",
            "p/sub1/__init__.py": "",
            "p/sub1/x.py": "from ..sub2.y import val\n",
            "p/sub2/__init__.py": "",
            "p/sub2/y.py": "from p.sub1 import x\nval = 1\n",
        },
    )
    graphs = import_cycles.sibling_graphs(tmp_path, paths)
    assert import_cycles.find_cycles(graphs) == {"p": [frozenset({"sub1", "sub2"})]}


def test_relative_import_edge_cases():
    assert import_cycles._relative_base("p.a", False, 1) == "p"
    assert import_cycles._relative_base("p.sub", True, 1) == "p.sub"
    assert import_cycles._relative_base("p.sub", True, 2) == "p"
    assert import_cycles._relative_base("p.a", False, 2) is None
    assert import_cycles._relative_base("p.a", False, 5) is None
    assert import_cycles._lift_to_siblings("a.x", "b.y") is None
    assert import_cycles._lift_to_siblings("p", "p.a") is None
    assert import_cycles._lift_to_siblings("p.a", "p") is None
    node = ast.ImportFrom(module=None, names=[ast.alias(name="x")], level=0)
    assert import_cycles._from_import_names(node, "p.a", False) == []
    too_high = ast.ImportFrom(module="x", names=[ast.alias(name="y")], level=3)
    assert import_cycles._from_import_names(too_high, "p.a", False) == []


def test_compare_rejects_new_grown_merged_and_swapped_cycles():
    ab = frozenset({"a", "b"})
    cd = frozenset({"c", "d"})
    assert import_cycles.compare({"p": [ab]}, {"p": [ab]}) == []
    assert import_cycles.compare({"p": [ab]}, {}) == ["p: new import cycle (a, b); break the cycle"]
    assert import_cycles.compare({"p": [frozenset({"a", "b", "c"})]}, {"p": [ab]}) == [
        "p: import cycle grew (a, b, c; added c); break the cycle"
    ]
    assert import_cycles.compare({"p": [ab | cd]}, {"p": [ab, cd]}) == [
        "p: import cycles merged (a, b, c, d); break the cycle"
    ]
    assert import_cycles.compare({"p": [frozenset({"a", "c"})]}, {"p": [ab]}) == [
        "p: import cycle grew (a, c; added c); break the cycle",
        "p: import cycle broken (a, b); remove its line from the baseline",
    ]


def test_compare_requires_shrinking_when_cycles_shrink_split_or_break():
    abcd = frozenset({"a", "b", "c", "d"})
    ab = frozenset({"a", "b"})
    cd = frozenset({"c", "d"})
    assert import_cycles.compare({"p": [ab]}, {"p": [abcd]}) == [
        "p: import cycle shrank (a, b, c, d); update its line in the baseline"
    ]
    assert import_cycles.compare({"p": [ab, cd]}, {"p": [abcd]}) == [
        "p: import cycle shrank (a, b, c, d); update its line in the baseline"
    ]
    assert import_cycles.compare({}, {"p": [ab]}) == [
        "p: import cycle broken (a, b); remove its line from the baseline"
    ]


def test_baseline_roundtrip_and_ordering(tmp_path):
    path = tmp_path / "baseline.txt"
    assert import_cycles.read_baseline(path) == {}
    data = {
        "b": [frozenset({"x", "y"})],
        "a": [frozenset({"m", "n", "o"}), frozenset({"p", "q"})],
    }
    assert import_cycles.write_baseline(data, path) == 3
    rows = [
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    ]
    assert rows == ["a: m, n, o", "a: p, q", "b: x, y"]
    assert import_cycles.read_baseline(path) == data
    assert import_cycles.write_baseline({}, path) == 0


def _git_repo(tmp_path: Path) -> Path:
    """Create a git repository with one package cycle and one untracked file."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    pkg = tmp_path / import_cycles.PACKAGE
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text("from . import b\n", encoding="utf-8")
    (pkg / "b.py").write_text("from . import a\n", encoding="utf-8")
    (pkg / "notes.txt").write_text("not python\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    # Untracked files do not count because the check reads git-tracked files only.
    (pkg / "untracked.py").write_text("from . import a\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    return tmp_path


def test_main_fails_then_update_writes_a_passing_baseline(tmp_path, capsys):
    root = _git_repo(tmp_path)
    assert import_cycles.main([], root) == 1
    assert "openinterpretability: new import cycle (a, b)" in capsys.readouterr().out
    assert import_cycles.main(["--update"], root) == 0
    baseline = root / "scripts" / import_cycles.BASELINE.name
    assert import_cycles.read_baseline(baseline) == {import_cycles.PACKAGE: [frozenset({"a", "b"})]}
    assert baseline.read_text(encoding="utf-8").startswith("# ")
    assert import_cycles.main([], root) == 0
