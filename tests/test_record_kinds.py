"""One list of the record kinds that CI reproduces, read everywhere (#4792)."""

import subprocess
import sys
from pathlib import Path

from openinterpretability.core.record_kinds import (
    RECORD_KINDS,
    REPRODUCIBLE,
    record_model_slug,
    reproducible,
)

ROOT = Path(__file__).resolve().parents[1]


def test_running_the_module_prints_the_reproducible_prefixes():
    out = subprocess.run(
        [sys.executable, str(ROOT / "openinterpretability/core/record_kinds.py")],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert out.split() == list(REPRODUCIBLE) == [
        "wiki/experiments/", "wiki/circuits/", "wiki/explanations/", "wiki/fixes/"
    ]  # fmt: skip


def test_the_workflows_read_the_list_not_their_own():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    merge = (ROOT / ".github/workflows/auto-merge.yml").read_text()
    assert "python3 openinterpretability/core/record_kinds.py" in ci
    assert "-- wiki/experiments |" not in ci
    # auto-merge.yml reads the rule that pyproject.toml names (#6992).
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert 'auto_merge_rule = "openinterpretability/core/record_kinds.py:reproducible"' in pyproject
    assert "auto_merge_rule" in merge
    assert "^wiki/experiments/" not in merge


def test_every_wiki_record_kind_is_listed_and_documented():
    wiki = {p.name for p in (ROOT / "wiki").iterdir() if p.is_dir()}
    listed = {k.prefix.split("/")[1] for k in RECORD_KINDS}
    assert wiki <= listed | {"pending"}, f"unlisted record folders: {wiki - listed}"
    protocol = (ROOT / "docs/PROTOCOL.md").read_text()
    assert all(f"`{k.prefix}`" in protocol for k in RECORD_KINDS)
    assert reproducible("wiki/experiments/m/L1/N2-positive/1.json")
    assert reproducible("wiki/experiments/m/L1/N2-positive/1.md")
    assert reproducible("wiki/experiments/m/L1/N2-positive/1.json.sig")
    assert not reproducible("wiki/experiments/m/L1/N2-positive/notes.txt")
    assert not reproducible("wiki/experiments/m/README.md")
    assert reproducible("wiki/explanations/m/abc/1.json")  # since #4793
    assert not reproducible("wiki/explanations/m/abc/1.md")
    assert reproducible("wiki/circuits/m/abc/1.json")  # since #4314
    assert not reproducible("wiki/circuits/m/abc/1.md")


def test_the_module_run_as_a_script_in_this_process_prints_the_prefixes(capsys):
    # The subprocess test above is not measured by coverage, so run it here too.
    import runpy

    runpy.run_path(str(ROOT / "openinterpretability/core/record_kinds.py"), run_name="__main__")
    assert capsys.readouterr().out.split() == list(REPRODUCIBLE)


def test_record_model_slug_extracts_directory_for_reproducible_records():
    assert record_model_slug("wiki/experiments/Qwen--Qwen2.5-3B/L0/N1-positive/1.json") == (
        "Qwen--Qwen2.5-3B"
    )
    assert record_model_slug(Path("wiki/explanations/Qwen--Qwen2.5-3B/abc/1.json")) == (
        "Qwen--Qwen2.5-3B"
    )
    assert record_model_slug("wiki/experiments/m/1.json") == "m"
    assert record_model_slug("wiki/fixes/EleutherAI--pythia-70m/abc/1.json") == (
        "EleutherAI--pythia-70m"
    )
    assert (
        record_model_slug(
            "/work/experiments/repo/wiki/explanations/openai-community--gpt2/a/1.json"
        )
        == "openai-community--gpt2"
    )
    assert record_model_slug("wiki/experiments/stray.json") is None
    assert record_model_slug("wiki/other/experiments") is None
    assert record_model_slug("r.json") is None
    assert record_model_slug("wiki/circuits/m/a/1.json") == "m"  # since #4314
    assert record_model_slug("wiki/answers/m/a/1.json") is None
