"""The pre-commit hooks are steps of `make lint` (.pre-commit-config.yaml, #3182)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def lint_steps() -> set[str]:
    """The commands of the `lint` target in labinacan.mk."""
    text = (ROOT / "labinacan.mk").read_text()
    body = re.search(r"^lint:\n((?:\t.*\n)+)", text, re.M)
    assert body, "labinacan.mk has no lint target"
    return {line.strip() for line in body.group(1).splitlines()}


def test_each_hook_is_a_step_of_make_lint():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = [h for repo in config["repos"] for h in repo["hooks"]]
    assert hooks
    steps = lint_steps()
    for hook in hooks:
        assert hook["entry"] in steps, f"{hook['id']}: not a step of make lint"
        assert hook["pass_filenames"] is False  # each step checks the whole repository
