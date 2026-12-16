"""CI's "Lint and tests" job runs every command of ``make lint`` (#5540).

The CI job lists its lint commands itself, in named steps. Without this test, a command
added to ``make lint`` can stay out of CI. Then a pull request passes CI, and ``make lint``
fails on main. That happened with ``scripts/check_old_name.py`` and with vulture.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
MAKEFILE = ROOT / "labinacan.mk"
CI = ROOT / ".github" / "workflows" / "labinacan-ci.yml"
# The make variables that the CI job spells another way.
SPELLINGS = {
    "$(PACKAGES)": "$(make -s packages)",
    "$(MAKE) --no-print-directory": "make",
    "$(MAKE)": "make",
}
PROJECT_LINT = re.compile(r"^\$\(if \$\(PROJECT_LINT\),(.*)\)$")


def recipes(text: str) -> dict[str, list[str]]:
    """Read the recipe of each target in a makefile.

    Args:
        text: The makefile.

    Returns:
        The commands of each target, by the target's name.
    """
    found: dict[str, list[str]] = {}
    target = None
    for line in text.splitlines():
        rule = re.match(r"^([\w-]+):(?!=)", line)
        if rule:
            target = rule.group(1)
            found[target] = []
        elif line.startswith("\t") and target is not None:
            found[target].append(line.strip())
        elif line.strip() and not line.startswith("#"):
            target = None
    return found


def normal(command: str) -> str:
    """Write a command as the CI job writes it.

    Args:
        command: One command, from a recipe or from a CI step.

    Returns:
        The command with no ``uv run``, with ``python`` for ``python3``, and with the CI
        spelling of each make variable.
    """
    command = command.strip()
    project = PROJECT_LINT.match(command)
    if project:
        command = project.group(1).replace("$(PROJECT_LINT)", "project-lint")
    for variable, spelling in SPELLINGS.items():
        command = command.replace(variable, spelling)
    command = re.sub(r"^uv run ", "", command)
    return re.sub(r"^python3 ", "python ", command)


def ci_commands(workflow: dict) -> list[str]:
    """Read the commands that the "Lint and tests" job runs.

    Args:
        workflow: The CI workflow, as YAML reads it.

    Returns:
        Each line of each ``run`` of the job, as ``normal`` writes it.
    """
    steps = workflow["jobs"]["tests"]["steps"]
    lines = [line for step in steps for line in step.get("run", "").splitlines()]
    return [normal(line) for line in lines if line.strip()]


def missing(target: str, makefile: dict[str, list[str]], ci: list[str]) -> list[str]:
    """Find the commands of a target that the CI job doesn't run.

    Args:
        target: The make target.
        makefile: The recipes, as ``recipes`` reads them.
        ci: The CI job's commands, as ``ci_commands`` reads them.

    Returns:
        Each command that no CI line starts with. A ``make <target>`` line counts as run
        when CI runs ``make <target>``, or when CI runs each command of that target.
    """
    left = []
    for command in makefile[target]:
        command = normal(command)
        if any(line.startswith(command) for line in ci):
            continue
        sub = re.fullmatch(r"make ([\w-]+)", command)
        if sub and sub.group(1) in makefile and not missing(sub.group(1), makefile, ci):
            continue
        left.append(command)
    return left


@pytest.fixture(scope="module")
def makefile() -> dict[str, list[str]]:
    return recipes(MAKEFILE.read_text(encoding="utf-8"))


def test_ci_runs_every_lint_command(makefile):
    ci = ci_commands(yaml.safe_load(CI.read_text(encoding="utf-8")))
    assert makefile["lint"], "labinacan.mk has no lint recipe"
    assert missing("lint", makefile, ci) == []


def test_a_command_that_ci_leaves_out_is_found(makefile):
    workflow = yaml.safe_load(CI.read_text(encoding="utf-8"))
    for step in workflow["jobs"]["tests"]["steps"]:
        if step.get("run", "").strip() == "make vulture":
            step["run"] = "true"
    assert missing("lint", makefile, ci_commands(workflow)) == ["make vulture"]


def test_a_target_counts_as_run_when_ci_runs_its_commands():
    makefile = {"lint": ["$(MAKE) typecheck", "$(MAKE) shell"], "typecheck": ["uv run mypy"]}
    makefile["shell"] = ["$(SHELLCHECK) $(SHELL_PATHS)"]
    ci = [normal(line) for line in ("mypy", "make shell SHELLCHECK=shellcheck")]
    assert missing("lint", makefile, ci) == []
    assert missing("lint", makefile, ["make shell"]) == ["make typecheck"]


def test_the_ci_spelling_of_make_variables():
    assert normal("\tuv run interrogate $(PACKAGES) scripts") == (
        "interrogate $(make -s packages) scripts"
    )
    assert normal("python3 scripts/x.py") == "python scripts/x.py"
    line = "$(if $(PROJECT_LINT),$(MAKE) --no-print-directory $(PROJECT_LINT))"
    assert normal(line) == "make project-lint"


def test_the_recipes_of_a_makefile():
    text = "X := 1\n# note\nlint:\n\tuv run a\n\tb\n\nother: lint\n\tc\nY = 2\n\td\n"
    assert recipes(text) == {"lint": ["uv run a", "b"], "other": ["c"]}
