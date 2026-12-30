"""Each template that another template names exists in the build's loader (#15584)."""

from pathlib import Path

from jinja2 import meta

import openinterpretability.builder
from openinterpretability.builder.compiler import _environment

TEMPLATES = Path(openinterpretability.builder.__file__).parent / "templates"


def test_every_template_reference_resolves():
    env = _environment()
    used = {}
    for path in TEMPLATES.rglob("*.html"):
        name = path.relative_to(TEMPLATES).as_posix()
        for target in meta.find_referenced_templates(env.parse(path.read_text(encoding="utf-8"))):
            used.setdefault(target, name)
    assert "units/_experiment.html" in used  # the subfolders are read too
    known = set(env.list_templates())
    assert {target: name for target, name in used.items() if target not in known} == {}
