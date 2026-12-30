"""Tests for the answer-token line of an explanation page (_answer_token.html, #4596)."""

from __future__ import annotations

from types import SimpleNamespace

from openinterpretability.builder import compiler


def render(answer: str, position: int = -1, token_id: int | None = None) -> str:
    """Render the line for a record with these fields, and squash its whitespace."""
    inputs = SimpleNamespace(token_id=token_id) if token_id is not None else None
    r = SimpleNamespace(answer=answer, position=position, inputs=inputs)
    html = compiler._environment().get_template("explanations/_answer_token.html").render(r=r)
    return " ".join(html.split())


def test_the_leading_space_is_visible_and_the_id_shown():
    line = render(" sky", token_id=8467)
    assert '<span class="font-mono">␣sky</span> (1 token, id 8467)' in line
    assert "predicted after the prompt's last token" in line


def test_an_old_record_has_no_id():
    line = render(" days")
    assert '<span class="font-mono">␣days</span> (1 token),' in line
    assert "id " not in line


def test_another_position_is_named():
    assert "predicted at token 4 of the prompt, counted from 0" in render("x", position=4)


def test_the_answer_is_escaped():
    assert "&lt;b&gt;" in render("<b>")
