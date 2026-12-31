"""The ink-wash illustrations of the explanation pages (#4932)."""

from __future__ import annotations

import hashlib
import re

import pytest

from openinterpretability.builder.figures import illustrations as il


@pytest.mark.parametrize(
    ("prompt", "subject"),
    [
        ("The sun rises in the", "sun"),
        ("A week has seven days and a year has twelve", "calendar"),
        ("The Eiffel Tower is in the city of", "tower"),
        ("The capital of France is", "tower"),
        ("A square has four sides and a foot has five", "square"),
        ("The cat sat on the", "landscape"),
        ("", "landscape"),
    ],
)
def test_each_explanation_prompt_gets_its_scene(prompt, subject):
    assert il.subject_for(prompt).name == subject


def test_the_first_trigger_word_chooses_the_scene():
    assert il.subject_for("The sky over the tower").name == "sun"
    assert il.subject_for("The tower under the sky").name == "tower"


def test_a_trigger_word_matches_whole_words_in_any_case():
    assert il.subject_for("THE SUN").name == "sun"
    assert il.subject_for("On Sunday the skyline").name == "landscape"


def test_the_same_prompt_gives_the_same_drawing_and_another_prompt_another():
    first = il.illustrate("The sun rises in the")
    assert il.illustrate("The sun rises in the") == first
    other = il.illustrate("The sun rises in the east")  # the same scene, another seed
    assert other.alt == first.alt and other.svg != first.svg


def test_the_drawing_is_labelled_and_shows_no_text_or_colour():
    drawn = il.illustrate("The <sun> & the sky")
    assert drawn.alt == f"Illustration: {il.subject_for('sun').alt}"
    assert "<title>Illustration: the sun rising over" in drawn.svg
    assert "<text" not in drawn.svg  # no words or numbers: it is not data
    fills = set(re.findall(r'fill="([^"]+)"', drawn.svg)) - {"url(#fadeg)"}
    assert fills == {"#000"}  # one ink: the page's mask gives it the theme's colour


# Each scene's SVG, pinned. A change to the style or a motif changes these. Then look at the
# drawings again (``make sample-run``) before you update them.
DIGESTS = {
    "The sun rises in the": "9d62998fc1a42f05",
    "A week has seven days and a year has twelve": "ea7325bf0416a837",
    "The Eiffel Tower is in the city of": "5d1b74bb08c5d7c4",
    "A square has four sides and a foot has five": "eb1a03e6233a2e91",
    "The cat sat on the": "a2e3e32dce5f79e5",
}


@pytest.mark.parametrize("prompt", sorted(DIGESTS))
def test_each_scene_draws_as_it_did(prompt):
    svg = il.illustrate(prompt).svg
    assert hashlib.sha256(svg.encode()).hexdigest()[:16] == DIGESTS[prompt]


def test_a_stroke_tapers_to_its_ends_and_keeps_its_start_width():
    brush = il.Brush("x")
    brush.stroke([(0, 0), (50, 0), (100, 0)], 10, wobble=0)
    ys = [float(y) for y in re.findall(r"[\d.]+,(-?[\d.]+)", brush.marks[0])]
    assert min(ys) == pytest.approx(-5, abs=0.05) and max(ys) == pytest.approx(5, abs=0.05)
    blunt = il.Brush("x")
    blunt.stroke([(0, 0), (100, 0)], 10, wobble=0, taper=1, start=0.5)
    first = re.search(r"M[\d.]+,(-?[\d.]+)", blunt.marks[0])
    assert abs(float(first.group(1))) == pytest.approx(2.5)
