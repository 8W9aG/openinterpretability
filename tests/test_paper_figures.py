"""The media of the papers in papers/."""

import functools
import re
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
from labinacan.site.social_media import IMAGE, MANIFEST, VIDEO

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from figure_svg import gelu, number  # noqa: E402
from paper_figures import PAPERS, build_all  # noqa: E402

# The tests build the figures on first use, not at import. Each xdist worker collects every
# module, and build_all() takes about 25 s of CPU. A failed read at import also stopped the
# collection of every test here (#11334). So the tests take their names from the committed
# files, and test_each_media_file_is_built checks that these are the built files.
DRAWN = {IMAGE, VIDEO, MANIFEST}  # scripts/social_images.py draws these, not this script
# and each thread figure's social-<id>.png and .mp4 (#5833)
COMMITTED = sorted(str(path.relative_to(PAPERS)) for path in PAPERS.glob("*/media/*")
                   if path.name not in DRAWN and not path.name.startswith("social-"))  # fmt: skip


@functools.cache
def built() -> dict[str, str]:
    """Return each figure's SVG text by its path under papers/, built once in this process."""
    return build_all()


@pytest.mark.parametrize("name", COMMITTED)
def test_committed_figure_matches_its_data(name):
    assert (PAPERS / name).read_text(encoding="utf-8") == built()[name]


@pytest.mark.parametrize("name", COMMITTED)
def test_figure_is_valid_xml_with_a_text_alternative(name):
    root = ElementTree.fromstring(built()[name])
    title = root.find("{http://www.w3.org/2000/svg}title")
    assert title is not None and title.text


@pytest.mark.parametrize("name", COMMITTED)
def test_each_figure_appears_in_its_paper(name):
    paper, _, file_name = name.split("/")
    prose = (PAPERS / paper / "README.md").read_text(encoding="utf-8")
    assert f"(media/{file_name})" in prose


def test_each_media_file_is_built():
    assert set(COMMITTED) == set(built())


def test_rows_reads_each_line_of_a_results_file(tmp_path, monkeypatch):
    import paper_figures

    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "results.jsonl").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    monkeypatch.setattr(paper_figures, "PAPERS", tmp_path)
    assert paper_figures._rows("p") == [{"a": 1}, {"a": 2}]


def test_rows_names_the_file_and_line_of_a_bad_line(tmp_path, monkeypatch):
    import paper_figures

    (tmp_path / "p").mkdir()
    path = tmp_path / "p" / "results.jsonl"
    path.write_text('{"a": 1}\n{"a": 1, \n', encoding="utf-8")
    monkeypatch.setattr(paper_figures, "PAPERS", tmp_path)
    with pytest.raises(ValueError) as raised:
        paper_figures._rows("p")
    assert str(raised.value) == (
        f"{path}:2: not valid JSON (Expecting property name enclosed in double quotes at "
        "character 10); the line has 10 characters and ends '{\"a\": 1, \\n'"
    )


def test_number_uses_a_true_minus_sign_and_no_negative_zero():
    assert number(-1.04) == "−1.04"
    assert number(-0.001) == "0.00"


def test_gelu_has_its_minimum_at_the_dip():
    dip = -0.7517915246935645
    assert gelu(dip) < gelu(dip - 0.01)
    assert gelu(dip) < gelu(dip + 0.01)


# Motion (the paper-animation skill, #4210). Cycles stay short, and every animated mark
# rests on its final frame when motion is off.
# The committed files equal the built ones (the tests above), so the names come from them.
ANIMATED = [name for name in COMMITTED if "@keyframes" in (PAPERS / name).read_text("utf-8")]
CYCLE_SECONDS = (4, 15)
MAX_BYTES = 200_000
RULE = re.compile(r"\.([\w-]+)\{([^{}]*animation:[^{}]*)\}")
RUN = re.compile(r"animation:([\w-]+) (\d+(?:\.\d+)?)s [\w-]+ infinite(?: alternate)?;?")
# A final frame that is a mark's natural state needs no resting CSS: it shows by default.
NATURAL = ("opacity:1", "transform:scaleX(1)")


def _rest_ok(svg: str, keyframes: str, rest: str) -> bool:
    """True when the mark has a resting state, or its last keyframe is its natural state."""
    if rest.strip(";"):
        return True
    body = re.search(rf"@keyframes {re.escape(keyframes)}\{{(.*?)\}}\}}", svg).group(1)
    return body.rsplit("{", 1)[1] in NATURAL


def test_some_papers_animate():
    papers = {name.split("/")[0] for name in ANIMATED}
    assert {"neuron-development", "native-vs-learned", "explanations-across-models"} <= papers


@pytest.mark.parametrize("name", ANIMATED)
def test_an_animated_figure_stops_for_reduced_motion_and_loops_briefly(name):
    svg = built()[name]
    assert "@media (prefers-reduced-motion: reduce){*{animation:none!important}}" in svg
    assert len(svg.encode()) <= MAX_BYTES
    rules = RULE.findall(svg)
    assert rules, f"{name}: no animated class"
    for _, rule in rules:
        keyframes, seconds = RUN.search(rule).groups()
        assert CYCLE_SECONDS[0] <= float(seconds) <= CYCLE_SECONDS[1], f"{name}: {keyframes}"
        rest = RUN.sub("", rule)
        assert _rest_ok(svg, keyframes, rest), f"{name}: {keyframes} has no resting state"


def test_development_dots_move_only_through_measured_checkpoints():
    import json

    import figures_development as fd

    rows = [json.loads(line) for line in (PAPERS / "neuron-development" / "results.jsonl").open()]
    steps = sorted({r["step"] for r in rows if r["table"] == "loss"})
    svg = built()["neuron-development/media/development.svg"]
    loss = re.search(r"@keyframes lossdot\{(.*?)\}\.lossdot", svg).group(1)
    assert loss.count("transform") == len(steps) + 1  # one per checkpoint, and the hold
    assert "lossdot{animation:lossdot 9s step-end" in svg and fd.CYCLE == "9s"
    assert svg.count('class="small stepnow') == len(steps)


def test_paired_dips_only_count_failures_between_passes():
    from figures_development_savings import paired

    row = {"slug": "model/L4/N216-positive", "step": 32000, "fail": 12, "dip": 0}
    assert "<circle" not in paired([]).render()
    svg = paired([row]).render()
    assert "L4/N216+" in svg and "32k" in svg
    assert svg.count("<circle") == 12
    svg = paired([dict(row, step=128000, dip=3), row]).render()
    assert svg.index(">32k<") < svg.index(">128k<")
    assert svg.count("<circle") == 27
