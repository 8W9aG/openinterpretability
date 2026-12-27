"""The fix post's figures match their records (scripts/figures_fix_post.py)."""

import json
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from figures_fix_post import MEDIA, RECORD, build  # noqa: E402

BUILT = build()


@pytest.mark.parametrize("name", sorted(BUILT))
def test_committed_figure_matches_its_data(name):
    assert (MEDIA / name).read_text(encoding="utf-8") == BUILT[name]


@pytest.mark.parametrize("name", sorted(BUILT))
def test_figure_is_valid_xml_with_a_text_alternative(name):
    title = ElementTree.fromstring(BUILT[name]).find("{http://www.w3.org/2000/svg}title")
    assert title is not None and title.text


def test_the_measured_patch_is_the_one_that_the_fix_record_chose():
    data = json.loads((MEDIA / "data.json").read_text(encoding="utf-8"))
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    assert data["patch"] == record["chosen"]["patch_id"]
