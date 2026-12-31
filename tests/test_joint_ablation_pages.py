"""The joint ablation's interaction and additive ratio on the site and wiki pages (#12330)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openinterpretability.builder.archive import wiki
from openinterpretability.builder.environment import _environment
from openinterpretability.core.partners import INTERACTION_NEAR_ZERO
from openinterpretability.core.schemas import AuditRecord, JointAblation

FIXTURE = Path(__file__).parent / "fixtures" / "pythia-70m-L2-N664-record.json"
KLS = {"partners": [3, 7], "kl_single": 0.01, "kl_partners": 0.02, "kl_joint": 0.05}


def _site(ja: JointAblation) -> str:
    return _environment().get_template("units/_joint_ablation.html").render(ja=ja)


def test_site_shows_the_contrast_and_reads_the_ratio_through_it():
    near = JointAblation(**KLS, redundancy_ratio=3.0, interaction=0.05, additive_ratio=2.9)
    html = _site(near)
    assert ">Interaction</dt>" in html and ">0.05</dd>" in html
    assert ">Additive ratio</dt>" in html and ">2.90</dd>" in html
    assert "The two effects nearly add" in html and "likely redundancy" not in html

    at = near.model_copy(update={"interaction": INTERACTION_NEAR_ZERO})
    assert "likely redundancy" in _site(at)  # the threshold is strict

    old = JointAblation(**KLS, redundancy_ratio=3.0)  # a record from before #12330
    html = _site(old)
    assert "Interaction" not in html and "Additive ratio" not in html
    assert "likely redundancy" in html
    assert _site(None).strip() == ""


def test_nearly_additive_needs_a_known_interaction_under_the_threshold():
    assert not JointAblation(**KLS).nearly_additive
    assert JointAblation(**KLS, interaction=0.0).nearly_additive
    assert not JointAblation(**KLS, interaction=INTERACTION_NEAR_ZERO).nearly_additive
    with pytest.raises(ValueError):
        JointAblation(**KLS, interaction=-0.1)


def _wiki_page(tmp_path: Path, monkeypatch, ja: JointAblation) -> str:
    from openinterpretability.core.records import evidence

    monkeypatch.setattr(evidence, "offload_enabled", lambda: False)
    record = AuditRecord.model_validate_json(FIXTURE.read_text())
    record = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"joint_ablation": ja})}
    )
    page = wiki.write_experiment_page(record, tmp_path)
    assert page is not None
    return next(line for line in page.read_text().splitlines() if "**Joint ablation**" in line)


def test_wiki_line_adds_the_contrast_when_recorded(tmp_path, monkeypatch):
    ja = JointAblation(**KLS, redundancy_ratio=3.0, interaction=0.05, additive_ratio=2.9)
    line = _wiki_page(tmp_path / "new", monkeypatch, ja)
    assert line.endswith(
        "redundancy ratio 3.00; interaction 0.05 of the pole's effect, additive ratio 2.90."
    )
    old = _wiki_page(tmp_path / "old", monkeypatch, JointAblation(**KLS, redundancy_ratio=3.0))
    assert old.endswith("redundancy ratio 3.00.")
