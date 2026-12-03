"""The registry's taxonomy: one definition, in the protocol and on the About page (#3703)."""

import sys
from pathlib import Path

from openinterpretability.core import identifiers as ids
from openinterpretability.core.record_kinds import REMEASURED
from openinterpretability.core.taxonomy import OWN_VERDICT, TAXONOMY

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from taxonomy_table import PROTOCOL, updated  # noqa: E402


def _concept(term):
    return next(c for c in TAXONOMY if c.term == term)


def test_the_protocol_table_matches_the_module():
    text = PROTOCOL.read_text(encoding="utf-8")
    assert updated(text) == text, "run scripts/taxonomy_table.py"


def test_identifier_forms_come_from_the_identifier_classes():
    model = "openai-community/gpt2"
    pole = ids.NeuronIdentifier(model_name=model, layer=3, neuron_idx=7, pole="positive")
    head = ids.HeadIdentifier(model_name=model, layer=5, head_idx=1)
    feature = ids.FeatureIdentifier(model_name=model, layer=4, feature_idx=12, dictionary="d")
    sup = ids.SuperpositionIdentifier(model_name=model, layer=2, superposition_id="0123456789ab")
    hub = ids.HubIdentifier(model_name=model, layer=3, center="neuron", index=7)
    assert _concept("Pole").identifier == pole.label
    assert _concept("Neuron").identifier == pole.label.rstrip("+")
    assert _concept("Head").identifier == head.label
    assert _concept("Dictionary feature").identifier == feature.label
    assert _concept("Superposition").identifier == sup.label
    assert hub.slug.endswith("/" + _concept("Hub").identifier)
    assert _concept("Model").identifier == model


def test_the_audited_units_are_the_component_kinds():
    audited = {c.term for c in TAXONOMY if c.own_verdict == OWN_VERDICT}
    assert audited == {"Pole", "Head", "Superposition", "Dictionary feature", "Circuit"}


def test_reproduced_comes_from_the_record_kinds():
    """Each unit with a verdict is re-run by reproduce; a model has no record (#4794)."""
    by_term = {c.term: c for c in TAXONOMY}
    for term in ("Pole", "Head", "Superposition", "Dictionary feature", "Explanation"):
        assert by_term[term].reproduced == REMEASURED
    assert by_term["Circuit"].reproduced == "re-derived from its own stored measures"
    assert by_term["Model"].reproduced == "—"


def test_the_about_page_shows_each_concept_and_three_figures(tmp_path):
    from html import escape

    from openinterpretability.builder.compiler import compile_site

    compile_site([], tmp_path)
    about = (tmp_path / "about.html").read_text()
    for concept in TAXONOMY:
        assert f'id="{concept.anchor}"' in about and escape(concept.identifier) in about
    assert about.count('role="img" aria-labelledby="tax-') == 4
    assert "<code>open-interpretability sisters</code>" in about
    assert "<code>open-interpretability superposition-sisters</code>" in about  # #4439
    assert "<code>open-interpretability head-sisters</code>" in about  # #4438
    assert "docs/PROTOCOL.md#1-unit-of-analysis" in about


def test_sister_text_links_issues_and_codes_spans_and_escapes_the_rest():
    from openinterpretability.builder.taxonomy_view import inline

    html = str(inline("See `a<b` and #4441 <i>x</i>", "https://r"))
    assert "<code>a&lt;b</code>" in html
    assert 'href="https://r/issues/4441">#4441</a>' in html
    assert "&lt;i&gt;x&lt;/i&gt;" in html
