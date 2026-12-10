from openinterpretability.builder.hrefs import unit_href
from openinterpretability.core.schemas import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)


def test_unit_href_routes_every_unit_kind():
    neuron = NeuronIdentifier(model_name="m/a", layer=3, neuron_idx=7, pole="positive")
    head = HeadIdentifier(model_name="m/a", layer=3, head_idx=2)
    feature = FeatureIdentifier(model_name="m/a", layer=3, dictionary="saes", feature_idx=9)
    superposition = SuperpositionIdentifier(
        model_name="m/a", layer=3, superposition_id="0123456789ab"
    )

    assert unit_href(neuron) == "models/m--a/L3/N7.html"
    assert unit_href(head) == "models/m--a/L3/H2.html"
    assert unit_href(feature) == "models/m--a/L3/saes/F9.html"
    assert unit_href(superposition) == "models/m--a/L3/S0123456789ab.html"
