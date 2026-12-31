"""A model's page lists its most recent experiments (builder/pages/recent.py, #3276)."""

import re
from datetime import UTC, datetime
from types import SimpleNamespace

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.pages.recent import (
    RECENT_ON_MODEL,
    recent_experiments,
    unit_label,
)
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from tests.test_compiler import MODEL, experiment


def test_a_model_page_lists_its_newest_experiments_first(tmp_path, record):
    records = [
        experiment(record, idx=i, status="VERIFIED" if i % 2 else "REJECTED", counts=(10, 0, 5, 0),
                   hours=i, text=f"Explanation {i}.")
        for i in range(RECENT_ON_MODEL + 3)
    ]  # fmt: skip
    compile_site(records, tmp_path)
    page = (tmp_path / "models" / MODEL / "index.html").read_text(encoding="utf-8")
    section = page.split("Most recent experiments", 1)[1].split("</section>", 1)[0]
    shown = [int(n) for n in re.findall(r"Explanation (\d+)\.", section)]
    newest = list(range(RECENT_ON_MODEL + 2, 2, -1))
    assert shown == newest
    assert "REJECTED" in section and "VERIFIED" in section


def test_unit_label_formats_each_unit_kind():
    assert (
        unit_label(NeuronIdentifier(model_name="m", layer=0, neuron_idx=12, pole="positive"))
        == "N12"
    )
    assert unit_label(HeadIdentifier(model_name="m", layer=0, head_idx=3)) == "H3"
    assert (
        unit_label(FeatureIdentifier(model_name="m", layer=0, dictionary="d", feature_idx=40))
        == "F40"
    )
    assert (
        unit_label(
            SuperpositionIdentifier(model_name="m", layer=0, superposition_id="0123456789ab")
        )
        == "S0123456789ab"
    )


def test_recent_experiments_records_pole_and_date():
    ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=4, pole="positive")
    rec = SimpleNamespace(
        verdict=SimpleNamespace(
            status="VERIFIED", timestamp=datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
        ),
        submission=SimpleNamespace(identifier=ident, natural_language_explanation="Cats."),
        self_reviewed=False,
    )
    exp = SimpleNamespace(
        id="20260102T030400Z",
        href="e.html",
        record=rec,
        reuses=None,
        sig=SimpleNamespace(conclusiveness=0.95, direction="supports"),
    )
    model = SimpleNamespace(layers=[SimpleNamespace(units=[SimpleNamespace(experiments=[exp])])])
    (row,) = recent_experiments(model)
    assert row["pole"] == "positive"
    assert row["reviewed_date"] == "2026-01-02"
    assert row["reviewed_iso"] == "2026-01-02T03:04:00Z"
