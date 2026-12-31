"""Exporting unauditable random draws to Parquet (builder/export/draws_export.py)."""

from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq

from openinterpretability.builder.export.draws_export import DRAW_COLUMNS, export_draws
from openinterpretability.core.analysis.draws import UnauditableDraw
from openinterpretability.core.identifiers import FeatureIdentifier, NeuronIdentifier
from openinterpretability.core.schemas import ExperimentProvenance


def _prov(seed: int) -> ExperimentProvenance:
    return ExperimentProvenance(
        dtype="float32",
        corpus="c",
        corpus_sha256="ab" * 32,
        n_snippets=1,
        tokens_scanned=10,
        snippet_tokens=128,
        selection="random",
        seed=seed,
        harness_version="0.1.0",
    )


def test_export_draws_empty_writes_declared_schema(tmp_path):
    path = export_draws([], tmp_path)
    table = pq.read_table(path)
    assert path == tmp_path / "data" / "draws.parquet"
    assert table.num_rows == 0
    assert table.schema == pa.schema(list(DRAW_COLUMNS.items()))


def test_export_draws_writes_pole_dictionary_and_seed_columns(tmp_path):
    when = datetime(2026, 10, 1, tzinfo=UTC)
    neuron = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=7, pole="negative")
    feature = FeatureIdentifier(model_name="org/m", layer=3, dictionary="tiny-tc", feature_idx=9)
    draws = [
        UnauditableDraw(
            identifier=neuron,
            outcome="default_on",
            active_share=0.9,
            provenance=_prov(42),
            timestamp=when,
        ),
        UnauditableDraw(
            identifier=feature,
            outcome="dead",
            provenance=_prov(7),
            timestamp=when,
        ),
    ]
    table = pq.read_table(export_draws(draws, tmp_path))
    assert table.schema == pa.schema(list(DRAW_COLUMNS.items()))
    rows = table.to_pylist()
    assert rows[0]["kind"] == "mlp_neuron_pole"
    assert rows[0]["pole"] == "negative" and rows[0]["dictionary"] is None
    assert rows[0]["seed"] == 42 and rows[0]["active_share"] == 0.9
    assert rows[1]["kind"] == "dictionary_feature"
    assert rows[1]["pole"] is None and rows[1]["dictionary"] == "tiny-tc"
    assert rows[1]["seed"] == 7 and rows[1]["outcome"] == "dead"
