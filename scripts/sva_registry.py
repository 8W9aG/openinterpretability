"""The registry's records of one model's neurons, for ``scripts/sva_circuit.py`` (#3225)."""

from __future__ import annotations

from pathlib import Path


def registry_rows(site_dir: Path, model: str) -> dict[tuple[int, int], list[dict]]:
    """The model's neuron-pole experiments, by (layer, neuron).

    Args:
        site_dir: Built site directory containing ``data/registry.parquet``.
        model: Model name to filter experiments by.
    """
    import duckdb

    con = duckdb.connect()
    data = site_dir / "data" / "registry.parquet"
    con.execute(f"CREATE VIEW r AS SELECT * FROM read_parquet('{data}')")  # noqa: S608
    rows = con.execute(
        """SELECT slug, layer, neuron_idx, pole, status, unit_status, explanation
           FROM r WHERE kind = 'mlp_neuron_pole' AND model_name = ? AND sister_of IS NULL""",
        [model],
    ).fetchall()
    out: dict[tuple[int, int], list[dict]] = {}
    for slug, layer, idx, pole, status, unit_status, explanation in rows:
        out.setdefault((layer, idx), []).append(
            {
                "slug": slug,
                "pole": pole,
                "status": status,
                "unit_status": unit_status,
                "explanation": explanation,
            }  # fmt: skip
        )
    return out
