"""The shared corpus, the document vectors and the clusters of #8465."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "unseen_coactivation", ROOT / "scripts" / "unseen_coactivation.py"
)
uco = importlib.util.module_from_spec(spec)
sys.modules["unseen_coactivation"] = uco
spec.loader.exec_module(uco)


def test_parse_pole_reads_layer_neuron_and_sign():
    assert uco.parse_pole("a/b/L12/N3-positive/t.json") == (12, 3, 1)
    assert uco.parse_pole("m/L0/N7-negative/t.json") == (0, 7, -1)


@pytest.mark.parametrize("bad", ["m/L0/H3/t.json", "m/L0/g1/t.json", "N1-positive"])
def test_parse_pole_refuses_a_unit_that_is_not_a_neuron(bad):
    with pytest.raises(ValueError, match="not a pole"):
        uco.parse_pole(bad)


def test_shared_corpus_is_seeded_cut_and_skips_blank_documents(tmp_path):
    path = tmp_path / "c.jsonl"
    lines = [json.dumps({"text": f"{i}" * 10}) for i in range(20)] + [json.dumps({"text": " "})]
    path.write_text("\n".join(lines) + "\n\n")
    first = uco.shared_corpus(path, docs=5, chars=4, seed=1)
    assert first == uco.shared_corpus(path, docs=5, chars=4, seed=1)
    assert len(first) == 5 and all(len(t) == 4 and t.strip() for t in first)
    assert len(uco.shared_corpus(path, docs=99, chars=4)) == 20  # fewer documents than asked


def test_doc_maxima_negates_a_negative_pole():
    acts = np.array([3.0, -1.0, 0.5])
    assert uco.doc_maxima(acts, 1) == 3.0
    assert uco.doc_maxima(acts, -1) == 1.0


def test_unit_rows_correlate_and_leave_a_flat_row_at_zero():
    out = uco.unit_rows(np.array([[1.0, 2.0, 4.0], [10.0, 20.0, 40.0], [2.0, 2.0, 2.0]]))
    assert np.allclose(out[0], out[1])  # scale does not matter
    assert np.isclose(np.linalg.norm(out[0]), 1.0)
    assert not out[2].any()


def test_summarise_counts_purity_models_and_skips_an_empty_cluster():
    pairs = [("a", "x"), ("a", "y"), ("b", "x"), ("a", "x")]
    rows = [{"coarse": c, "model": m, "text": f"t{i}"} for i, (c, m) in enumerate(pairs)]
    result = uco.summarise(rows, np.array([0, 0, 0, 2]), 3)  # cluster 1 is empty
    assert [c["cluster"] for c in result["clusters"]] == [2, 0]  # purest first
    assert result["clusters"][1]["purity"] == pytest.approx(2 / 3)
    assert result["clusters"][1]["models"] == {"x": 2, "y": 1}
    assert result["clear"] == pytest.approx(1.0)  # both clusters are at 2/3 or more
    assert result["poles"] == 4 and result["k"] == 3
